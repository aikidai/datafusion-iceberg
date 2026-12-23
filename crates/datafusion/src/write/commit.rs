// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::collections::{HashMap, HashSet};
use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::array::AsArray;
use datafusion::arrow::datatypes::SchemaRef as ArrowSchemaRef;
use datafusion::common::{exec_datafusion_err, exec_err, not_impl_err};
use datafusion::datasource::sink::DataSink;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::{DisplayAs, DisplayFormatType};
use futures::{StreamExt, TryStreamExt, stream};
use iceberg::Catalog;
use iceberg::spec::{
    DataFile, DataFileFormat, Literal, ManifestContentType, ManifestFile, Struct,
    StructType, read_data_files_from_avro,
};
use iceberg::table::Table;
use iceberg::transaction::{ApplyTransactionAction, Transaction};

use super::IcebergWriteExec;
use super::exec::DATA_FILES_COL_NAME;
use super::overwrite::{MatchingRows, Overwrite, PartitionValues, promote};
use crate::to_datafusion_error;

/// How many manifests to read at once when listing the files to replace.
const MANIFEST_READ_CONCURRENCY: usize = 16;

/// Commits the data files an [`IcebergWriteExec`] wrote, in one
/// [`Transaction::fast_append`], or in one [`Transaction::overwrite`] that also
/// removes existing data files, see [`Self::with_overwrite`].
///
/// Run it in a [`DataSinkExec`] over the write. The `DataSinkExec` outputs one
/// row holding the number of rows committed. It reads only partition 0 of its
/// input, so the write must be coalesced to one partition with a
/// [`CoalescePartitionsExec`]; the physical optimizer adds one when it is
/// missing.
///
/// [`DataSinkExec`]: datafusion::datasource::sink::DataSinkExec
/// [`CoalescePartitionsExec`]: datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec
#[derive(Debug)]
pub struct IcebergCommitSink {
    table: Table,
    catalog: Arc<dyn Catalog>,
    overwrite: Option<Overwrite>,
    schema: ArrowSchemaRef,
}

impl IcebergCommitSink {
    /// Commits to `table` through `catalog`.
    pub fn new(table: Table, catalog: Arc<dyn Catalog>) -> Self {
        Self {
            table,
            catalog,
            overwrite: None,
            schema: IcebergWriteExec::make_result_schema(),
        }
    }

    /// Which rows the commit replaces, or `None` to only add rows.
    ///
    /// An overwrite removes data files from the current snapshot of the table passed
    /// to [`Self::new`]. The commit fails if another snapshot is current by then, or if
    /// a file may hold rows to replace and others.
    pub fn with_overwrite(mut self, overwrite: Option<Overwrite>) -> Self {
        self.overwrite = overwrite;
        self
    }

    /// Which rows the commit replaces, or `None` if it only adds rows.
    pub fn overwrite(&self) -> Option<&Overwrite> {
        self.overwrite.as_ref()
    }

    /// The catalog this sink commits through.
    pub fn catalog(&self) -> &Arc<dyn Catalog> {
        &self.catalog
    }

    /// The table this sink commits to, as loaded when the plan was built.
    pub fn table(&self) -> &Table {
        &self.table
    }
}

impl DisplayAs for IcebergCommitSink {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
        write!(f, "IcebergCommitSink(table={}", self.table.identifier())?;
        if let Some(overwrite) = &self.overwrite {
            write!(f, ", {overwrite}")?;
        }
        match t {
            DisplayFormatType::Default | DisplayFormatType::TreeRender => {
                write!(f, ")")
            }
            DisplayFormatType::Verbose => {
                // The fields on one line, as `Schema`'s own display spans
                // several.
                let fields = self
                    .table
                    .metadata()
                    .current_schema()
                    .as_struct()
                    .fields()
                    .iter()
                    .map(|field| field.to_string().trim_end().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(f, ", schema=[{fields}])")
            }
        }
    }
}

#[async_trait]
impl DataSink for IcebergCommitSink {
    fn schema(&self) -> &ArrowSchemaRef {
        &self.schema
    }

    async fn write_all(
        &self,
        mut data: SendableRecordBatchStream,
        _context: &Arc<TaskContext>,
    ) -> Result<u64> {
        let mut data_files: Vec<DataFile> = Vec::new();
        let mut total_record_count: u64 = 0;
        while let Some(batch) = data.next().await {
            let batch = batch?;
            // Only reached in release builds, or when the input has exactly one
            // column: in debug builds, `DataSinkExec` asserts that the input's
            // column count matches the sink's before `write_all` runs.
            let payloads = batch
                .column_by_name(DATA_FILES_COL_NAME)
                .and_then(|column| column.as_binary_opt::<i64>())
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "IcebergCommitSink expects a LargeBinary '{DATA_FILES_COL_NAME}' \
                         column, as IcebergWriteExec outputs, but its input has {}",
                        batch.schema()
                    )
                })?;
            // Each value is a separate Avro container with one or more data files.
            for payload in payloads {
                let payload = payload.ok_or_else(|| {
                    exec_datafusion_err!(
                        "IcebergCommitSink received a null data file payload"
                    )
                })?;
                let files = decode_data_files(&self.table, payload)?;
                total_record_count += files.iter().map(|f| f.record_count()).sum::<u64>();
                data_files.extend(files);
            }
        }

        let replaced_files = match &self.overwrite {
            None => vec![],
            Some(Overwrite::Static(values)) => {
                check_added_files(&self.table, values, &data_files)?;
                files_with(&self.table, values, |_| true).await?
            }
            Some(Overwrite::Dynamic) if data_files.is_empty() => vec![],
            Some(Overwrite::Dynamic) => {
                files_in_partitions_of(&self.table, &data_files).await?
            }
        };
        // Nothing to add or remove, so there is nothing to commit.
        if data_files.is_empty() && replaced_files.is_empty() {
            return Ok(0);
        }

        let tx = Transaction::new(&self.table).require_default_partition_spec();
        let tx = if self.overwrite.is_some() {
            tx.overwrite()
                .add_data_files(data_files)
                .delete_data_files(replaced_files)
                .require_snapshot(self.table.metadata().current_snapshot_id())
                .apply(tx)
        } else {
            tx.fast_append().add_data_files(data_files).apply(tx)
        };
        tx.map_err(to_datafusion_error)?
            .commit(self.catalog.as_ref())
            .await
            .map_err(to_datafusion_error)?;

        Ok(total_record_count)
    }
}

/// Decodes an Avro container of data files that a write task of `table` output.
pub(crate) fn decode_data_files(
    table: &Table,
    mut payload: &[u8],
) -> Result<Vec<DataFile>> {
    if payload.is_empty() {
        return exec_err!("IcebergCommitSink received an empty data file payload");
    }
    let metadata = table.metadata();
    read_data_files_from_avro(
        &mut payload,
        metadata.current_schema(),
        metadata.default_partition_spec_id(),
        metadata.default_partition_type(),
        metadata.format_version(),
    )
    .map_err(to_datafusion_error)
}

/// Fails if the current snapshot of `table` has a data file with another partition spec
/// than the default, whose partition can't be compared with those of new files.
pub(crate) async fn check_one_partition_spec(table: &Table) -> Result<()> {
    let default = table.metadata().default_partition_spec_id();
    let others = |manifest: &ManifestFile| {
        manifest.partition_spec_id != default
            && (manifest.has_added_files() || manifest.has_existing_files())
    };
    let files = live_files_in(table, ManifestContentType::Data, others).await?;
    if files.is_empty() {
        return Ok(());
    }
    not_impl_err!(
        "Table {} still has data files from an older partition layout, so a dynamic \
         overwrite can't tell which of them to replace; rewrite them with the current \
         layout or replace the whole table",
        table.identifier()
    )
}

/// Fails if a data file with another partition spec than the default may hold rows with
/// `values` and others.
pub(crate) async fn check_older_files(
    table: &Table,
    values: &PartitionValues,
) -> Result<()> {
    if values.is_empty() {
        return Ok(());
    }
    let default = table.metadata().default_partition_spec_id();
    files_with(table, values, |manifest| {
        manifest.partition_spec_id != default
    })
    .await?;
    Ok(())
}

/// The data files in the current snapshot of `table` that hold rows with `values`, from the
/// manifests `include` accepts. Fails if one may also hold other rows.
async fn files_with(
    table: &Table,
    values: &PartitionValues,
    include: impl Fn(&ManifestFile) -> bool,
) -> Result<Vec<DataFile>> {
    let mut matching = vec![];
    for file in live_files_in(table, ManifestContentType::Data, include).await? {
        match values.matching_rows(&file, table.metadata()) {
            MatchingRows::All => matching.push(file),
            MatchingRows::None => {}
            MatchingRows::Unknown => {
                return not_impl_err!(
                    "Data file {} of table {} is from an older partition layout and may \
                     hold both rows with {values} and others, so nothing was replaced. \
                     Rewrite the older files with the current layout, or replace the \
                     whole table",
                    file.file_path(),
                    table.identifier()
                );
            }
        }
    }
    Ok(matching)
}

fn check_added_files(
    table: &Table,
    values: &PartitionValues,
    added: &[DataFile],
) -> Result<()> {
    let all_match = added
        .iter()
        .all(|file| values.matching_rows(file, table.metadata()) == MatchingRows::All);
    if all_match {
        return Ok(());
    }
    exec_err!(
        "The new rows of {} don't all have {values}, so nothing was replaced",
        table.identifier()
    )
}

/// The data files in the current snapshot of `table` that share a partition with one of
/// `added`, which have the default partition spec.
async fn files_in_partitions_of(
    table: &Table,
    added: &[DataFile],
) -> Result<Vec<DataFile>> {
    check_one_partition_spec(table).await?;
    let live = live_data_files(table).await?;
    let partition_type = table.metadata().default_partition_type();
    let partitions = added
        .iter()
        .map(|file| current_partition(file, partition_type))
        .collect::<Result<HashSet<_>>>()?;
    let mut replaced = vec![];
    for file in live {
        if partitions.contains(&current_partition(&file, partition_type)?) {
            replaced.push(file);
        }
    }
    Ok(replaced)
}

/// The partition of `file` in the types of `partition_type`. Manifests keep the types
/// that the source columns had when they were written.
fn current_partition(file: &DataFile, partition_type: &StructType) -> Result<Struct> {
    let values = file.partition().fields();
    let types = partition_type.fields();
    let incomparable = || {
        exec_datafusion_err!(
            "Can't compare the partition of data file {} with those of the new rows",
            file.file_path()
        )
    };
    if values.len() != types.len() {
        return Err(incomparable());
    }
    values
        .iter()
        .zip(types)
        .map(|(value, field)| {
            let Some(value) = value else {
                return Ok(None);
            };
            let (Literal::Primitive(value), Some(current)) =
                (value, field.field_type.as_primitive_type())
            else {
                return Err(incomparable());
            };
            let value = promote(value, current).ok_or_else(incomparable)?;
            Ok(Some(Literal::Primitive(value)))
        })
        .collect()
}

/// The data files in the current snapshot of `table`.
pub(crate) async fn live_data_files(table: &Table) -> Result<Vec<DataFile>> {
    live_files_in(table, ManifestContentType::Data, |_| true).await
}

/// How many rows each deletion vector in the current snapshot of `table` deletes, by the
/// path of its data file.
pub(crate) async fn live_deletion_vector_sizes(
    table: &Table,
) -> Result<HashMap<String, u64>> {
    let files = live_files_in(table, ManifestContentType::Deletes, |_| true).await?;
    let vectors = files
        .into_iter()
        .filter(|file| file.file_format() == DataFileFormat::Puffin);
    Ok(vectors
        .filter_map(|file| Some((file.referenced_data_file()?, file.record_count())))
        .collect())
}

pub(crate) async fn has_delete_files(table: &Table) -> Result<bool> {
    let files = live_files_in(table, ManifestContentType::Deletes, |_| true).await?;
    Ok(files
        .iter()
        .any(|file| file.file_format() != DataFileFormat::Puffin))
}

/// The data or delete files in the current snapshot of `table`, from the manifests
/// `include` accepts.
async fn live_files_in(
    table: &Table,
    content: ManifestContentType,
    include: impl Fn(&ManifestFile) -> bool,
) -> Result<Vec<DataFile>> {
    let Some(snapshot) = table.metadata().current_snapshot() else {
        return Ok(vec![]);
    };
    let manifest_list = table
        .manifest_list_reader(snapshot)
        .load()
        .await
        .map_err(to_datafusion_error)?;
    let manifests: Vec<ManifestFile> = manifest_list
        .entries()
        .iter()
        .filter(|manifest| manifest.content == content && include(manifest))
        .cloned()
        .collect();
    let files: Vec<Vec<DataFile>> = stream::iter(manifests.into_iter().map(|manifest| {
        let reader = table.manifest_reader();
        async move {
            let manifest = reader.read(&manifest).await.map_err(to_datafusion_error)?;
            let live = manifest.entries().iter().filter(|entry| entry.is_alive());
            Ok::<_, DataFusionError>(
                live.map(|entry| entry.data_file().clone()).collect(),
            )
        }
    }))
    .buffered(MANIFEST_READ_CONCURRENCY)
    .try_collect()
    .await?;
    Ok(files.into_iter().flatten().collect())
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::sync::Arc;

    use datafusion::arrow::array::{ArrayRef, Int32Array, LargeBinaryArray, RecordBatch};
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::datasource::sink::DataSinkExec;
    use datafusion::physical_plan::common::collect;
    use datafusion::physical_plan::{ExecutionPlan, displayable};
    use iceberg::TableIdent;
    use iceberg::spec::{
        DataContentType, DataFileBuilder, DataFileFormat, NestedField, PrimitiveType,
        Schema, Struct, Type, write_data_files_to_avro,
    };
    use iceberg_datafusion_test_tools::{FixtureCatalog, FixtureTable};

    use super::*;

    /// Creates the table `ns.t`, with columns `id` and `name`.
    async fn create_table() -> Result<FixtureTable, Box<dyn Error>> {
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
                NestedField::required(2, "name", Type::Primitive(PrimitiveType::String))
                    .into(),
            ])
            .build()?;
        let fixtures = FixtureCatalog::try_new().await?;
        Ok(fixtures
            .table(TableIdent::from_strs(["ns", "t"])?, schema)
            .create()
            .await?)
    }

    /// One Avro container, as one write task outputs it, holding a data file
    /// of `table` for each `(path, record_count)`.
    fn payload(table: &Table, files: &[(&str, u64)]) -> Result<Vec<u8>, Box<dyn Error>> {
        let metadata = table.metadata();
        let files = files
            .iter()
            .map(|&(path, record_count)| {
                DataFileBuilder::default()
                    .content(DataContentType::Data)
                    .file_path(path.to_string())
                    .file_format(DataFileFormat::Parquet)
                    .file_size_in_bytes(1024)
                    .record_count(record_count)
                    .partition_spec_id(metadata.default_partition_spec_id())
                    .partition(Struct::empty())
                    .build()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut payload = Vec::new();
        write_data_files_to_avro(
            &mut payload,
            files,
            metadata.default_partition_type(),
            metadata.format_version(),
        )?;
        Ok(payload)
    }

    /// A commit to `table` over a write that outputs `payloads`, one per row.
    fn commit_plan(table: &FixtureTable, payloads: &[Vec<u8>]) -> Result<DataSinkExec> {
        let schema = IcebergWriteExec::make_result_schema();
        let files = LargeBinaryArray::from_iter_values(payloads);
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(files)])?;
        let write = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None)?;
        let sink = IcebergCommitSink::new(table.table().clone(), table.catalog());
        Ok(DataSinkExec::new(write, Arc::new(sink), None))
    }

    /// Runs `plan` and renders its output.
    async fn run(plan: &DataSinkExec) -> Result<String> {
        let batches = collect(plan.execute(0, Arc::new(TaskContext::default()))?).await?;
        Ok(pretty_format_batches(&batches)?.to_string())
    }

    /// The files of every payload, however many each holds, are committed in
    /// one snapshot, and the output counts their records.
    #[tokio::test]
    async fn test_iceberg_commit_sink() -> Result<(), Box<dyn Error>> {
        let table = create_table().await?;
        let plan = commit_plan(
            &table,
            &[
                payload(table.table(), &[("a.parquet", 100), ("b.parquet", 200)])?,
                payload(table.table(), &[("c.parquet", 300)])?,
            ],
        )?;

        insta::assert_snapshot!(run(&plan).await?, @r"
        +-------+
        | count |
        +-------+
        | 600   |
        +-------+
        ");

        let committed = table.catalog().load_table(table.ident()).await?;
        assert_eq!(committed.metadata().snapshots().count(), 1);
        let snapshot = committed.metadata().current_snapshot().unwrap();
        let manifest_list = committed.manifest_list_reader(snapshot).load().await?;
        let mut files = vec![];
        for manifest in manifest_list.entries() {
            let manifest = committed.manifest_reader().read(manifest).await?;
            for entry in manifest.entries() {
                files.push(entry.data_file().file_path().to_string());
            }
        }
        files.sort();
        assert_eq!(files, ["a.parquet", "b.parquet", "c.parquet"]);

        Ok(())
    }

    /// An insert that wrote no files outputs a count of 0 and commits nothing.
    #[tokio::test]
    async fn test_iceberg_commit_sink_empty_insert() -> Result<(), Box<dyn Error>> {
        let table = create_table().await?;
        let plan = commit_plan(&table, &[])?;

        insta::assert_snapshot!(run(&plan).await?, @r"
        +-------+
        | count |
        +-------+
        | 0     |
        +-------+
        ");

        let committed = table.catalog().load_table(table.ident()).await?;
        assert_eq!(committed.metadata().snapshots().count(), 0);

        Ok(())
    }

    /// An empty payload, which no write task outputs, fails the commit.
    #[tokio::test]
    async fn test_iceberg_commit_sink_rejects_empty_payload() -> Result<(), Box<dyn Error>>
    {
        let table = create_table().await?;
        let plan = commit_plan(&table, &[vec![]])?;

        let err = run(&plan).await.unwrap_err();
        assert_eq!(
            err.strip_backtrace(),
            "Execution error: IcebergCommitSink received an empty data file payload"
        );
        let committed = table.catalog().load_table(table.ident()).await?;
        assert_eq!(committed.metadata().snapshots().count(), 0);

        Ok(())
    }

    /// An input other than a write's output fails the commit. The input has one
    /// column, as the sink's schema does: with any other count, `DataSinkExec`'s
    /// debug assertion panics before the sink runs.
    #[tokio::test]
    async fn test_iceberg_commit_sink_rejects_wrong_input() -> Result<(), Box<dyn Error>>
    {
        let table = create_table().await?;
        let ids = Arc::new(Int32Array::from(vec![1])) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("id", ids)])?;
        let input = MemorySourceConfig::try_new_exec(
            &[vec![batch.clone()]],
            batch.schema(),
            None,
        )?;
        let sink = IcebergCommitSink::new(table.table().clone(), table.catalog());
        let plan = DataSinkExec::new(input, Arc::new(sink), None);

        let err = run(&plan).await.unwrap_err();
        assert_eq!(
            err.strip_backtrace(),
            "Execution error: IcebergCommitSink expects a LargeBinary 'data_files' \
             column, as IcebergWriteExec outputs, but its input has Field { \"id\": Int32 }"
        );
        let committed = table.catalog().load_table(table.ident()).await?;
        assert_eq!(committed.metadata().snapshots().count(), 0);

        Ok(())
    }

    /// The sink shows its table, and in verbose mode the table's schema on one
    /// line.
    #[tokio::test]
    async fn test_iceberg_commit_sink_display() -> Result<(), Box<dyn Error>> {
        let table = create_table().await?;
        let plan = commit_plan(&table, &[])?;

        insta::assert_snapshot!(displayable(&plan).indent(false), @r"
        DataSinkExec: sink=IcebergCommitSink(table=ns.t)
          DataSourceExec: partitions=1, partition_sizes=[1]
        ");
        insta::assert_snapshot!(displayable(&plan).indent(true), @r"
        DataSinkExec: sink=IcebergCommitSink(table=ns.t, schema=[1: id: required int, 2: name: required string])
          DataSourceExec: partitions=1, partition_sizes=[1]
        ");

        Ok(())
    }
}
