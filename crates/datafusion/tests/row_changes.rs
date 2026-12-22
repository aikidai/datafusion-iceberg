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

//! `MERGE`, `UPDATE` and `DELETE` on tables of format versions 2 and 3, some upgraded:
//! which rows they change, what happens to row IDs, and which files they write.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::error::Error;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, AsArray, Int32Array, RecordBatch};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::{DataType, Int32Type, Int64Type, UInt64Type};
use datafusion::datasource::sink::DataSinkExec;
use datafusion::execution::context::{SessionConfig, SessionContext};
use datafusion::parquet::file::properties::WriterProperties;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ExecutionPlan, StatisticsArgs, StatisticsContext, collect, displayable,
};
use futures::TryStreamExt;
use iceberg::arrow::{
    ArrowReaderOptions, arrow_schema_to_schema, schema_to_arrow_schema,
};
use iceberg::spec::{
    DataContentType, DataFile, DataFileFormat, FormatVersion, Literal, NestedField,
    Operation, PartitionKey, PrimitiveType, Schema, Struct, Transform, Type,
};
use iceberg::table::Table;
use iceberg::transaction::{ApplyTransactionAction, Transaction};
use iceberg::writer::base_writer::equality_delete_writer::{
    EqualityDeleteFileWriterBuilder, EqualityDeleteWriterConfig,
};
use iceberg::writer::file_writer::ParquetWriterBuilder;
use iceberg::writer::file_writer::location_generator::{
    DefaultFileNameGenerator, DefaultLocationGenerator,
};
use iceberg::writer::file_writer::rolling_writer::RollingFileWriterBuilder;
use iceberg::writer::{IcebergWriter, IcebergWriterBuilder};
use iceberg::{Catalog, CommitErrorKind, ErrorKind, TableIdent};
use iceberg_datafusion::{
    IcebergCatalogProvider, IcebergDataFusionConfig, from_datafusion_error,
};
use iceberg_datafusion_test_tools::{FixtureCatalog, FixtureTable};
use tokio::task::JoinSet;

type TestResult<T = ()> = Result<T, Box<dyn Error + Send + Sync>>;

const COPY_ON_WRITE: &str = "copy-on-write";
const MERGE_ON_READ: &str = "merge-on-read";

/// The format version of `ns.t`, and how it got there.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Origin {
    CreatedAsV3,
    /// Its rows get their IDs in the first commit after the upgrade.
    UpgradedFromV2,
    Version2,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Row {
    v: Option<i32>,
    row_id: Option<i64>,
    updated_at: Option<i64>,
}

struct TestTable {
    _fixtures: FixtureCatalog,
    catalog: Arc<dyn Catalog>,
    ident: TableIdent,
    ctx: SessionContext,
}

impl TestTable {
    /// `ns.t`, with a required `id` and an optional `v`, partitioned by `v` if asked.
    ///
    /// Changes through the [`FixtureTable`] must come before any others.
    async fn build(
        version: FormatVersion,
        partitioned: bool,
        mode: &str,
    ) -> TestResult<(Self, FixtureTable)> {
        let fixtures = FixtureCatalog::try_new().await?;
        let int = || Type::Primitive(PrimitiveType::Int);
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", int()).into(),
                NestedField::optional(2, "v", int()).into(),
            ])
            .build()?;
        let ident = TableIdent::from_strs(["ns", "t"])?;
        let mut table = fixtures
            .table(ident.clone(), schema)
            .format_version(version);
        if partitioned {
            table = table.partition_by("v", Transform::Identity);
        }
        for statement in ["merge", "update", "delete"] {
            table = table.property(format!("write.{statement}.mode"), mode);
        }
        let fixture = table.create().await?;
        let config = SessionConfig::new()
            .with_option_extension(IcebergDataFusionConfig::default())
            .with_target_partitions(3)
            .with_batch_size(4);
        let ctx = SessionContext::new_with_config(config);
        let catalog = fixtures.catalog();
        let provider = IcebergCatalogProvider::catalog_builder(Arc::clone(&catalog));
        ctx.register_catalog("iceberg", Arc::new(provider.build().await?));
        let table = Self {
            _fixtures: fixtures,
            catalog,
            ident,
            ctx,
        };
        Ok((table, fixture))
    }

    async fn create(
        version: FormatVersion,
        partitioned: bool,
        mode: &str,
    ) -> TestResult<Self> {
        Ok(Self::build(version, partitioned, mode).await?.0)
    }

    /// A table with one file, or one per partition, for each of `files`.
    async fn with_files(
        origin: Origin,
        partitioned: bool,
        mode: &str,
        files: &[&str],
    ) -> TestResult<Self> {
        let version = match origin {
            Origin::CreatedAsV3 => FormatVersion::V3,
            Origin::UpgradedFromV2 | Origin::Version2 => FormatVersion::V2,
        };
        let table = Self::create(version, partitioned, mode).await?;
        for values in files {
            table.run(&format!("INSERT INTO t VALUES {values}")).await?;
        }
        if origin == Origin::UpgradedFromV2 {
            table.upgrade().await?;
        }
        Ok(table)
    }

    async fn upgrade(&self) -> TestResult {
        let tx = Transaction::new(&self.load().await?);
        tx.upgrade_table_version()
            .set_format_version(FormatVersion::V3)
            .apply(tx)?
            .commit(self.catalog.as_ref())
            .await?;
        Ok(())
    }

    /// Commits an equality delete file for the rows with `id` in partition `v = 0`.
    async fn delete_equal_ids(fixture: &mut FixtureTable, id: i32) -> TestResult {
        let table = fixture.table().clone();
        let metadata = table.metadata();
        let schema = metadata.current_schema().clone();
        let config = EqualityDeleteWriterConfig::new(vec![1], schema.clone())?;
        let delete_schema = arrow_schema_to_schema(config.projected_arrow_schema_ref())?;
        let files = RollingFileWriterBuilder::new_with_default_file_size(
            ParquetWriterBuilder::new(WriterProperties::default(), delete_schema.into()),
            table.file_io().clone(),
            DefaultLocationGenerator::new(metadata)?,
            DefaultFileNameGenerator::new("equal".into(), None, DataFileFormat::Parquet),
        );
        let spec = metadata.default_partition_spec();
        let partition = (!spec.is_unpartitioned()).then(|| {
            let value = Struct::from_iter([Some(Literal::int(0))]);
            PartitionKey::new(spec.as_ref().clone(), schema.clone(), value)
        });
        let mut writer = EqualityDeleteFileWriterBuilder::new(files, config)
            .build(partition)
            .await?;
        let columns = [id, 0].map(|v| Arc::new(Int32Array::from(vec![v])) as ArrayRef);
        let arrow_schema = Arc::new(schema_to_arrow_schema(&schema)?);
        writer
            .write(RecordBatch::try_new(arrow_schema, columns.to_vec())?)
            .await?;
        for file in writer.close().await? {
            fixture.add_delete_file(&file).await?;
        }
        Ok(())
    }

    async fn load(&self) -> TestResult<Table> {
        Ok(self.catalog.load_table(&self.ident).await?)
    }

    async fn plan(&self, sql: &str) -> TestResult<Arc<dyn ExecutionPlan>> {
        let state = self.ctx.state();
        let sql = sql
            .replace("INTO t ", "INTO iceberg.ns.t ")
            .replace("UPDATE t ", "UPDATE iceberg.ns.t ")
            .replace("FROM t", "FROM iceberg.ns.t");
        let plan = state.create_logical_plan(&sql).await?;
        Ok(state.create_physical_plan(&plan).await?)
    }

    /// Runs a statement that changes rows, and returns its count.
    async fn run(&self, sql: &str) -> TestResult<u64> {
        let plan = self.plan(sql).await.map_err(|e| format!("{sql}: {e}"))?;
        let batches = collect(plan, self.ctx.task_ctx())
            .await
            .map_err(|e| format!("{sql}: {e}"))?;
        Ok(batches[0].column(0).as_primitive::<UInt64Type>().value(0))
    }

    async fn count(&self, query: &str) -> TestResult<i64> {
        let batches = collect(self.plan(query).await?, self.ctx.task_ctx()).await?;
        Ok(batches[0].column(0).as_primitive::<Int64Type>().value(0))
    }

    /// The rows by ID, as Iceberg's own scan returns them. Fails if an ID repeats.
    async fn rows(&self) -> TestResult<BTreeMap<i32, Row>> {
        let columns = ["id", "v", "_row_id", "_last_updated_sequence_number"];
        let scan = self.load().await?.scan().select(columns).build()?;
        let batches: Vec<RecordBatch> = scan
            .to_arrow(ArrowReaderOptions::default())
            .await?
            .try_collect()
            .await?;
        let mut rows = BTreeMap::new();
        let mut row_ids = HashSet::new();
        for batch in batches {
            let ids = batch.column(0).as_primitive::<Int32Type>();
            let values = batch.column(1).as_primitive::<Int32Type>();
            let row_id = batch.column(2).as_primitive::<Int64Type>();
            let updated_at = cast(batch.column(3), &DataType::Int64)?;
            let updated_at = updated_at.as_primitive::<Int64Type>();
            for i in 0..batch.num_rows() {
                let row = Row {
                    v: values.is_valid(i).then(|| values.value(i)),
                    row_id: row_id.is_valid(i).then(|| row_id.value(i)),
                    updated_at: updated_at.is_valid(i).then(|| updated_at.value(i)),
                };
                if row.row_id.is_some_and(|id| !row_ids.insert(id)) {
                    return Err(format!("row ID {row:?} repeats").into());
                }
                if rows.insert(ids.value(i), row).is_some() {
                    return Err(format!("id {} repeats", ids.value(i)).into());
                }
            }
        }
        // DataFusion's scan must agree, and so must its count.
        let batches =
            collect(self.plan("SELECT id, v FROM t").await?, self.ctx.task_ctx()).await?;
        let mut seen = vec![];
        for batch in &batches {
            let ids = batch.column(0).as_primitive::<Int32Type>();
            let values = batch.column(1).as_primitive::<Int32Type>();
            seen.extend(ids.iter().flatten().zip(values.iter()));
        }
        seen.sort_unstable();
        let expected: Vec<_> = rows.iter().map(|(id, row)| (*id, row.v)).collect();
        assert_eq!(seen, expected);
        assert_eq!(
            self.count("SELECT count(*) FROM t").await?,
            rows.len() as i64
        );
        Ok(rows)
    }

    async fn values(&self) -> TestResult<Vec<(i32, Option<i32>)>> {
        let rows = self.rows().await?;
        Ok(rows.into_iter().map(|(id, row)| (id, row.v)).collect())
    }

    async fn live_files(&self) -> TestResult<Vec<DataFile>> {
        let table = self.load().await?;
        let Some(snapshot) = table.metadata().current_snapshot() else {
            return Ok(vec![]);
        };
        let mut files = vec![];
        for manifest in table.manifest_list_reader(snapshot).load().await?.entries() {
            let manifest = table.manifest_reader().read(manifest).await?;
            let live = manifest.entries().iter().filter(|entry| entry.is_alive());
            files.extend(live.map(|entry| entry.data_file().clone()));
        }
        Ok(files)
    }

    async fn data_files(&self) -> TestResult<BTreeSet<String>> {
        let files = self.live_files().await?;
        let data = |file: &&DataFile| file.content_type() == DataContentType::Data;
        Ok(files
            .iter()
            .filter(data)
            .map(|file| file.file_path().to_string())
            .collect())
    }

    async fn delete_files(&self) -> TestResult<Vec<DataFile>> {
        let mut files = self.live_files().await?;
        files.retain(|file| file.content_type() != DataContentType::Data);
        Ok(files)
    }

    async fn snapshots(&self) -> TestResult<usize> {
        Ok(self.load().await?.metadata().snapshots().count())
    }

    async fn operation(&self) -> TestResult<Operation> {
        let table = self.load().await?;
        let snapshot = table.metadata().current_snapshot().ok_or("no snapshot")?;
        Ok(snapshot.summary().operation.clone())
    }
}

/// [`version_3_tables`], and those that are rewritten although they ask for merge-on-read.
fn all_tables() -> Vec<(Origin, bool, &'static str)> {
    let mut tables = version_3_tables();
    tables.extend([false, true].map(|p| (Origin::Version2, p, MERGE_ON_READ)));
    tables
}

fn version_3_tables() -> Vec<(Origin, bool, &'static str)> {
    let mut tables = vec![];
    for origin in [Origin::CreatedAsV3, Origin::UpgradedFromV2] {
        for partitioned in [false, true] {
            for mode in [COPY_ON_WRITE, MERGE_ON_READ] {
                tables.push((origin, partitioned, mode));
            }
        }
    }
    tables
}

/// Whether a row with this `id` and `v` matches, or `None` if that is null.
type Condition = Box<dyn Fn(i32, Option<i32>) -> Option<bool> + Send>;

/// A small deterministic generator, so that failures reproduce from the seed.
struct Random(u64);

impl Random {
    fn below(&mut self, limit: u64) -> i32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit) as i32
    }

    fn value(&mut self) -> Option<i32> {
        Some(self.below(5)).filter(|v| *v != 4)
    }

    /// A condition as SQL, and as a function that returns `None` where SQL has null.
    fn condition(&mut self) -> (String, Condition) {
        let k = self.below(4);
        match self.below(6) {
            0 => (format!("v < {k}"), Box::new(move |_, v| Some(v? < k))),
            1 => (format!("NOT v = {k}"), Box::new(move |_, v| Some(v? != k))),
            2 => ("v IS NULL".into(), Box::new(|_, v| Some(v.is_none()))),
            3 => (
                format!("v = {k} OR id % 3 = 0"),
                Box::new(move |id, v| match v.map(|v| v == k) {
                    Some(true) => Some(true),
                    _ if id % 3 == 0 => Some(true),
                    other => other,
                }),
            ),
            4 => (
                format!("v >= {k} AND id % 2 = 1"),
                Box::new(move |id, v| match v.map(|v| v >= k) {
                    _ if id % 2 != 1 => Some(false),
                    other => other,
                }),
            ),
            _ => (format!("id = {k}"), Box::new(move |id, _| Some(id == k))),
        }
    }
}

fn sql_value(v: Option<i32>) -> String {
    v.map_or("NULL".to_string(), |v| v.to_string())
}

fn sql_values(rows: &[(i32, Option<i32>)]) -> String {
    let rows: Vec<_> = rows
        .iter()
        .map(|(id, v)| format!("({id}, {})", sql_value(*v)))
        .collect();
    rows.join(", ")
}

/// Runs random statements one after another, and checks every row, its lineage and the
/// count against a row-by-row model.
async fn check_random_statements(
    origin: Origin,
    partitioned: bool,
    mode: &'static str,
    seed: u64,
) -> TestResult {
    let version_3 = origin != Origin::Version2;
    let mut random = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut next_id = 0;
    let mut new_rows = |random: &mut Random| {
        let count = 1 + random.below(6);
        let ids = next_id..next_id + count;
        next_id += count;
        ids.map(|id| (id, random.value())).collect::<Vec<_>>()
    };
    let files: Vec<_> = (0..3).map(|_| sql_values(&new_rows(&mut random))).collect();
    let files: Vec<_> = files.iter().map(String::as_str).collect();
    let table = TestTable::with_files(origin, partitioned, mode, &files).await?;
    let mut statements = files.iter().map(|f| f.to_string()).collect::<Vec<_>>();

    for _ in 0..7 {
        let before = table.rows().await?;
        let next_row_id = table.load().await?.metadata().next_row_id() as i64;
        let snapshots = table.snapshots().await?;
        // The new value of each changed row, and `None` for a deleted one.
        let mut changed: BTreeMap<i32, Option<Option<i32>>> = BTreeMap::new();
        let mut inserted = vec![];
        let sql = match random.below(8) {
            0 => {
                inserted = new_rows(&mut random);
                format!("INSERT INTO t VALUES {}", sql_values(&inserted))
            }
            1 | 2 => {
                let (sql, applies) = random.condition();
                let rows = before.iter();
                changed.extend(
                    rows.filter(|(id, row)| applies(**id, row.v) == Some(true))
                        .map(|(id, _)| (*id, None)),
                );
                format!("DELETE FROM t WHERE {sql}")
            }
            3..=5 => {
                let (sql, applies) = random.condition();
                let rows = before.iter();
                changed.extend(
                    rows.filter(|(id, row)| applies(**id, row.v) == Some(true))
                        .map(|(id, row)| (*id, Some(row.v.map(|v| (v + id) % 4)))),
                );
                format!("UPDATE t SET v = (v + id) % 4 WHERE {sql}")
            }
            _ => {
                let mut source: Vec<_> = before
                    .keys()
                    .filter(|_| random.below(2) == 0)
                    .copied()
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|id| (id, random.value()))
                    .collect();
                for (id, row) in &before {
                    match source.iter().find(|(source, _)| source == id) {
                        Some((_, Some(0))) => _ = changed.insert(*id, None),
                        Some((_, Some(v))) => _ = changed.insert(*id, Some(Some(*v))),
                        Some((_, None)) => {}
                        None if row.v == Some(2) => _ = changed.insert(*id, None),
                        None => {}
                    }
                }
                inserted = new_rows(&mut random);
                source.extend(&inserted);
                inserted.retain(|(_, v)| *v != Some(1));
                format!(
                    "MERGE INTO t AS t USING (VALUES {}) AS s(id, v) ON t.id = s.id
                     WHEN MATCHED AND s.v = 0 THEN DELETE
                     WHEN MATCHED AND s.v > 0 THEN UPDATE SET v = s.v
                     WHEN NOT MATCHED AND s.v IS DISTINCT FROM 1
                       THEN INSERT VALUES (s.id, s.v)
                     WHEN NOT MATCHED BY SOURCE AND t.v = 2 THEN DELETE",
                    sql_values(&source)
                )
            }
        };
        statements.push(sql.clone());
        let context =
            format!("{origin:?}, {partitioned}, {mode}, {seed}: {statements:#?}");

        let count = table
            .run(&sql)
            .await
            .map_err(|e| format!("{context}\n{e}"))?;
        let after = table.rows().await.map_err(|e| format!("{context}\n{e}"))?;
        assert_eq!(count as usize, changed.len() + inserted.len(), "{context}");
        let commits = usize::from(count > 0);
        assert_eq!(table.snapshots().await?, snapshots + commits, "{context}");

        let committed = table.load().await?.metadata().last_sequence_number();
        let mut expected = before.clone();
        for (id, change) in &changed {
            match change {
                None => _ = expected.remove(id),
                Some(v) => {
                    let row = expected.get_mut(id).unwrap();
                    row.v = *v;
                    row.updated_at = version_3.then_some(committed);
                }
            }
        }
        let had_row_ids = before.values().all(|row| row.row_id.is_some());
        for (id, row) in expected.iter().filter(|_| had_row_ids) {
            assert_eq!(after.get(id), Some(row), "row {id} of {context}");
        }
        for (id, v) in &inserted {
            let row = after.get(id).ok_or("an inserted row is missing")?;
            assert_eq!(
                (row.v, row.updated_at),
                (*v, version_3.then_some(committed)),
                "{context}"
            );
            let new_id = version_3.then_some(next_row_id);
            assert!(row.row_id >= new_id, "row {id} of {context}");
        }
        expected.extend(inserted.iter().map(|(id, _)| (*id, after[id])));
        let values = |rows: &BTreeMap<i32, Row>| {
            rows.iter()
                .map(|(id, row)| (*id, row.v))
                .collect::<Vec<_>>()
        };
        assert_eq!(values(&after), values(&expected), "{context}");
        if count > 0 && version_3 {
            assert!(after.values().all(|row| row.row_id.is_some()), "{context}");
        }
        let deletes = table.delete_files().await?;
        let may_mark = version_3 && mode == MERGE_ON_READ;
        assert!(may_mark || deletes.is_empty(), "{context}");
        let referenced: HashSet<_> = deletes
            .iter()
            .map(|file| file.referenced_data_file())
            .collect();
        assert_eq!(referenced.len(), deletes.len(), "{context}");
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn agrees_with_a_row_by_row_model() -> TestResult {
    let mut checks = JoinSet::new();
    for (origin, partitioned, mode) in all_tables() {
        for seed in 1..=5 {
            checks.spawn(check_random_statements(origin, partitioned, mode, seed));
        }
    }
    while let Some(check) = checks.join_next().await {
        check??;
    }
    Ok(())
}

/// Updated rows keep their ID and unchanged rows also their sequence number, however
/// often they move.
#[tokio::test]
async fn rows_keep_their_lineage_through_repeated_merges() -> TestResult {
    for (origin, partitioned, mode) in version_3_tables() {
        let files = ["(1, 0), (2, 0), (3, 1)", "(4, 1), (5, 1)"];
        let table = TestTable::with_files(origin, partitioned, mode, &files).await?;
        // Gives the rows of an upgraded table their IDs.
        table.run("INSERT INTO t VALUES (6, 0)").await?;
        let mut rows = table.rows().await?;
        for v in [10, 11, 0] {
            let sql = format!(
                "MERGE INTO t AS t USING (VALUES (1, {v}), (5, {v})) AS s(id, v)
                 ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = s.v"
            );
            assert_eq!(table.run(&sql).await?, 2);
            let committed = table.load().await?.metadata().last_sequence_number();
            for id in [1, 5] {
                let row = rows.get_mut(&id).unwrap();
                row.v = Some(v);
                row.updated_at = Some(committed);
            }
            assert_eq!(table.rows().await?, rows, "{origin:?} {partitioned} {mode}");
        }
        let sql = "MERGE INTO t AS t USING (VALUES (1), (2), (6), (7)) AS s(id)
                   ON t.id = s.id WHEN MATCHED THEN DELETE
                   WHEN NOT MATCHED THEN INSERT VALUES (s.id, 7)";
        assert_eq!(table.run(sql).await?, 4);
        rows.retain(|id, _| ![1, 2, 6].contains(id));
        let after = table.rows().await?;
        let used = rows.values().filter_map(|row| row.row_id).max();
        assert!(after[&7].row_id > used);
        rows.insert(7, after[&7]);
        assert_eq!(after, rows, "{origin:?} {partitioned} {mode}");
    }
    Ok(())
}

/// Deletes written by others, as position or equality delete files, stay in force when
/// statements change other rows of the same data files.
#[tokio::test]
async fn deleted_rows_never_come_back() -> TestResult {
    for upgrade in [false, true] {
        for (_, partitioned, mode) in all_tables().into_iter().take(4) {
            let context = format!("{upgrade} {partitioned} {mode}");
            let (table, mut fixture) =
                TestTable::build(FormatVersion::V2, partitioned, mode).await?;
            let batch = |ids: &[i32]| {
                let values = vec![0; ids.len()];
                RecordBatch::try_from_iter_with_nullable([
                    (
                        "id",
                        Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef,
                        false,
                    ),
                    ("v", Arc::new(Int32Array::from(values)) as ArrayRef, true),
                ])
            };
            let files = fixture
                .append()
                .file(batch(&[1, 2, 3, 4])?)
                .file(batch(&[5, 6, 7])?)
                .commit()
                .await?;
            let deleted = [(&files[0], 0), (&files[0], 3), (&files[1], 1)];
            fixture.delete_positions(&deleted).await?;
            TestTable::delete_equal_ids(&mut fixture, 7).await?;
            if upgrade {
                table.upgrade().await?;
            }
            assert_eq!(table.values().await?, [2, 3, 5].map(|id| (id, Some(0))));

            assert_eq!(table.run("UPDATE t SET v = v + 1 WHERE id <= 2").await?, 1);
            let expected = [(2, Some(1)), (3, Some(0)), (5, Some(0))];
            assert_eq!(table.values().await?, expected, "{context}");
            assert_eq!(table.run("UPDATE t SET v = v + 1 WHERE id >= 3").await?, 2);
            assert_eq!(table.values().await?, [2, 3, 5].map(|id| (id, Some(1))));
            let merge = "MERGE INTO t AS t USING (VALUES (1), (2), (3), (7)) AS s(id)
                         ON t.id = s.id WHEN MATCHED AND t.id = 3 THEN DELETE
                         WHEN MATCHED THEN UPDATE SET v = 9
                         WHEN NOT MATCHED THEN INSERT VALUES (s.id, 8)";
            assert_eq!(table.run(merge).await?, 4);
            let expected = [(1, Some(8)), (2, Some(9)), (5, Some(1)), (7, Some(8))];
            assert_eq!(table.values().await?, expected, "{context}");
            assert_eq!(table.run("DELETE FROM t WHERE id IN (4, 5, 6)").await?, 1);
            let expected = [(1, Some(8)), (2, Some(9)), (7, Some(8))];
            assert_eq!(table.values().await?, expected, "{context}");
            assert_eq!(table.run("DELETE FROM t").await?, 3, "{context}");
            assert_eq!(table.values().await?, [], "{context}");
        }
    }
    Ok(())
}

/// Merge-on-read keeps the data files, replaces each file's deletion vector, and commits
/// new rows and deletes together.
#[tokio::test]
async fn merge_on_read_marks_rows_as_deleted() -> TestResult {
    for origin in [Origin::CreatedAsV3, Origin::UpgradedFromV2] {
        let files = ["(1, 0), (2, 0), (3, 0), (7, 0)", "(4, 0), (5, 0)"];
        let table = TestTable::with_files(origin, false, MERGE_ON_READ, &files).await?;
        let original = table.data_files().await?;
        let snapshots = table.snapshots().await?;

        assert_eq!(table.run("DELETE FROM t WHERE id IN (1, 4)").await?, 2);
        assert_eq!(table.data_files().await?, original);
        assert_eq!(table.delete_files().await?.len(), 2);
        assert_eq!(table.operation().await?, Operation::Delete);

        assert_eq!(table.run("UPDATE t SET v = 1 WHERE id = 2").await?, 1);
        assert_eq!(table.operation().await?, Operation::Overwrite);
        let after = table.data_files().await?;
        assert!(after.is_superset(&original));
        assert_eq!(after.len(), 3);
        let deletes = table.delete_files().await?;
        assert_eq!(deletes.len(), 2);
        assert!(
            deletes
                .iter()
                .all(|file| file.file_format() == DataFileFormat::Puffin)
        );
        assert_eq!(deletes.iter().map(DataFile::record_count).sum::<u64>(), 3);
        assert_eq!(table.snapshots().await?, snapshots + 2);

        let merge = "MERGE INTO t AS t USING (VALUES (3, 3), (6, 6)) AS s(id, v)
                     ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = s.v
                     WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v)";
        assert_eq!(table.run(merge).await?, 2);
        assert_eq!(table.snapshots().await?, snapshots + 3);
        assert!(table.data_files().await?.is_superset(&after));
        let expected = [
            (2, Some(1)),
            (3, Some(3)),
            (5, Some(0)),
            (6, Some(6)),
            (7, Some(0)),
        ];
        assert_eq!(table.values().await?, expected);
    }
    Ok(())
}

/// Files whose rows are all deleted leave the table with their deletion vectors, and
/// nothing is written.
#[tokio::test]
async fn drops_files_without_rows() -> TestResult {
    for (origin, partitioned, mode) in all_tables() {
        let context = format!("{origin:?} {partitioned} {mode}");
        let files = ["(1, 0), (2, 0)", "(3, 1), (4, 1)"];
        let table = TestTable::with_files(origin, partitioned, mode, &files).await?;
        let original = table.data_files().await?;
        table.run("DELETE FROM t WHERE id = 3").await?;
        let sql = "DELETE FROM t WHERE v = 0";
        assert_eq!(table.run(sql).await?, 2);
        assert_eq!(table.operation().await?, Operation::Delete, "{context}");
        let after = table.data_files().await?;
        assert_eq!(after.len(), 1, "{context}");
        let marks = mode == MERGE_ON_READ && origin != Origin::Version2;
        assert_eq!(after.is_subset(&original), marks, "{context}");
        assert_eq!(table.values().await?, [(4, Some(1))], "{context}");

        let sql = "MERGE INTO t AS t USING (VALUES (4)) AS s(id) ON t.id = s.id
                   WHEN MATCHED THEN DELETE";
        assert_eq!(table.run(sql).await?, 1);
        assert_eq!(table.live_files().await?, [], "{context}");
        assert_eq!(table.values().await?, []);
        assert_eq!(table.run("DELETE FROM t").await?, 0);
        table.run("INSERT INTO t VALUES (5, 0), (6, NULL)").await?;
        assert_eq!(table.run("DELETE FROM t").await?, 2);
        assert_eq!(table.live_files().await?, [], "{context}");
    }
    Ok(())
}

/// Version 2 has no deletion vectors, so merge-on-read falls back to rewriting files.
#[tokio::test]
async fn version_2_tables_are_always_rewritten() -> TestResult {
    let table = TestTable::create(FormatVersion::V2, false, MERGE_ON_READ).await?;
    table.run("INSERT INTO t VALUES (1, 1), (2, 2)").await?;
    let before = table.data_files().await?;
    table.run("UPDATE t SET v = 0 WHERE id = 1").await?;
    table.run("DELETE FROM t WHERE id = 2").await?;
    assert!(table.data_files().await?.is_disjoint(&before));
    assert_eq!(table.delete_files().await?, []);
    assert_eq!(table.values().await?, [(1, Some(0))]);
    Ok(())
}

#[tokio::test]
async fn rejects_an_unknown_mode() -> TestResult {
    let table = TestTable::create(FormatVersion::V2, false, "sometimes").await?;
    for sql in [
        "DELETE FROM t WHERE id = 1",
        "UPDATE t SET v = 1",
        "MERGE INTO t AS t USING (VALUES (1)) AS s(id) ON t.id = s.id
         WHEN MATCHED THEN DELETE",
    ] {
        let error = table.run(sql).await.unwrap_err().to_string();
        assert!(error.contains("'sometimes'"), "{error}");
    }
    Ok(())
}

/// A commit after planning fails the statement and stays in the table.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rejects_concurrent_commits() -> TestResult {
    let mut checks = JoinSet::new();
    for (origin, partitioned, mode) in all_tables() {
        for other in [
            "INSERT INTO t VALUES (9, 0)",
            "DELETE FROM t WHERE id = 2",
            "UPDATE t SET v = 5 WHERE id = 1",
        ] {
            checks.spawn(check_concurrent_commit(origin, partitioned, mode, other));
        }
    }
    while let Some(check) = checks.join_next().await {
        check??;
    }
    Ok(())
}

async fn check_concurrent_commit(
    origin: Origin,
    partitioned: bool,
    mode: &'static str,
    other: &str,
) -> TestResult {
    for sql in [
        "DELETE FROM t WHERE v = 0",
        "DELETE FROM t",
        "UPDATE t SET v = 7 WHERE id < 10",
        "MERGE INTO t AS t USING (VALUES (1), (9)) AS s(id) ON t.id = s.id
         WHEN MATCHED THEN UPDATE SET v = 8
         WHEN NOT MATCHED THEN INSERT VALUES (s.id, 8)",
    ] {
        let files = ["(1, 0), (2, 0)", "(3, 1)"];
        let table = TestTable::with_files(origin, partitioned, mode, &files).await?;
        let plan = table.plan(sql).await?;
        table.run(other).await?;
        let before = (table.rows().await?, table.snapshots().await?);
        let error = collect(plan, table.ctx.task_ctx()).await.unwrap_err();
        let stale = ErrorKind::Commit(CommitErrorKind::StaleSnapshot);
        assert_eq!(from_datafusion_error(error).kind(), stale, "{sql} {other}");
        let after = (table.rows().await?, table.snapshots().await?);
        assert_eq!(after, before, "{sql} {other}");
    }
    Ok(())
}

/// Rows were assigned to partitions of the planned spec, so a new one fails the commit.
/// Afterwards, rows of files with the old spec move to the new one.
#[tokio::test]
async fn follows_partition_spec_changes() -> TestResult {
    for (origin, partitioned, mode) in all_tables() {
        let files = ["(1, 0), (2, 0), (3, 1)"];
        let table = TestTable::with_files(origin, partitioned, mode, &files).await?;
        let update = "UPDATE t SET v = v + 10 WHERE id <> 2";
        let plan = table.plan(update).await?;
        let tx = Transaction::new(&table.load().await?);
        let action = tx.update_partition_spec();
        let action = if partitioned {
            action.remove_field("v")
        } else {
            action.add_field("id_bucket", "id", Transform::Bucket(4))
        };
        action.apply(tx)?.commit(table.catalog.as_ref()).await?;
        let error = collect(plan, table.ctx.task_ctx()).await.unwrap_err();
        let changed = ErrorKind::Commit(CommitErrorKind::PartitionSpecChanged);
        assert_eq!(from_datafusion_error(error).kind(), changed);
        assert_eq!(
            table.values().await?,
            [(1, Some(0)), (2, Some(0)), (3, Some(1))]
        );

        assert_eq!(table.run(update).await?, 2);
        assert_eq!(table.run("DELETE FROM t WHERE id = 2").await?, 1);
        assert_eq!(table.run(update).await?, 2);
        assert_eq!(table.values().await?, [(1, Some(20)), (3, Some(21))]);
    }
    Ok(())
}

/// Rows for which the condition is null stay as they are.
#[tokio::test]
async fn null_conditions_match_no_row() -> TestResult {
    for (origin, partitioned, mode) in all_tables() {
        let files = ["(1, NULL), (2, 0), (3, 1)"];
        let table = TestTable::with_files(origin, partitioned, mode, &files).await?;
        for (sql, count) in [
            ("DELETE FROM t WHERE NULL", 0),
            ("DELETE FROM t WHERE v = NULL", 0),
            ("UPDATE t SET v = 9 WHERE v NOT IN (0, 1, NULL)", 0),
            ("DELETE FROM t WHERE v > 5 AND v < 3", 0),
            ("DELETE FROM t WHERE id > 100", 0),
            ("UPDATE t SET v = 2 WHERE v <> 1", 1),
            ("DELETE FROM t WHERE NOT (v = 1)", 1),
            ("DELETE FROM t WHERE v IS NULL OR v = 7", 1),
        ] {
            let snapshots = table.snapshots().await?;
            assert_eq!(table.run(sql).await?, count, "{sql}");
            assert_eq!(
                table.snapshots().await?,
                snapshots + count as usize,
                "{sql}"
            );
        }
        assert_eq!(table.values().await?, [(3, Some(1))]);
    }
    Ok(())
}

/// An update reads the row's old values, only computes new ones for matching rows, and
/// moves a row whose partition value changes.
#[tokio::test]
async fn updates_use_the_old_values_of_matching_rows() -> TestResult {
    for (origin, partitioned, mode) in all_tables() {
        let files = ["(1, 0), (2, 4), (3, 5)"];
        let table = TestTable::with_files(origin, partitioned, mode, &files).await?;
        assert_eq!(table.run("UPDATE t SET v = 20 / v WHERE v <> 0").await?, 2);
        assert_eq!(
            table.values().await?,
            [(1, Some(0)), (2, Some(5)), (3, Some(4))]
        );
        assert_eq!(table.count("SELECT count(*) FROM t WHERE v = 5").await?, 1);
        let sql = "UPDATE t AS x SET id = x.v + 10, v = x.id WHERE x.v >= 4";
        assert_eq!(table.run(&sql.replace("t AS", "iceberg.ns.t AS")).await?, 2);
        assert_eq!(
            table.values().await?,
            [(1, Some(0)), (14, Some(3)), (15, Some(2))]
        );
        assert_eq!(table.count("SELECT count(*) FROM t WHERE v = 3").await?, 1);
        let error = table.run("UPDATE t SET id = NULL").await.unwrap_err();
        assert!(error.to_string().contains("non-nullable"), "{error}");
        assert_eq!(table.run("UPDATE t SET v = v WHERE id = 1").await?, 1);
    }
    Ok(())
}

/// DataFusion doesn't pass these conditions and values on in full, or they'd need another
/// scan, so the statements must fail instead of changing the wrong rows.
#[tokio::test]
async fn rejects_subqueries_and_joins() -> TestResult {
    let files = ["(1, 1), (2, 2), (3, 3)"];
    let origin = Origin::CreatedAsV3;
    let table = TestTable::with_files(origin, false, COPY_ON_WRITE, &files).await?;
    let before = (table.rows().await?, table.snapshots().await?);
    table
        .ctx
        .sql("CREATE TABLE other AS VALUES (1, 10), (2, 20)")
        .await?;
    for condition in [
        "id IN (SELECT column1 FROM other)",
        "id NOT IN (SELECT column1 FROM other)",
        "v = 1 AND id IN (SELECT column1 FROM other)",
        "EXISTS (SELECT 1 FROM other WHERE column1 = id)",
        "NOT EXISTS (SELECT 1 FROM other WHERE column1 = id)",
        "id = (SELECT max(column1) FROM other)",
        "id = (SELECT max(column1) FROM other WHERE column1 <= v)",
        "id = ANY (SELECT column1 FROM other)",
    ] {
        for sql in [
            format!("DELETE FROM t WHERE {condition}"),
            format!("UPDATE t SET v = 0 WHERE {condition}"),
        ] {
            assert!(table.run(&sql).await.is_err(), "{sql}");
        }
    }
    for sql in [
        "UPDATE t SET v = (SELECT max(column1) FROM other)",
        "UPDATE t SET v = (SELECT max(column2) FROM other WHERE column1 = id)",
        "UPDATE t SET v = column2 FROM other WHERE id = column1",
        "UPDATE t SET v = 0 LIMIT 1",
        "DELETE FROM t USING other WHERE id = column1",
        "DELETE FROM t WHERE id > 0 LIMIT 1",
        "DELETE FROM t ORDER BY id LIMIT 1",
    ] {
        assert!(table.run(sql).await.is_err(), "{sql}");
    }
    assert_eq!((table.rows().await?, table.snapshots().await?), before);
    Ok(())
}

/// The optimizer may move an expression that repeats out of the condition or value, and
/// DataFusion doesn't pass it on. The statement then fails, or does the right thing.
#[tokio::test]
async fn repeated_expressions_never_change_the_wrong_rows() -> TestResult {
    for mode in [COPY_ON_WRITE, MERGE_ON_READ] {
        for (sql, expected) in [
            (
                "DELETE FROM t WHERE abs(v) = 1 OR abs(v) = 2",
                vec![(3, Some(3))],
            ),
            (
                "UPDATE t SET id = abs(v) * 2, v = abs(v) * 2 + 1 WHERE v > 1",
                vec![(1, Some(1)), (4, Some(5)), (6, Some(7))],
            ),
        ] {
            let files = ["(1, 1), (2, 2), (3, 3)"];
            let origin = Origin::CreatedAsV3;
            let table = TestTable::with_files(origin, false, mode, &files).await?;
            let before = table.values().await?;
            let result = table.run(sql).await;
            if let Err(error) = &result {
                let expected = "an expression that occurs more than once";
                assert!(error.to_string().contains(expected), "{error}");
            }
            let expected = if result.is_ok() { expected } else { before };
            assert_eq!(table.values().await?, expected, "{sql}");
        }
    }
    Ok(())
}

/// Statements read only the files that may hold a matching row, but all rows of those they
/// rewrite.
#[tokio::test]
async fn reads_only_files_that_may_match() -> TestResult {
    for (origin, partitioned, mode) in version_3_tables() {
        for eager in [false, true] {
            let files = ["(1, 0), (2, 0)", "(3, 1), (4, 1)", "(5, 2)"];
            let table = TestTable::with_files(origin, partitioned, mode, &files).await?;
            let set = format!("SET iceberg.execution.eager_file_planning = {eager}");
            table.ctx.sql(&set).await?;
            let sql = "UPDATE t SET v = 1 WHERE v = 1 AND id = 3";
            let plan = table.plan(sql).await?;
            let text = displayable(plan.as_ref()).indent(false).to_string();
            let filter = match (mode, eager) {
                (_, true) => "planned_files=1",
                (COPY_ON_WRITE, _) => "file_predicate=",
                _ => ", predicate=",
            };
            assert!(text.contains(filter), "{text}");
            let before = table.data_files().await?;
            assert_eq!(table.run(sql).await?, 1);
            let kept = table.data_files().await?.intersection(&before).count();
            assert_eq!(kept, if mode == COPY_ON_WRITE { 2 } else { 3 }, "{text}");
            assert_eq!(table.rows().await?.len(), 5);
        }
    }
    Ok(())
}

/// Every way to read or count rows leaves out those that deletion vectors and position
/// delete files delete.
#[tokio::test]
async fn all_scan_paths_apply_deletes() -> TestResult {
    let ids: Vec<i32> = (0..200).collect();
    let values: Vec<i32> = ids.iter().map(|id| id / 100).collect();
    let batch = RecordBatch::try_from_iter_with_nullable([
        ("id", Arc::new(Int32Array::from(ids)) as ArrayRef, false),
        ("v", Arc::new(Int32Array::from(values)) as ArrayRef, true),
    ])?;
    for (position_deletes, vectors) in [(true, false), (false, true), (true, true)] {
        let (table, mut fixture) =
            TestTable::build(FormatVersion::V2, false, MERGE_ON_READ).await?;
        let files = fixture
            .append()
            .file(batch.slice(0, 100))
            .file(batch.slice(100, 100))
            .commit()
            .await?;
        let mut live: Vec<i32> = (0..200).collect();
        if position_deletes {
            let deleted: Vec<_> = (0..95).map(|pos| (&files[0], pos)).collect();
            fixture.delete_positions(&deleted).await?;
            live.retain(|id| *id >= 95);
        }
        if vectors {
            table.upgrade().await?;
            table.run("DELETE FROM t WHERE id > 101").await?;
            live.retain(|id| *id <= 101);
        }
        let count = |keep: &dyn Fn(i32) -> bool| {
            live.iter().filter(|id| keep(**id)).count() as i64
        };
        for eager in [false, true] {
            for partitions in [1, 4] {
                for set in [
                    format!("SET iceberg.execution.eager_file_planning = {eager}"),
                    format!("SET datafusion.execution.target_partitions = {partitions}"),
                ] {
                    table.ctx.sql(&set).await?;
                }
                let capped = |n: i64| (live.len() as i64).min(n);
                for (query, expected) in [
                    ("SELECT count(*) FROM t", count(&|_| true)),
                    ("SELECT count(1) FROM t", count(&|_| true)),
                    ("SELECT count(id) FROM t", count(&|_| true)),
                    ("SELECT count(DISTINCT id) FROM t", count(&|_| true)),
                    (
                        "SELECT count(*) FROM t WHERE id >= 90",
                        count(&|id| id >= 90),
                    ),
                    ("SELECT count(*) FROM t WHERE id < 90", count(&|id| id < 90)),
                    ("SELECT count(*) FROM t WHERE v = 1", count(&|id| id >= 100)),
                    (
                        "SELECT count(*) FROM (SELECT * FROM t LIMIT 50)",
                        capped(50),
                    ),
                    (
                        "SELECT count(*) FROM (SELECT v FROM t WHERE v = 0 LIMIT 50)",
                        count(&|id| id < 100).min(50),
                    ),
                    (
                        "SELECT count(*) FROM (SELECT id FROM t LIMIT 150 OFFSET 3)",
                        (count(&|_| true) - 3).min(150),
                    ),
                    ("SELECT CAST(min(id) AS BIGINT) FROM t", i64::from(live[0])),
                    (
                        "SELECT CAST(max(id) AS BIGINT) FROM t",
                        i64::from(live[live.len() - 1]),
                    ),
                ] {
                    let context = format!(
                        "{query}: {position_deletes} {vectors} {eager} {partitions}"
                    );
                    assert_eq!(table.count(query).await?, expected, "{context}");
                }
                let scan = table.plan("SELECT id FROM t").await?;
                let rows = StatisticsContext::new()
                    .compute_arc(&scan, &StatisticsArgs::new())?
                    .num_rows;
                assert_eq!(rows.is_exact(), Some(false), "{rows:?}");
                assert!(rows.get_value() >= Some(&live.len()), "{rows:?}");
            }
        }
    }
    Ok(())
}

/// The other statement deletes a row of a file that this one has already read, so its row
/// would come back if this one committed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rejects_a_commit_between_the_scan_and_the_sink() -> TestResult {
    let statements = [
        "UPDATE t SET v = 7 WHERE id = 1",
        "DELETE FROM t WHERE id = 1",
        "MERGE INTO t AS t USING (VALUES (1)) AS s(id) ON t.id = s.id
         WHEN MATCHED THEN UPDATE SET v = 8",
    ];
    for (origin, partitioned, mode) in all_tables() {
        for sql in statements {
            let context = format!("{origin:?} {partitioned} {mode} {sql}");
            let files = ["(1, 0), (2, 0), (3, 0), (4, 0)"];
            let table = TestTable::with_files(origin, partitioned, mode, &files).await?;
            table.run("DELETE FROM t WHERE id = 4").await?;
            let plan = table.plan(sql).await?;
            let exec = plan.downcast_ref::<DataSinkExec>().ok_or("no sink")?;
            let task_ctx = table.ctx.task_ctx();
            let written =
                collect(Arc::clone(exec.input()), Arc::clone(&task_ctx)).await?;

            table.run("DELETE FROM t WHERE id = 2").await?;
            let before = (table.rows().await?, table.snapshots().await?);
            let written = RecordBatchStreamAdapter::new(
                exec.input().schema(),
                futures::stream::iter(written.into_iter().map(Ok)),
            );
            let result = exec.sink().write_all(Box::pin(written), &task_ctx).await;
            let stale = ErrorKind::Commit(CommitErrorKind::StaleSnapshot);
            let error = from_datafusion_error(result.unwrap_err());
            assert_eq!(error.kind(), stale, "{context}");
            let after = (table.rows().await?, table.snapshots().await?);
            assert_eq!(after, before, "{context}");

            assert_eq!(table.run(sql).await?, 1, "{context}");
            let ids: Vec<_> = table.values().await?.iter().map(|(id, _)| *id).collect();
            let deletes = sql.starts_with("DELETE");
            assert_eq!(ids, if deletes { vec![3] } else { vec![1, 3] }, "{context}");
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_one_of_two_concurrent_updates_commits() -> TestResult {
    for (origin, partitioned, mode) in all_tables() {
        let context = format!("{origin:?} {partitioned} {mode}");
        let files = ["(1, 0), (2, 0)"];
        let table = TestTable::with_files(origin, partitioned, mode, &files).await?;
        for round in 1..=3 {
            let snapshots = table.snapshots().await?;
            let (a, b) = (round * 10, round * 10 + 1);
            let update = |v| format!("UPDATE t SET v = {v} WHERE id = 1");
            let plan_a = table.plan(&update(a)).await?;
            let plan_b = table.plan(&update(b)).await?;
            let (task_a, task_b) = (table.ctx.task_ctx(), table.ctx.task_ctx());
            let (result_a, result_b) = tokio::join!(
                tokio::spawn(collect(plan_a, task_a)),
                tokio::spawn(collect(plan_b, task_b)),
            );
            let (winner, error) = match (result_a?, result_b?) {
                (Ok(_), Err(error)) => (a, error),
                (Err(error), Ok(_)) => (b, error),
                other => return Err(format!("{context}: {other:?}").into()),
            };
            let stale = ErrorKind::Commit(CommitErrorKind::StaleSnapshot);
            assert_eq!(from_datafusion_error(error).kind(), stale, "{context}");
            let expected = [(1, Some(winner)), (2, Some(0))];
            assert_eq!(table.values().await?, expected, "{context}");
            assert_eq!(table.snapshots().await?, snapshots + 1, "{context}");
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deletes_read_only_the_columns_in_their_condition() -> TestResult {
    for origin in [Origin::CreatedAsV3, Origin::UpgradedFromV2] {
        for (mode, sql, reads_id) in [
            (COPY_ON_WRITE, "DELETE FROM t WHERE v = 1", true),
            (COPY_ON_WRITE, "DELETE FROM t", false),
            (MERGE_ON_READ, "DELETE FROM t WHERE v = 1", false),
            (MERGE_ON_READ, "DELETE FROM t", false),
        ] {
            let files = ["(1, 1), (2, 2)"];
            let table = TestTable::with_files(origin, false, mode, &files).await?;
            let plan = table.plan(sql).await?;
            let mut scanned = None;
            let mut pending = vec![Arc::clone(&plan)];
            while let Some(node) = pending.pop() {
                pending.extend(node.children().into_iter().cloned());
                if node.children().is_empty() {
                    scanned = Some(node.schema());
                }
            }
            let schema = scanned.ok_or("no scan")?;
            let reads = schema.column_with_name("id").is_some();
            assert_eq!(reads, reads_id, "{mode} {sql} {schema}");
            let deleted = collect(plan, table.ctx.task_ctx()).await?;
            let deleted = deleted[0].column(0).as_primitive::<UInt64Type>().value(0);
            let remaining = table.values().await?;
            assert_eq!(deleted as usize + remaining.len(), 2);
            assert!(!remaining.contains(&(1, Some(1))));
        }
    }
    Ok(())
}
