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
//! Writes the result of a `MERGE INTO`.

use std::fmt::{Display, Formatter};
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Int64Builder, LargeBinaryArray,
    LargeListBuilder, RecordBatch, StringBuilder, UInt64Array,
};
use datafusion::arrow::compute::{SortOptions, filter_record_batch, partition};
use datafusion::arrow::datatypes::{
    DataType, Field, Int8Type, Int64Type, Schema as ArrowSchema,
    SchemaRef as ArrowSchemaRef,
};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{exec_err, internal_err, plan_err};
use datafusion::error::Result;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{
    Distribution, EquivalenceProperties, LexRequirement, OrderingRequirements,
    Partitioning, PhysicalExpr, PhysicalSortRequirement,
};
use datafusion::physical_optimizer::sanity_checker::check_input_requirements;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    InputDistributionRequirements, PlanProperties,
};
use futures::TryStreamExt;
use iceberg::arrow::{PROJECTED_PARTITION_VALUE_COLUMN, schema_to_arrow_schema};
use iceberg::metadata_columns::{
    RESERVED_COL_NAME_FILE, RESERVED_COL_NAME_POS, schema_with_row_lineage,
};
use iceberg::spec::{FormatVersion, SchemaRef};
use iceberg::table::Table;
use iceberg::writer::IcebergWriterBuilder;

use crate::to_datafusion_error;
use crate::write::exec::{DATA_FILES_COL_NAME, encode_data_files, task_writer};
use crate::write::project::PartitionExpr;
use crate::write::task_writer::TaskWriter;

/// The column holding each input row's [`RowOp`].
pub(crate) const OP_COLUMN: &str = "__merge_op";
pub(crate) const CHANGED_FILE_COL_NAME: &str = "changed_file";
pub(crate) const DELETED_POSITIONS_COL_NAME: &str = "deleted_positions";
pub(crate) const AFFECTED_ROWS_COL_NAME: &str = "affected_rows";

/// What a merge does with a row. The input is sorted by descending value, so a target
/// row's change comes before the copies of it that its other matches produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i8)]
pub(crate) enum RowOp {
    /// A target row that no clause applies to.
    Keep = 0,
    Insert = 1,
    Update = 2,
    Delete = 3,
}

impl RowOp {
    fn try_from_i8(value: i8) -> Result<Self> {
        Ok(match value {
            0 => Self::Keep,
            1 => Self::Insert,
            2 => Self::Update,
            3 => Self::Delete,
            _ => return internal_err!("Unknown merge operation {value}"),
        })
    }
}

/// The type of the `_file` column. Rows share the text of their path.
pub(crate) const FILE_TYPE: DataType = DataType::Utf8View;

/// How a statement changes rows of existing data files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowChanges {
    /// It only inserts rows.
    None,
    /// Data files with changed rows are rewritten.
    CopyOnWrite,
    /// Changed rows are marked as deleted, and their new versions written to new files.
    MergeOnRead,
}

impl Display for RowChanges {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        f.write_str(match self {
            Self::None => "none",
            Self::CopyOnWrite => "copy-on-write",
            Self::MergeOnRead => "merge-on-read",
        })
    }
}

/// Writes the rows a `MERGE INTO`, `UPDATE` or `DELETE` inserts or changes. Data files with
/// changed rows are rewritten or, in merge-on-read mode, their changed rows are listed for
/// the sink to mark as deleted.
///
/// The input has the table's columns holding the merged values, then `_file` and
/// `_pos`, which identify the target row and are null for inserted rows, then [`OP_COLUMN`].
/// If the merge can move rows of a format version 3 table to new files, `_row_id` and
/// `_last_updated_sequence_number` follow the table's columns, null where the commit
/// assigns them. Every row of a target file must reach one task, sorted by `_file`, `_pos` and
/// descending operation. DataFusion's physical optimizer enforces this, and
/// execution fails without it.
///
/// Each task that rewrites files buffers a file's rows until the first changed one, and
/// drops them if there is none. The buffer is accounted for in the session's memory pool
/// and holds at most one file. Partitioned tables always use the fanout writer, because a
/// merge can move rows to other partitions.
///
/// The output is for [`IcebergMergeSink`](super::IcebergMergeSink): one row with the
/// Avro-encoded new data files and the number of changed rows, then one row for each
/// file with changed rows, with their positions unless the file was rewritten.
#[derive(Debug, Clone)]
pub struct IcebergMergeWriteExec {
    table: Table,
    input: Arc<dyn ExecutionPlan>,
    changes: RowChanges,
    file_schema: SchemaRef,
    row_schema: ArrowSchemaRef,
    plan_properties: Arc<PlanProperties>,
}

impl IcebergMergeWriteExec {
    /// With [`RowChanges::None`], the input needs no distribution or ordering.
    pub(crate) fn try_new(
        table: Table,
        input: Arc<dyn ExecutionPlan>,
        changes: RowChanges,
    ) -> Result<Self> {
        let mut file_schema = table.metadata().current_schema().clone();
        if changes != RowChanges::None
            && table.metadata().format_version() >= FormatVersion::V3
        {
            let schema = schema_with_row_lineage(&file_schema);
            file_schema = Arc::new(schema.map_err(to_datafusion_error)?);
        }
        let row_schema =
            schema_to_arrow_schema(&file_schema).map_err(to_datafusion_error)?;
        let input_schema = input.schema();
        let expected = row_schema
            .fields()
            .iter()
            .map(|field| (field.name().as_str(), field.data_type()))
            .chain([
                (RESERVED_COL_NAME_FILE, &FILE_TYPE),
                (RESERVED_COL_NAME_POS, &DataType::Int64),
                (OP_COLUMN, &DataType::Int8),
            ]);
        let actual = input_schema
            .fields()
            .iter()
            .map(|field| (field.name().as_str(), field.data_type()));
        if !actual.eq(expected) {
            return plan_err!(
                "The merge input doesn't match table {}: {input_schema}",
                table.identifier()
            );
        }
        let plan_properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Self::make_result_schema()),
            Partitioning::UnknownPartitioning(
                input.output_partitioning().partition_count(),
            ),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Ok(Self {
            table,
            input,
            changes,
            file_schema,
            row_schema: Arc::new(row_schema),
            plan_properties,
        })
    }

    /// The table this node writes to, as loaded when the node was planned.
    pub fn table(&self) -> &Table {
        &self.table
    }

    pub(crate) fn make_result_schema() -> ArrowSchemaRef {
        Arc::new(ArrowSchema::new(vec![
            Field::new(DATA_FILES_COL_NAME, DataType::LargeBinary, true),
            Field::new(CHANGED_FILE_COL_NAME, DataType::Utf8, true),
            Field::new_large_list(
                DELETED_POSITIONS_COL_NAME,
                Field::new_list_field(DataType::Int64, true),
                true,
            ),
            Field::new(AFFECTED_ROWS_COL_NAME, DataType::UInt64, false),
        ]))
    }

    /// The `_file`, `_pos` and operation columns.
    fn key_columns(&self) -> [Arc<dyn PhysicalExpr>; 3] {
        let first = self.row_schema.fields().len();
        [
            Arc::new(Column::new(RESERVED_COL_NAME_FILE, first)),
            Arc::new(Column::new(RESERVED_COL_NAME_POS, first + 1)),
            Arc::new(Column::new(OP_COLUMN, first + 2)),
        ]
    }
}

impl DisplayAs for IcebergMergeWriteExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
        write!(
            f,
            "IcebergMergeWriteExec: table={}, changes={}",
            self.table.identifier(),
            self.changes
        )
    }
}

impl ExecutionPlan for IcebergMergeWriteExec {
    fn name(&self) -> &str {
        "IcebergMergeWriteExec"
    }

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        let [file, ..] = self.key_columns();
        InputDistributionRequirements::new(vec![match self.changes {
            RowChanges::None => Distribution::UnspecifiedDistribution,
            _ => Distribution::KeyPartitioned(vec![file]),
        }])
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![self.changes != RowChanges::None]
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        if self.changes == RowChanges::None {
            return vec![None];
        }
        let [file, pos, op] = self.key_columns();
        let sort = |expr, descending| {
            let nulls_first = true;
            PhysicalSortRequirement::new(
                expr,
                Some(SortOptions {
                    descending,
                    nulls_first,
                }),
            )
        };
        vec![
            LexRequirement::new([sort(file, false), sort(pos, false), sort(op, true)])
                .map(Into::into),
        ]
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.plan_properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!(
                "IcebergMergeWriteExec expects exactly one child, but provided {}",
                children.len()
            );
        };
        Ok(Arc::new(Self::try_new(
            self.table.clone(),
            Arc::clone(input),
            self.changes,
        )?))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        // A file's rows in several tasks would be lost, so don't rely on the optimizer.
        let this: Arc<dyn ExecutionPlan> = Arc::new(self.clone());
        check_input_requirements(&this)?;
        let mut input = self.input.execute(partition, Arc::clone(&context))?;
        let mut task = MergeTask::new(
            RowWriter::try_new(
                task_writer(&self.table, Arc::clone(&self.file_schema), true)?,
                &self.table,
                Arc::clone(&self.row_schema),
            )?,
            self.changes == RowChanges::MergeOnRead,
            MemoryConsumer::new(format!("IcebergMergeWriteExec[{partition}]"))
                .register(context.memory_pool()),
        );
        let table = self.table.clone();
        let stream = futures::stream::once(async move {
            while let Some(batch) = input.try_next().await? {
                task.process(&batch).await?;
            }
            task.finish(&table).await
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Self::make_result_schema(),
            stream,
        )))
    }
}

/// Writes merged rows after checking them against the schema of the data files.
struct RowWriter<B: IcebergWriterBuilder> {
    writer: TaskWriter<B>,
    row_schema: ArrowSchemaRef,
    partition: Option<(PartitionExpr, ArrowSchemaRef)>,
}

impl<B: IcebergWriterBuilder> RowWriter<B> {
    fn try_new(
        writer: TaskWriter<B>,
        table: &Table,
        row_schema: ArrowSchemaRef,
    ) -> Result<Self> {
        let metadata = table.metadata();
        let spec = metadata.default_partition_spec();
        let partition = if spec.is_unpartitioned() {
            None
        } else {
            let expr =
                PartitionExpr::try_new(spec.clone(), metadata.current_schema().clone())?;
            let field = Arc::new(Field::new(
                PROJECTED_PARTITION_VALUE_COLUMN,
                expr.data_type(&row_schema)?,
                false,
            ));
            let fields = row_schema.fields().iter().cloned().chain([field]);
            let schema = ArrowSchema::new(fields.collect::<Vec<_>>());
            Some((expr, Arc::new(schema)))
        };
        Ok(Self {
            writer,
            row_schema,
            partition,
        })
    }

    async fn write(&mut self, rows: &RecordBatch) -> Result<()> {
        if rows.num_rows() == 0 {
            return Ok(());
        }
        // Fails on a null in a required column.
        let mut rows =
            RecordBatch::try_new(Arc::clone(&self.row_schema), rows.columns().to_vec())?;
        if let Some((expr, schema)) = &self.partition {
            let values = expr.evaluate(&rows)?.into_array(rows.num_rows())?;
            let mut columns = rows.columns().to_vec();
            columns.push(values);
            rows = RecordBatch::try_new(Arc::clone(schema), columns)?;
        }
        self.writer.write(rows).await
    }
}

/// The target file whose rows a task is reading.
struct TargetFile {
    path: String,
    last_pos: Option<i64>,
    changed: bool,
    /// The rows before the first change.
    unwritten: Vec<RecordBatch>,
    /// The changed rows, if the file isn't rewritten.
    deleted: Vec<i64>,
}

struct MergeTask<B: IcebergWriterBuilder> {
    writer: RowWriter<B>,
    merge_on_read: bool,
    buffer_memory: MemoryReservation,
    /// For the positions of deleted rows, which are kept until the end.
    positions_memory: MemoryReservation,
    file: Option<TargetFile>,
    /// Each file with changed rows and, unless it was rewritten, their positions.
    changed: Vec<(String, Option<Vec<i64>>)>,
    affected_rows: u64,
}

impl<B: IcebergWriterBuilder> MergeTask<B> {
    fn new(
        writer: RowWriter<B>,
        merge_on_read: bool,
        buffer_memory: MemoryReservation,
    ) -> Self {
        Self {
            writer,
            merge_on_read,
            positions_memory: buffer_memory.new_empty(),
            buffer_memory,
            file: None,
            changed: vec![],
            affected_rows: 0,
        }
    }

    async fn process(&mut self, batch: &RecordBatch) -> Result<()> {
        let columns = self.writer.row_schema.fields().len();
        let rows = batch.project(&(0..columns).collect::<Vec<_>>())?;
        let files = batch.column(columns).as_string_view();
        let positions = batch.column(columns + 1).as_primitive::<Int64Type>();
        let ops = batch.column(columns + 2).as_primitive::<Int8Type>();

        for range in partition(&[Arc::clone(batch.column(columns))])?.ranges() {
            let rows = rows.slice(range.start, range.len());
            if files.is_null(range.start) {
                self.affected_rows += rows.num_rows() as u64;
                self.writer.write(&rows).await?;
                continue;
            }

            let path = files.value(range.start);
            let mut file = match self.file.take() {
                Some(file) if file.path == path => file,
                previous => {
                    self.finish_file(previous);
                    TargetFile {
                        path: path.to_string(),
                        last_pos: None,
                        changed: false,
                        unwritten: vec![],
                        deleted: vec![],
                    }
                }
            };
            let mut keep = Vec::with_capacity(range.len());
            if self.merge_on_read {
                self.positions_memory
                    .try_grow(range.len() * size_of::<i64>())?;
            }
            for row in range {
                let op = RowOp::try_from_i8(ops.value(row))?;
                let changes = matches!(op, RowOp::Update | RowOp::Delete);
                let pos = positions.value(row);
                if file.last_pos.replace(pos) == Some(pos) {
                    if changes {
                        return exec_err!(
                            "The statement would update or delete the same target row more \
                             than once, because several source rows match it. Row {pos} \
                             of {path}"
                        );
                    }
                    keep.push(false);
                    continue;
                }
                file.changed |= changes;
                self.affected_rows += u64::from(changes);
                if self.merge_on_read {
                    if changes {
                        file.deleted.push(pos);
                    }
                    keep.push(op == RowOp::Update);
                } else {
                    keep.push(op != RowOp::Delete);
                }
            }
            let rows = filter_record_batch(&rows, &BooleanArray::from(keep))?;
            if file.changed {
                for rows in file.unwritten.drain(..) {
                    self.writer.write(&rows).await?;
                }
                self.buffer_memory.free();
                self.writer.write(&rows).await?;
            } else {
                self.buffer_memory.try_grow(rows.get_array_memory_size())?;
                file.unwritten.push(rows);
            }
            self.file = Some(file);
        }
        Ok(())
    }

    fn finish_file(&mut self, file: Option<TargetFile>) {
        self.buffer_memory.free();
        if let Some(file) = file
            && file.changed
        {
            let deleted = self.merge_on_read.then_some(file.deleted);
            self.changed.push((file.path, deleted));
        }
    }

    async fn finish(mut self, table: &Table) -> Result<RecordBatch> {
        let last = self.file.take();
        self.finish_file(last);
        let data_files = self.writer.writer.close().await?;
        let payload = if data_files.is_empty() {
            None
        } else {
            let metadata = table.metadata();
            Some(encode_data_files(
                data_files,
                metadata.default_partition_type(),
                metadata.format_version(),
            )?)
        };

        let rows = 1 + self.changed.len();
        let mut payloads = vec![None; rows];
        payloads[0] = payload.as_deref();
        let mut affected = vec![0; rows];
        affected[0] = self.affected_rows;
        let mut files = StringBuilder::new();
        files.append_null();
        let mut positions = LargeListBuilder::new(Int64Builder::new());
        positions.append_null();
        for (path, deleted) in self.changed {
            files.append_value(path);
            positions.append_option(deleted.map(|rows| rows.into_iter().map(Some)));
        }
        Ok(RecordBatch::try_new(
            IcebergMergeWriteExec::make_result_schema(),
            vec![
                Arc::new(LargeBinaryArray::from(payloads)) as ArrayRef,
                Arc::new(files.finish()),
                Arc::new(positions.finish()),
                Arc::new(UInt64Array::from(affected)),
            ],
        )?)
    }
}
