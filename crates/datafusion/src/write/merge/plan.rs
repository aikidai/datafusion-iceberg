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
//! Plans a `MERGE INTO` as a join of the target and the source.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::{
    DataType, Field, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef,
};
use datafusion::catalog::Session;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{
    Column, DFSchema, JoinType, ScalarValue, not_impl_err, plan_err,
};
use datafusion::datasource::sink::DataSinkExec;
use datafusion::datasource::{TableProvider, TableType, provider_as_source};
use datafusion::error::Result;
use datafusion::logical_expr::dml::{
    MergeIntoAction, MergeIntoClause, MergeIntoClauseKind,
};
use datafusion::logical_expr::utils::split_conjunction;
use datafusion::logical_expr::{
    Case, Expr, LogicalPlan, LogicalPlanBuilder, TableProviderFilterPushDown, lit,
};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::{Column as PhysicalColumn, cast};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::projection::ProjectionExec;
use iceberg::Catalog;
use iceberg::metadata_columns::{
    RESERVED_COL_NAME_FILE, RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER,
    RESERVED_COL_NAME_POS, RESERVED_COL_NAME_ROW_ID, is_metadata_column_name,
};
use iceberg::spec::FormatVersion;
use iceberg::table::Table;

use super::exec::{FILE_TYPE, IcebergMergeWriteExec, OP_COLUMN, RowChanges, RowOp};
use super::sink::IcebergMergeSink;
use crate::read::convert_filters_to_predicate;
use crate::table_provider::provider::{ScanFilters, scan_table};

const TARGET: &str = "__merge_target";
const SOURCE: &str = "__merge_source";
const SOURCE_PRESENT: &str = "__present";
const CLAUSE: &str = "__merge_clause";

/// The parts of a `MERGE INTO`, as DataFusion hands them to
/// [`TableProvider::merge_into`], or an `UPDATE` or `DELETE` as a merge without a source.
pub(crate) struct Merge {
    /// The source and the `ON` condition. Without a source, there is one clause, and it
    /// applies to all target rows.
    pub source: Option<(Arc<dyn ExecutionPlan>, Expr)>,
    /// The target's columns followed by the source's.
    pub schema: Arc<DFSchema>,
    pub clauses: Vec<MergeIntoClause>,
    /// Values for the columns an `INSERT` leaves out, by column name.
    pub column_defaults: HashMap<String, Expr>,
    /// The table property that selects how rows are changed.
    pub mode_property: &'static str,
}

impl Merge {
    /// The only clause of an `UPDATE` or `DELETE`.
    fn single_clause(&self) -> Option<&MergeIntoClause> {
        self.clauses.first().filter(|_| self.source.is_none())
    }
}

/// Plans `merge` into the current snapshot of `table`.
///
/// ```text
/// target scan with _file and _pos ─┐
///                                  ├─ join on the ON condition
/// source ──────────────────────────┘
///  → projection                picks each row's clause, then its new values and operation
///  → (optimizer) hash exchange on _file and local sort on _file, _pos, operation
///  → IcebergMergeWriteExec     rewrites the files that contain changed rows, or lists
///                              the changed rows and writes only their new versions
///  → CoalescePartitionsExec
///  → DataSinkExec              with an `IcebergMergeSink`: one transaction
/// ```
///
/// To rewrite files, the join keeps every target row, because the unchanged rows of a
/// rewritten file are written again. In merge-on-read mode it keeps only the rows that a
/// clause can apply to. A merge that only inserts rewrites no files, so it uses an
/// anti join that reads just the target columns in the `ON` condition.
///
/// An `UPDATE` or `DELETE` has no join. Its condition selects the files to read and, in
/// merge-on-read mode, the rows.
pub(crate) async fn plan_merge(
    state: &dyn Session,
    table: Table,
    catalog: Arc<dyn Catalog>,
    target_schema: ArrowSchemaRef,
    merge: Merge,
) -> Result<Arc<dyn ExecutionPlan>> {
    validate(&target_schema, &merge)?;
    let changes = if merge.clauses.iter().any(changes_target) {
        row_changes(&table, merge.mode_property)?
    } else {
        RowChanges::None
    };
    let logical = logical_plan(&table, &target_schema, &merge, changes)?;
    let input = state.create_physical_plan(&logical).await?;
    let input = restore_time_zones(input, &target_schema)?;
    let write = IcebergMergeWriteExec::try_new(table.clone(), input, changes)?;
    Ok(Arc::new(DataSinkExec::new(
        Arc::new(CoalescePartitionsExec::new(Arc::new(write))),
        Arc::new(IcebergMergeSink::new(table, catalog)),
        None,
    )))
}

/// Reads the table property `mode`. Without deletion vectors, tables below format version 3
/// are always changed copy-on-write.
fn row_changes(table: &Table, mode: &str) -> Result<RowChanges> {
    let metadata = table.metadata();
    let value = metadata.properties().get(mode).map(String::as_str);
    match value
        .unwrap_or("copy-on-write")
        .to_ascii_lowercase()
        .as_str()
    {
        "copy-on-write" => Ok(RowChanges::CopyOnWrite),
        "merge-on-read" if metadata.format_version() < FormatVersion::V3 => {
            Ok(RowChanges::CopyOnWrite)
        }
        "merge-on-read" => Ok(RowChanges::MergeOnRead),
        other => plan_err!(
            "Invalid Iceberg {mode} '{other}', expected 'copy-on-write' or 'merge-on-read'"
        ),
    }
}

/// DataFusion compares timestamp literals without their time zone, so it can merge the
/// equal or null values of two columns into one expression with either column's type.
fn restore_time_zones(
    input: Arc<dyn ExecutionPlan>,
    target_schema: &ArrowSchema,
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = input.schema();
    let mut changed = false;
    let exprs = schema.fields().iter().enumerate().map(|(index, field)| {
        let column: Arc<dyn PhysicalExpr> =
            Arc::new(PhysicalColumn::new(field.name(), index));
        let target = target_schema.fields().get(index).map(|f| f.data_type());
        let expr = match (field.data_type(), target) {
            (
                DataType::Timestamp(from, zone),
                Some(target @ DataType::Timestamp(to, want)),
            ) if from == to && zone != want => {
                changed = true;
                cast(column, &schema, target.clone())?
            }
            _ => column,
        };
        Ok((expr, field.name().clone()))
    });
    let exprs = exprs.collect::<Result<Vec<_>>>()?;
    if !changed {
        return Ok(input);
    }
    Ok(Arc::new(ProjectionExec::try_new(exprs, input)?))
}

fn changes_target(clause: &MergeIntoClause) -> bool {
    !matches!(clause.action, MergeIntoAction::Insert { .. })
}

fn validate(target_schema: &ArrowSchema, merge: &Merge) -> Result<()> {
    for field in target_schema.fields() {
        let name = field.name().as_str();
        if is_metadata_column_name(name) || [OP_COLUMN, CLAUSE].contains(&name) {
            return plan_err!("Can't change rows of a table with a column named {name}");
        }
    }
    for clause in &merge.clauses {
        let inserts = matches!(clause.action, MergeIntoAction::Insert { .. });
        if inserts != is_not_matched(clause.kind) {
            return plan_err!("Invalid MERGE clause: {clause}");
        }
    }
    for clause in &merge.clauses {
        let columns: Vec<&String> = match &clause.action {
            MergeIntoAction::Update(assignments) => {
                assignments.iter().map(|(column, _)| column).collect()
            }
            MergeIntoAction::Insert { columns, .. } => columns.iter().collect(),
            MergeIntoAction::Delete => vec![],
        };
        for column in columns {
            target_schema.field_with_name(column)?;
        }
    }
    let mut has_subquery = false;
    let exprs = merge.clauses.iter().flat_map(|clause| {
        let values: Vec<&Expr> = match &clause.action {
            MergeIntoAction::Update(assignments) => {
                assignments.iter().map(|(_, value)| value).collect()
            }
            MergeIntoAction::Insert { values, .. } => values.iter().collect(),
            MergeIntoAction::Delete => vec![],
        };
        clause.predicate.iter().chain(values)
    });
    let on = merge.source.as_ref().map(|(_, on)| on);
    for expr in exprs.chain(on) {
        has_subquery |= expr.exists(|expr| {
            Ok(matches!(
                expr,
                Expr::ScalarSubquery(_)
                    | Expr::InSubquery(_)
                    | Expr::Exists(_)
                    | Expr::SetComparison(_)
            ))
        })?;
    }
    if has_subquery {
        return not_impl_err!(
            "UPDATE and DELETE don't support subqueries, nor do the ON and WHEN clauses \
             of MERGE"
        );
    }
    Ok(())
}

fn is_not_matched(kind: MergeIntoClauseKind) -> bool {
    matches!(
        kind,
        MergeIntoClauseKind::NotMatched | MergeIntoClauseKind::NotMatchedByTarget
    )
}

fn logical_plan(
    table: &Table,
    target_schema: &ArrowSchemaRef,
    merge: &Merge,
    changes: RowChanges,
) -> Result<LogicalPlan> {
    let insert_only = changes == RowChanges::None;
    let resolver = Resolver {
        merge_schema: &merge.schema,
        target_schema,
        column_defaults: &merge.column_defaults,
    };
    let mut target_provider = MergeTarget::new(table.clone(), target_schema);
    let mut row_filter = None;
    if let Some(clause) = merge.single_clause() {
        if changes == RowChanges::MergeOnRead {
            let filter = clause.predicate.as_ref();
            row_filter = filter.map(|f| resolver.resolve(f, false)).transpose()?;
        } else {
            target_provider.file_filter = clause.predicate.clone().into_iter().collect();
        }
    }
    let target = LogicalPlanBuilder::scan(
        TARGET,
        provider_as_source(Arc::new(target_provider)),
        None,
    )?;
    let joined = match &merge.source {
        Some((source, on)) => {
            let on = resolver.resolve(on, false)?;
            join(target, source, on, &merge.clauses, changes)?
        }
        None => match row_filter.clone() {
            Some(filter) => target.filter(filter)?,
            None => target,
        },
    };

    let clause = match merge.single_clause() {
        // Evaluated only once, because a volatile condition may differ the next time.
        Some(_) if row_filter.is_some() => lit(0_i32),
        Some(clause) => resolver.single_clause(clause)?,
        None => resolver.clause(&merge.clauses, insert_only)?,
    };
    let columns: Vec<Expr> = joined
        .schema()
        .columns()
        .into_iter()
        .map(Expr::Column)
        .chain([clause.alias(CLAUSE)])
        .collect();

    let every_row = merge.single_clause().is_some_and(|c| c.predicate.is_none());
    let writes_no_rows = (changes == RowChanges::MergeOnRead || every_row)
        && merge
            .clauses
            .iter()
            .all(|clause| matches!(clause.action, MergeIntoAction::Delete));
    let output = target_schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            let value = if writes_no_rows {
                null(field.data_type())?
            } else {
                resolver.output(&merge.clauses, index, insert_only)?
            };
            Ok(value.alias(field.name()))
        })
        .collect::<Result<Vec<_>>>()?;
    let lineage = if !insert_only && has_row_lineage(table) {
        let updated_at = target_column(RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER);
        let changed = Expr::Column(Column::new_unqualified(CLAUSE)).is_not_null();
        let row_id = if writes_no_rows {
            null(&DataType::Int64)?
        } else {
            target_column(RESERVED_COL_NAME_ROW_ID)
        };
        let updated_at = if writes_no_rows {
            null(&DataType::Int64)?
        } else {
            updated_at
        };
        vec![
            row_id.alias(RESERVED_COL_NAME_ROW_ID),
            case([(changed, null(&DataType::Int64)?)], updated_at)
                .alias(RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER),
        ]
    } else {
        vec![]
    };
    let (file, pos) = if insert_only {
        (null(&FILE_TYPE)?, null(&DataType::Int64)?)
    } else {
        (
            target_column(RESERVED_COL_NAME_FILE),
            target_column(RESERVED_COL_NAME_POS),
        )
    };
    let keep = (changes != RowChanges::MergeOnRead)
        .then(|| (file.clone().is_not_null(), lit(RowOp::Keep as i8)));
    let row_op = case(
        merge
            .clauses
            .iter()
            .enumerate()
            .map(|(index, clause)| {
                let op = match clause.action {
                    MergeIntoAction::Update(_) => RowOp::Update,
                    MergeIntoAction::Insert { .. } => RowOp::Insert,
                    MergeIntoAction::Delete => RowOp::Delete,
                };
                (is_clause(index), lit(op as i8))
            })
            .chain(keep),
        null(&DataType::Int8)?,
    );
    let op_column = Expr::Column(Column::new_unqualified(OP_COLUMN));
    joined
        .project(columns)?
        .project(output.into_iter().chain(lineage).chain([
            file.alias(RESERVED_COL_NAME_FILE),
            pos.alias(RESERVED_COL_NAME_POS),
            row_op.alias(OP_COLUMN),
        ]))?
        .filter(op_column.is_not_null())?
        .build()
}

/// Joins `target` to `source`, keeping the rows that a clause can apply to and those of
/// rewritten files.
fn join(
    target: LogicalPlanBuilder,
    source: &Arc<dyn ExecutionPlan>,
    on: Expr,
    clauses: &[MergeIntoClause],
    changes: RowChanges,
) -> Result<LogicalPlanBuilder> {
    let source_provider = MergeSource::new(Arc::clone(source));
    let source_columns = source_provider.schema();
    let source = LogicalPlanBuilder::scan(
        SOURCE,
        provider_as_source(Arc::new(source_provider)),
        None,
    )?
    .project(
        source_columns
            .fields()
            .iter()
            .map(|field| source_column(field.name()))
            .chain([lit(true).alias_qualified(Some(SOURCE), SOURCE_PRESENT)]),
    )?;
    if changes == RowChanges::None {
        return source.join_on(target.build()?, JoinType::LeftAnti, [on]);
    }
    let has = |applies: fn(MergeIntoClauseKind) -> bool| {
        clauses.iter().any(|clause| applies(clause.kind))
    };
    let all_target_rows = changes == RowChanges::CopyOnWrite
        || has(|kind| kind == MergeIntoClauseKind::NotMatchedBySource);
    let join_type = match (all_target_rows, has(is_not_matched)) {
        (true, true) => JoinType::Full,
        (true, false) => JoinType::Left,
        (false, true) => JoinType::Right,
        (false, false) => JoinType::Inner,
    };
    target.join_on(source.build()?, join_type, [on])
}

/// Whether the rows of `table` have IDs, which must follow a row to another data file.
fn has_row_lineage(table: &Table) -> bool {
    table.metadata().format_version() >= FormatVersion::V3
}

/// Rewrites the statement's expressions for the join's output, and builds the
/// expressions that apply its clauses.
struct Resolver<'a> {
    merge_schema: &'a DFSchema,
    target_schema: &'a ArrowSchema,
    column_defaults: &'a HashMap<String, Expr>,
}

impl Resolver<'_> {
    /// `without_target` replaces the target's columns with nulls, for clauses that
    /// fire on source rows without a target row.
    fn resolve(&self, expr: &Expr, without_target: bool) -> Result<Expr> {
        expr.clone()
            .transform_up(|expr| {
                let Expr::Column(column) = &expr else {
                    return Ok(Transformed::no(expr));
                };
                let index = self.merge_schema.index_of_column(column)?;
                let targets = self.target_schema.fields();
                Ok(Transformed::yes(match targets.get(index) {
                    Some(field) if without_target => null(field.data_type())?,
                    Some(field) => target_column(field.name()),
                    None => source_column(&source_name(index - targets.len())),
                }))
            })
            .map(|transformed| transformed.data)
    }

    /// The index of the first clause of a kind in `applies` whose condition holds, or null.
    fn first_clause(
        &self,
        clauses: &[MergeIntoClause],
        applies: impl Fn(MergeIntoClauseKind) -> bool,
    ) -> Result<Expr> {
        let branches = clauses
            .iter()
            .enumerate()
            .filter(|(_, clause)| applies(clause.kind))
            .map(|(index, clause)| {
                let predicate = match &clause.predicate {
                    Some(predicate) => {
                        self.resolve(predicate, is_not_matched(clause.kind))?
                    }
                    None => lit(true),
                };
                Ok((predicate, lit(index as i32)))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(case(branches, null(&DataType::Int32)?))
    }

    /// Clause 0 if its condition holds, or null. Its parts are nested, those a scan
    /// filters by first, so that they fail only on rows for which a query would.
    fn single_clause(&self, clause: &MergeIntoClause) -> Result<Expr> {
        let mut parts = clause.predicate.as_ref().map_or(vec![], split_conjunction);
        parts.sort_by_key(|part| {
            convert_filters_to_predicate(std::slice::from_ref(part)).is_none()
        });
        parts.into_iter().rev().try_fold(lit(0_i32), |then, part| {
            let part = self.resolve(part, false)?;
            Ok(case([(part, then)], null(&DataType::Int32)?))
        })
    }

    /// The index of the clause that applies to a joined row, or null.
    fn clause(&self, clauses: &[MergeIntoClause], insert_only: bool) -> Result<Expr> {
        let first = |applies: fn(MergeIntoClauseKind) -> bool| {
            self.first_clause(clauses, applies)
        };
        let not_matched = first(is_not_matched)?;
        if insert_only {
            return Ok(not_matched);
        }
        // Nested, so that a clause's condition is evaluated only on its own kind of row.
        Ok(case(
            [
                (target_column(RESERVED_COL_NAME_FILE).is_null(), not_matched),
                (
                    source_column(SOURCE_PRESENT).is_null(),
                    first(|kind| kind == MergeIntoClauseKind::NotMatchedBySource)?,
                ),
            ],
            first(|kind| kind == MergeIntoClauseKind::Matched)?,
        ))
    }

    /// The value of target column `index` after applying the row's clause.
    fn output(
        &self,
        clauses: &[MergeIntoClause],
        index: usize,
        insert_only: bool,
    ) -> Result<Expr> {
        let field = self.target_schema.field(index);
        let mut branches = vec![];
        for (clause_index, clause) in clauses.iter().enumerate() {
            let value = match &clause.action {
                MergeIntoAction::Update(assignments) => assignments
                    .iter()
                    .find(|(column, _)| column == field.name())
                    .map(|(_, value)| self.resolve(value, false))
                    .transpose()?,
                MergeIntoAction::Insert { columns, values } => {
                    let position = if columns.is_empty() {
                        Some(index)
                    } else {
                        columns.iter().position(|column| column == field.name())
                    };
                    let value = position.and_then(|position| values.get(position));
                    Some(match value {
                        Some(value) => self.resolve(value, true)?,
                        None => match self.column_defaults.get(field.name()) {
                            Some(default) => default.clone(),
                            None => null(field.data_type())?,
                        },
                    })
                }
                MergeIntoAction::Delete => None,
            };
            if let Some(value) = value {
                branches.push((is_clause(clause_index), value));
            }
        }
        let unchanged = if insert_only {
            null(field.data_type())?
        } else {
            target_column(field.name())
        };
        Ok(case(branches, unchanged))
    }
}

fn target_column(name: &str) -> Expr {
    Expr::Column(Column::new(Some(TARGET), name))
}

fn source_column(name: &str) -> Expr {
    Expr::Column(Column::new(Some(SOURCE), name))
}

/// Source columns are renamed by position, because their names may repeat.
fn source_name(index: usize) -> String {
    format!("c{index}")
}

fn is_clause(index: usize) -> Expr {
    Expr::Column(Column::new_unqualified(CLAUSE)).eq(lit(index as i32))
}

fn null(data_type: &DataType) -> Result<Expr> {
    Ok(Expr::Literal(ScalarValue::try_new_null(data_type)?, None))
}

fn case(branches: impl IntoIterator<Item = (Expr, Expr)>, otherwise: Expr) -> Expr {
    let branches: Vec<_> = branches
        .into_iter()
        .map(|(when, then)| (Box::new(when), Box::new(then)))
        .collect();
    if branches.is_empty() {
        return otherwise;
    }
    Expr::Case(Case::new(None, branches, Some(Box::new(otherwise))))
}

/// Scans the merged snapshot with the metadata columns that identify a row and, in format
/// version 3, those that must follow it to another data file.
///
/// Iceberg's reader returns some of them run-end encoded. The scan decodes them, so that
/// the rest of the plan handles plain values.
#[derive(Debug)]
struct MergeTarget {
    table: Table,
    schema: ArrowSchemaRef,
    /// Files without a row for which these are all true aren't read.
    file_filter: Vec<Expr>,
}

impl MergeTarget {
    fn new(table: Table, target_schema: &ArrowSchema) -> Self {
        let mut metadata_columns = vec![
            Field::new(RESERVED_COL_NAME_FILE, FILE_TYPE, false),
            Field::new(RESERVED_COL_NAME_POS, DataType::Int64, false),
        ];
        if has_row_lineage(&table) {
            metadata_columns.extend(
                [
                    RESERVED_COL_NAME_ROW_ID,
                    RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER,
                ]
                .map(|name| Field::new(name, DataType::Int64, true)),
            );
        }
        let fields = target_schema.fields().iter().cloned();
        let schema = ArrowSchema::new(
            fields
                .chain(metadata_columns.into_iter().map(Arc::new))
                .collect::<Vec<_>>(),
        );
        Self {
            table,
            schema: Arc::new(schema),
            file_filter: vec![],
        }
    }
}

#[async_trait]
impl TableProvider for MergeTarget {
    fn schema(&self) -> ArrowSchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let fields = self.schema.fields().iter().map(|field| {
            let values = match field.name().as_str() {
                RESERVED_COL_NAME_FILE => DataType::Utf8,
                RESERVED_COL_NAME_LAST_UPDATED_SEQUENCE_NUMBER => DataType::Int64,
                _ => return Arc::clone(field),
            };
            let encoded = DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", values, true)),
            );
            Arc::new(field.as_ref().clone().with_data_type(encoded))
        });
        let scan_schema = Arc::new(ArrowSchema::new(fields.collect::<Vec<_>>()));
        let scan = scan_table(
            state,
            self.table.clone(),
            None,
            &scan_schema,
            projection,
            if self.file_filter.is_empty() {
                ScanFilters::Rows(filters)
            } else {
                ScanFilters::Files(&self.file_filter)
            },
            limit,
        )
        .await?;
        let output = scan.schema();
        if !output.fields().iter().any(|f| is_run_end_encoded(f)) {
            return Ok(scan);
        }
        let exprs = output.fields().iter().enumerate().map(|(index, field)| {
            let column: Arc<dyn PhysicalExpr> =
                Arc::new(PhysicalColumn::new(field.name(), index));
            let expr = if is_run_end_encoded(field) {
                let decoded = self.schema.field_with_name(field.name())?.data_type();
                cast(column, &output, decoded.clone())?
            } else {
                column
            };
            Ok((expr, field.name().clone()))
        });
        Ok(Arc::new(ProjectionExec::try_new(
            exprs.collect::<Result<Vec<_>>>()?,
            scan,
        )?))
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }
}

fn is_run_end_encoded(field: &Field) -> bool {
    matches!(field.data_type(), DataType::RunEndEncoded(..))
}

/// Makes the planned source available to the join's logical plan.
#[derive(Debug)]
struct MergeSource {
    input: Arc<dyn ExecutionPlan>,
    schema: ArrowSchemaRef,
}

impl MergeSource {
    fn new(input: Arc<dyn ExecutionPlan>) -> Self {
        let fields: Vec<_> = input
            .schema()
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| field.as_ref().clone().with_name(source_name(index)))
            .collect();
        Self {
            input,
            schema: Arc::new(ArrowSchema::new(fields)),
        }
    }
}

#[async_trait]
impl TableProvider for MergeSource {
    fn schema(&self) -> ArrowSchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Temporary
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let input_schema = self.input.schema();
        let columns: Vec<usize> = match projection {
            Some(projection) => projection.to_vec(),
            None => (0..input_schema.fields().len()).collect(),
        };
        let exprs = columns.into_iter().map(|index| {
            let column = PhysicalColumn::new(input_schema.field(index).name(), index);
            (
                Arc::new(column) as Arc<dyn PhysicalExpr>,
                source_name(index),
            )
        });
        Ok(Arc::new(ProjectionExec::try_new(
            exprs.collect::<Vec<_>>(),
            Arc::clone(&self.input),
        )?))
    }
}
