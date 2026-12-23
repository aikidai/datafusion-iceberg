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

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::Session;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::utils::project_schema;
use datafusion::common::{
    DFSchemaRef, ScalarValue, ToDFSchema, exec_datafusion_err, not_impl_err,
};
use datafusion::datasource::sink::DataSinkExec;
use datafusion::datasource::source::DataSourceExec;
use datafusion::datasource::{TableProvider, TableType};
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::dml::{
    InsertOp, MergeIntoAction, MergeIntoClause, MergeIntoClauseKind,
};
use datafusion::logical_expr::simplify::SimplifyContext;
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown, lit};
use datafusion::optimizer::simplify_expressions::ExprSimplifier;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use iceberg::arrow::schema_to_arrow_schema;
use iceberg::table::Table;
use iceberg::{Catalog, CommitErrorKind, Error, ErrorKind, TableIdent};

use crate::read::{
    EagerFileScanTaskProvider, FileScanTaskProviderBuilder, IcebergDataSource,
    LazyFileScanTaskProvider,
};
use crate::table_provider::column_defaults::column_defaults;
use crate::write::commit::{
    IcebergCommitSink, check_older_files, check_one_partition_spec, has_delete_files,
};
use crate::write::exec::IcebergWriteExec;
use crate::write::merge::delete_all::plan_delete_all;
use crate::write::merge::plan::{Merge, plan_merge};
use crate::write::overwrite::{Overwrite, PartitionValues};
use crate::write::project::project_with_partition;
use crate::{IcebergDataFusionConfig, OverwriteMode, to_datafusion_error};

/// A DataFusion provider for an Iceberg base table. The source determines how
/// to resolve a scan and whether the table can accept an insert.
#[derive(Debug, Clone)]
pub struct IcebergTableProvider {
    source: IcebergTableSource,
    schema: SchemaRef,
    /// By column name. Writes fail if a default can't be represented.
    column_defaults: HashMap<String, Expr>,
}

/// The information needed to reopen a live table or reproduce a detached scan.
#[derive(Debug, Clone)]
pub enum IcebergTableSource {
    /// Each scan or insert loads this identifier through the catalog.
    Catalog {
        catalog: Arc<dyn Catalog>,
        ident: TableIdent,
    },
    /// Each scan or insert uses the supplied metadata, and inserts commit through the
    /// catalog.
    Pinned {
        catalog: Arc<dyn Catalog>,
        table: Table,
    },
    /// Reads the supplied metadata, optionally at a specific snapshot.
    Static {
        table: Table,
        snapshot_id: Option<i64>,
    },
}

impl IcebergTableProvider {
    /// Resolves a live table's schema. Subsequent scans and inserts refresh
    /// through the same Iceberg catalog.
    pub async fn from_catalog(
        catalog: Arc<dyn Catalog>,
        ident: TableIdent,
    ) -> Result<Self> {
        let table = catalog
            .load_table(&ident)
            .await
            .map_err(to_datafusion_error)?;
        Self::from_loaded(catalog, ident, &table)
    }

    pub(crate) fn from_loaded(
        catalog: Arc<dyn Catalog>,
        ident: TableIdent,
        table: &Table,
    ) -> Result<Self> {
        let schema = schema_to_arrow_schema(table.metadata().current_schema())
            .map_err(to_datafusion_error)?;
        Ok(Self {
            source: IcebergTableSource::Catalog { catalog, ident },
            schema: Arc::new(schema),
            column_defaults: column_defaults(table.metadata().current_schema())
                .unwrap_or_default(),
        })
    }

    /// Opens a loaded table for one statement. All its scans, also those of scalar
    /// subqueries, read the current snapshot of `table`, and an overwrite or merge
    /// fails if another commit has replaced it. The provider never refreshes.
    pub fn pinned(catalog: Arc<dyn Catalog>, table: Table) -> Result<Self> {
        let schema = schema_to_arrow_schema(table.metadata().current_schema())
            .map_err(to_datafusion_error)?;
        let column_defaults =
            column_defaults(table.metadata().current_schema()).unwrap_or_default();
        Ok(Self {
            source: IcebergTableSource::Pinned { catalog, table },
            schema: Arc::new(schema),
            column_defaults,
        })
    }

    /// Opens a detached table. A snapshot ID selects both the historical
    /// schema and data. With `None` the supplied metadata determines both.
    pub fn from_table(table: Table, snapshot_id: Option<i64>) -> Result<Self> {
        let metadata = table.metadata();
        let iceberg_schema = match snapshot_id {
            Some(id) => metadata
                .snapshot_by_id(id)
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "snapshot id {id} not found in table {}",
                        table.identifier()
                    )
                })?
                .schema(metadata)
                .map_err(to_datafusion_error)?,
            None => metadata.current_schema().clone(),
        };
        let schema =
            schema_to_arrow_schema(&iceberg_schema).map_err(to_datafusion_error)?;
        Ok(Self {
            source: IcebergTableSource::Static { table, snapshot_id },
            schema: Arc::new(schema),
            column_defaults: HashMap::new(),
        })
    }

    /// Returns the source and snapshot selection for plan inspection and codecs.
    pub fn source(&self) -> &IcebergTableSource {
        &self.source
    }

    pub(crate) async fn resolve(&self) -> Result<(Table, Option<i64>)> {
        match &self.source {
            IcebergTableSource::Catalog { catalog, ident } => {
                let table = catalog
                    .load_table(ident)
                    .await
                    .map_err(to_datafusion_error)?;
                Ok((table, None))
            }
            IcebergTableSource::Pinned { table, .. } => Ok((table.clone(), None)),
            IcebergTableSource::Static { table, snapshot_id } => {
                Ok((table.clone(), *snapshot_id))
            }
        }
    }

    /// Appends the rows of `input`, or replaces rows with them. `values` are those of the
    /// `PARTITION` clause, which `input` already holds.
    pub(crate) async fn insert(
        &self,
        state: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        insert_op: InsertOp,
        values: &[(String, ScalarValue)],
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let is_overwrite = match insert_op {
            InsertOp::Append if values.is_empty() => false,
            InsertOp::Overwrite => true,
            InsertOp::Append | InsertOp::Replace => {
                return not_impl_err!(
                    "IcebergTableProvider supports only append and overwrite \
                     inserts, got {insert_op}"
                );
            }
        };

        let (catalog, table) = self.resolve_for_write().await?;
        let overwrite = if is_overwrite {
            check_reads_current_snapshot(&input, &table)?;
            let config = IcebergDataFusionConfig::from_config_or_default(state.config());
            Some(match config.write.overwrite_mode {
                OverwriteMode::Static => {
                    let values = PartitionValues::try_new(&table, values)?;
                    check_older_files(&table, &values).await?;
                    Overwrite::Static(values)
                }
                OverwriteMode::Dynamic => {
                    check_one_partition_spec(&table).await?;
                    Overwrite::Dynamic
                }
            })
        } else {
            None
        };

        let input = project_with_partition(input, &table)?;
        let write_plan = Arc::new(IcebergWriteExec::try_new(table.clone(), input)?);

        // Merge the outputs of write_plan into one so we can commit all files together
        let coalesce_partitions = Arc::new(CoalescePartitionsExec::new(write_plan));

        Ok(Arc::new(DataSinkExec::new(
            coalesce_partitions,
            Arc::new(IcebergCommitSink::new(table, catalog).with_overwrite(overwrite)),
            None,
        )))
    }

    pub(crate) async fn change_rows(
        &self,
        state: &dyn Session,
        condition: Option<Expr>,
        action: MergeIntoAction,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (catalog, table) = self.resolve_for_write().await?;
        let schema = Arc::new(self.schema.as_ref().clone().to_dfschema()?);
        let condition = condition
            .map(|condition| simplify(state, condition, &schema))
            .transpose()?
            .filter(|condition| *condition != lit(true));
        let deletes = matches!(action, MergeIntoAction::Delete);
        if deletes && condition.is_none() && !has_delete_files(&table).await? {
            return Ok(plan_delete_all(table, catalog));
        }
        let merge = Merge {
            source: None,
            schema,
            clauses: vec![MergeIntoClause {
                kind: MergeIntoClauseKind::Matched,
                predicate: condition,
                action,
            }],
            column_defaults: HashMap::new(),
            mode_property: if deletes {
                "write.delete.mode"
            } else {
                "write.update.mode"
            },
        };
        plan_merge(state, table, catalog, Arc::clone(&self.schema), merge).await
    }

    pub(crate) async fn merge(
        &self,
        state: &dyn Session,
        source: Arc<dyn ExecutionPlan>,
        merge_schema: DFSchemaRef,
        on: Expr,
        clauses: Vec<MergeIntoClause>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (catalog, table) = self.resolve_for_write().await?;
        check_reads_current_snapshot(&source, &table)?;
        let merge = Merge {
            source: Some((source, on)),
            schema: merge_schema,
            clauses,
            column_defaults: self.column_defaults.clone(),
            mode_property: "write.merge.mode",
        };
        plan_merge(state, table, catalog, Arc::clone(&self.schema), merge).await
    }

    /// The catalog to commit to and the table to write, whose schema is this
    /// provider's.
    async fn resolve_for_write(&self) -> Result<(Arc<dyn Catalog>, Table)> {
        let (IcebergTableSource::Catalog { catalog, .. }
        | IcebergTableSource::Pinned { catalog, .. }) = &self.source
        else {
            return not_impl_err!(
                "Write operations are not supported on a detached Iceberg table"
            );
        };
        let (table, _) = self.resolve().await?;
        let current = schema_to_arrow_schema(table.metadata().current_schema())
            .map_err(to_datafusion_error)?;
        if current != *self.schema {
            return Err(changed_while_planning("schema", &table));
        }
        // Defaults aren't part of the Arrow schema.
        let defaults = column_defaults(table.metadata().current_schema())?;
        if defaults != self.column_defaults {
            return Err(changed_while_planning("column defaults", &table));
        }
        Ok((Arc::clone(catalog), table))
    }
}

#[async_trait]
impl TableProvider for IcebergTableProvider {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn get_column_default(&self, column: &str) -> Option<&Expr> {
        self.column_defaults.get(column)
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (table, snapshot_id) = self.resolve().await?;
        scan_table(
            state,
            table,
            snapshot_id,
            &self.schema,
            projection,
            ScanFilters::Rows(filters),
            limit,
        )
        .await
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }

    async fn insert_into(
        &self,
        state: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        insert_op: InsertOp,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.insert(state, input, insert_op, &[]).await
    }

    async fn merge_into(
        &self,
        _state: &dyn Session,
        _source: Arc<dyn ExecutionPlan>,
        _merge_schema: DFSchemaRef,
        _on: Expr,
        _clauses: Vec<MergeIntoClause>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        refuse_unprepared()
    }

    async fn delete_from(
        &self,
        _state: &dyn Session,
        _filters: Vec<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        refuse_unprepared()
    }

    async fn update(
        &self,
        _state: &dyn Session,
        _assignments: Vec<(String, Expr)>,
        _filters: Vec<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        refuse_unprepared()
    }
}

/// DataFusion passes neither all parts of the statement nor a sign that it left some out.
fn refuse_unprepared() -> Result<Arc<dyn ExecutionPlan>> {
    not_impl_err!(
        "MERGE, UPDATE and DELETE on an Iceberg table must be planned with \
         iceberg_datafusion::sql::create_logical_plan"
    )
}

fn changed_while_planning(what: &str, table: &Table) -> DataFusionError {
    to_datafusion_error(Error::new(
        ErrorKind::Commit(CommitErrorKind::StaleSnapshot),
        format!(
            "The {what} of {} changed while the statement was being planned; run it again",
            table.identifier()
        ),
    ))
}

/// Undoes the casts of type coercion among others, as files can't be skipped by those.
fn simplify(state: &dyn Session, condition: Expr, schema: &DFSchemaRef) -> Result<Expr> {
    let context = SimplifyContext::builder()
        .with_config_options(Arc::clone(state.config().options()))
        .with_schema(Arc::clone(schema))
        .with_query_execution_start_time(
            state.execution_props().query_execution_start_time,
        )
        .build();
    ExprSimplifier::new(context).simplify(condition)
}

/// What a scan's filters may leave out. Neither has to leave out everything that doesn't
/// match.
pub(crate) enum ScanFilters<'a> {
    Rows(&'a [Expr]),
    /// Only files that have no matching row.
    Files(&'a [Expr]),
}

/// Scans `table` for the projected columns of `schema`, which may include Iceberg
/// metadata columns.
pub(crate) async fn scan_table(
    state: &dyn Session,
    table: Table,
    snapshot_id: Option<i64>,
    schema: &SchemaRef,
    projection: Option<&[usize]>,
    filters: ScanFilters<'_>,
    limit: Option<usize>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let (filters, whole_files) = match filters {
        ScanFilters::Rows(filters) => (filters, false),
        ScanFilters::Files(filters) => (filters, true),
    };
    let schema = project_schema(schema, projection)?;
    let tasks = FileScanTaskProviderBuilder::new(
        state.task_ctx(),
        table.clone(),
        Arc::clone(&schema),
    )
    .with_snapshot_id(snapshot_id)
    .with_filters(filters)
    .with_whole_files(whole_files)
    .build()
    .await?;
    let source = IcebergDataSource::builder(
        state.config(),
        schema,
        table.file_io().clone(),
        table.reader_builder(),
        tasks,
    )
    .with_fetch(limit)
    .build()?;
    Ok(DataSourceExec::from_data_source(source))
}

/// Checks that `input` reads `table` only in its current snapshot, or in one the
/// query selects itself.
///
/// The files of the current snapshot are replaced, so an older scan would lose the
/// rows committed in between. DataFusion plans uncorrelated scalar subqueries outside
/// `input`, so their scans aren't checked. [`IcebergTableProvider::pinned`] covers them.
fn check_reads_current_snapshot(
    input: &Arc<dyn ExecutionPlan>,
    table: &Table,
) -> Result<()> {
    let metadata = table.metadata();
    input.apply(|node| {
        let scanned = node
            .downcast_ref::<DataSourceExec>()
            .and_then(|exec| exec.data_source().downcast_ref::<IcebergDataSource>())
            .and_then(|source| {
                let provider = source.file_scan_task_provider() as &dyn Any;
                provider
                    .downcast_ref::<LazyFileScanTaskProvider>()
                    .and_then(|lazy| lazy.current_snapshot_of())
                    .or_else(|| {
                        provider
                            .downcast_ref::<EagerFileScanTaskProvider>()
                            .and_then(|eager| eager.current_snapshot_of())
                    })
            });
        if let Some((uuid, snapshot)) = scanned
            && uuid == metadata.uuid()
            && snapshot != metadata.current_snapshot_id()
        {
            return Err(to_datafusion_error(Error::new(
                ErrorKind::Commit(CommitErrorKind::StaleSnapshot),
                format!(
                    "Table {} changed while a statement that reads and writes it was \
                     being planned; run the statement again",
                    table.identifier()
                ),
            )));
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}
