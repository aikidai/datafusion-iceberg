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

//! Takes what a statement says from its logical plan before the optimizer rewrites it.

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::Session;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::utils::project_schema;
use datafusion::common::{Column, DFSchemaRef, internal_err, not_impl_err, plan_err};
use datafusion::datasource::{
    DefaultTableSource, TableProvider, TableType, provider_as_source,
};
use datafusion::error::Result;
use datafusion::execution::SessionState;
use datafusion::logical_expr::dml::{MergeIntoAction, MergeIntoClause};
use datafusion::logical_expr::expr::Alias;
use datafusion::logical_expr::utils::conjunction;
use datafusion::logical_expr::{
    DmlStatement, Expr, Filter, LogicalPlan, LogicalPlanBuilder, Projection,
    SubqueryAlias, TableScan, WriteOp,
};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::empty::EmptyExec;

use super::provider::IcebergTableProvider;

/// Makes each `MERGE`, `UPDATE` or `DELETE` on an Iceberg table in `plan` runnable, or
/// fails.
///
/// For SQL, use `sql::create_logical_plan`, as `plan` may lack parts of the statement.
pub fn prepare_row_changes(
    state: &SessionState,
    plan: LogicalPlan,
) -> Result<LogicalPlan> {
    let prepared = plan.transform_down(|plan| {
        if let LogicalPlan::Analyze(analyze) = &plan
            && let LogicalPlan::Dml(dml) = analyze.input.as_ref()
            && changed_table(dml).is_some()
        {
            return not_impl_err!(
                "EXPLAIN ANALYZE runs the statement, so it isn't supported for {}. Use \
                 EXPLAIN",
                dml.op
            );
        }
        let LogicalPlan::Dml(dml) = &plan else {
            return Ok(Transformed::no(plan));
        };
        let Some(table) = changed_table(dml).cloned() else {
            return Ok(Transformed::no(plan));
        };
        let dml = match &dml.op {
            WriteOp::MergeInto(_) => DmlStatement {
                target: provider_as_source(Arc::new(PreparedMerge { table })),
                ..dml.clone()
            },
            _ => prepare_update_or_delete(state, plan, table)?,
        };
        Ok(Transformed::new(
            LogicalPlan::Dml(dml),
            true,
            TreeNodeRecursion::Jump,
        ))
    })?;
    Ok(prepared.data)
}

fn changed_table(dml: &DmlStatement) -> Option<&IcebergTableProvider> {
    if !matches!(
        dml.op,
        WriteOp::Update | WriteOp::Delete | WriteOp::MergeInto(_)
    ) {
        return None;
    }
    let source = dml.target.downcast_ref::<DefaultTableSource>()?;
    source.table_provider.downcast_ref()
}

fn prepare_update_or_delete(
    state: &SessionState,
    plan: LogicalPlan,
    table: IcebergTableProvider,
) -> Result<DmlStatement> {
    let options = state.config_options();
    let analyzed = state
        .analyzer()
        .execute_and_check(plan, options, |_, _| {})?;
    let LogicalPlan::Dml(dml) = analyzed else {
        return internal_err!("The analyzer replaced a statement: {analyzed}");
    };
    let change = RowChange::try_new(table, &dml)?;
    let target = provider_as_source(Arc::new(change));
    let input =
        LogicalPlanBuilder::scan(dml.table_name.clone(), Arc::clone(&target), None)?;
    Ok(DmlStatement::new(
        dml.table_name,
        target,
        dml.op,
        Arc::new(input.build()?),
    ))
}

#[derive(Debug)]
struct PreparedMerge {
    table: IcebergTableProvider,
}

#[async_trait]
impl TableProvider for PreparedMerge {
    fn schema(&self) -> SchemaRef {
        self.table.schema()
    }

    fn table_type(&self) -> TableType {
        self.table.table_type()
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.table.scan(state, projection, filters, limit).await
    }

    async fn merge_into(
        &self,
        state: &dyn Session,
        source: Arc<dyn ExecutionPlan>,
        merge_schema: DFSchemaRef,
        on: Expr,
        clauses: Vec<MergeIntoClause>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.table
            .merge(state, source, merge_schema, on, clauses)
            .await
    }
}

#[derive(Debug)]
struct RowChange {
    table: IcebergTableProvider,
    condition: Option<Expr>,
    action: MergeIntoAction,
}

impl RowChange {
    fn try_new(table: IcebergTableProvider, dml: &DmlStatement) -> Result<Self> {
        let (action, rows) = match dml.op {
            WriteOp::Delete => (MergeIntoAction::Delete, dml.input.as_ref()),
            WriteOp::Update => {
                let LogicalPlan::Projection(projection) = dml.input.as_ref() else {
                    return refuse_node(&dml.input);
                };
                let assignments = assignments(projection, &table.schema())?;
                (
                    MergeIntoAction::Update(assignments),
                    projection.input.as_ref(),
                )
            }
            _ => return internal_err!("Not a row change: {}", dml.op),
        };
        let condition = condition(rows, dml)?;
        if condition.as_ref().is_some_and(Expr::is_volatile) {
            return not_impl_err!(
                "UPDATE and DELETE don't support volatile functions in WHERE, such as \
                 random(). Put the keys of the rows into a table, and use MERGE"
            );
        }
        let values = match &action {
            MergeIntoAction::Update(assignments) => assignments.as_slice(),
            _ => &[],
        };
        for expr in values.iter().map(|(_, value)| value).chain(&condition) {
            if expr.exists(|expr| Ok(matches!(expr, Expr::Placeholder(_))))? {
                return not_impl_err!(
                    "UPDATE and DELETE don't support parameters. Write the values into the \
                     statement, or call LogicalPlan::with_param_values before \
                     prepare_row_changes"
                );
            }
        }
        Ok(Self {
            table,
            condition,
            action,
        })
    }
}

fn assignments(
    projection: &Projection,
    target: &SchemaRef,
) -> Result<Vec<(String, Expr)>> {
    let columns = target.fields().iter().map(|field| field.name());
    let projected = projection.schema.fields().iter().map(|field| field.name());
    if !columns.eq(projected) {
        return plan_err!("An UPDATE must project exactly the columns of its table");
    }
    let mut assignments = vec![];
    for (field, expr) in target.fields().iter().zip(&projection.expr) {
        let value = match expr {
            Expr::Alias(Alias { expr, .. }) => expr.as_ref(),
            expr => expr,
        };
        let is_unchanged =
            matches!(value, Expr::Column(column) if column.name() == field.name());
        if !is_unchanged {
            assignments.push((field.name().clone(), without_qualifiers(value)?));
        }
    }
    Ok(assignments)
}

/// `None` if the statement changes all rows.
fn condition(mut rows: &LogicalPlan, dml: &DmlStatement) -> Result<Option<Expr>> {
    let mut filters = vec![];
    loop {
        rows = match rows {
            LogicalPlan::Filter(Filter {
                predicate, input, ..
            }) => {
                filters.push(without_qualifiers(predicate)?);
                input
            }
            LogicalPlan::SubqueryAlias(SubqueryAlias { input, .. }) => input,
            LogicalPlan::TableScan(TableScan {
                table_name,
                source,
                filters: scan_filters,
                fetch: None,
                skip: None,
                ..
            }) if table_name.resolved_eq(&dml.table_name)
                && source.schema() == dml.target.schema() =>
            {
                for filter in scan_filters {
                    filters.push(without_qualifiers(filter)?);
                }
                break;
            }
            other => return refuse_node(other),
        };
    }
    Ok(conjunction(filters.into_iter().rev()))
}

fn refuse_node<T>(plan: &LogicalPlan) -> Result<T> {
    not_impl_err!(
        "UPDATE and DELETE only support a plan that filters all rows of their table, but \
         found: {}",
        plan.display()
    )
}

fn without_qualifiers(expr: &Expr) -> Result<Expr> {
    let expr = expr.clone().transform_up(|expr| {
        Ok(match expr {
            Expr::Column(column) if column.relation.is_some() => {
                Transformed::yes(Expr::Column(Column::new_unqualified(column.name)))
            }
            expr => Transformed::no(expr),
        })
    })?;
    Ok(expr.data)
}

#[async_trait]
impl TableProvider for RowChange {
    fn schema(&self) -> SchemaRef {
        self.table.schema()
    }

    fn table_type(&self) -> TableType {
        self.table.table_type()
    }

    /// The planner plans the statement's input, but `delete_from` and `update` replace it.
    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = project_schema(&self.schema(), projection)?;
        Ok(Arc::new(EmptyExec::new(schema)))
    }

    async fn delete_from(
        &self,
        state: &dyn Session,
        filters: Vec<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.plan(state, &filters, &[]).await
    }

    async fn update(
        &self,
        state: &dyn Session,
        assignments: Vec<(String, Expr)>,
        filters: Vec<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.plan(state, &filters, &assignments).await
    }
}

impl RowChange {
    async fn plan(
        &self,
        state: &dyn Session,
        filters: &[Expr],
        assignments: &[(String, Expr)],
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !filters.is_empty() || !assignments.is_empty() {
            return plan_err!("An UPDATE or DELETE was changed after it was prepared");
        }
        self.table
            .change_rows(state, self.condition.clone(), self.action.clone())
            .await
    }
}
