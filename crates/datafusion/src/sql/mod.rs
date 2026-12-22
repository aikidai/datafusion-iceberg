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

//! Plans SQL so that a statement does all it says, or fails. DataFusion's planner ignores
//! some parts, such as `TABLESAMPLE`.

mod check;

use datafusion::error::Result;
use datafusion::execution::SessionState;
use datafusion::logical_expr::LogicalPlan;
use datafusion::sql::parser::Statement;
use datafusion::sql::planner::IdentNormalizer;
use datafusion::sql::sqlparser::ast::{
    AssignmentTarget, Ident, ObjectName, Statement as SqlStatement,
};

pub use self::check::check_statement;
use crate::table_provider::prepare_row_changes;

/// Plans any statement that passes [`check_statement`], for
/// `SessionContext::execute_logical_plan`.
pub async fn create_logical_plan(state: &SessionState, sql: &str) -> Result<LogicalPlan> {
    let dialect = state.config().options().sql_parser.dialect;
    let statement = state.sql_to_statement(sql, &dialect)?;
    statement_to_plan(state, statement).await
}

/// [`create_logical_plan`] for a parsed statement.
pub async fn statement_to_plan(
    state: &SessionState,
    mut statement: Statement,
) -> Result<LogicalPlan> {
    check_statement(state, &statement)?;
    normalize_assignments(&mut statement, &ident_normalizer(state));
    let plan = state.statement_to_plan(statement).await?;
    prepare_row_changes(state, plan)
}

fn ident_normalizer(state: &SessionState) -> IdentNormalizer {
    let options = &state.config().options().sql_parser;
    IdentNormalizer::new(options.enable_ident_normalization)
}

/// The planner doesn't normalize the columns in `SET`.
fn normalize_assignments(mut statement: &mut Statement, names: &IdentNormalizer) {
    while let Statement::Explain(explain) = statement {
        statement = &mut explain.statement;
    }
    let Statement::Statement(statement) = statement else {
        return;
    };
    let mut statement = statement.as_mut();
    while let SqlStatement::Explain {
        statement: inner, ..
    }
    | SqlStatement::Prepare {
        statement: inner, ..
    } = statement
    {
        statement = inner.as_mut();
    }
    let SqlStatement::Update(update) = statement else {
        return;
    };
    for assignment in &mut update.assignments {
        if let AssignmentTarget::ColumnName(name) = &mut assignment.target
            && let Some(column) = name.0.last().and_then(|part| part.as_ident())
        {
            let column = names.normalize(column.clone());
            *name = ObjectName::from(vec![Ident::with_quote('"', column)]);
        }
    }
}
