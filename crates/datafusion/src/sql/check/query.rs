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

use datafusion::common::not_impl_err;
use datafusion::error::Result;
use datafusion::sql::sqlparser::ast::{
    Cte, Distinct, ExprWithAlias, ExprWithAliasAndOrderBy, FunctionArg, GroupByExpr,
    Join, JoinConstraint, JoinOperator, LimitClause, NamedWindowDefinition,
    NamedWindowExpr, ObjectNamePart, Offset, OrderBy, OrderByExpr, OrderByKind,
    OrderByOptions, PipeOperator, Query, ReplaceSelectElement, ReplaceSelectItem, Select,
    SelectFlavor, SelectInto, SelectItem, SelectItemQualifiedWildcardKind, SetExpr,
    SetOperator, TableAlias, TableAliasColumnDef, TableFactor, TableFunctionArgs,
    TableWithJoins, Values, WildcardAdditionalOptions, With,
};

use super::{Checker, Names, Scope, refuse};

impl Checker<'_> {
    pub(super) fn query(&self, query: &Query, scope: Scope) -> Result<()> {
        let Query {
            with,
            body,
            order_by,
            limit_clause,
            fetch: _,
            locks,
            for_clause,
            settings,
            format_clause,
            pipe_operators,
        } = query;
        refuse(&[
            ("FOR UPDATE and FOR SHARE", !locks.is_empty()),
            ("FOR BROWSE, FOR JSON and FOR XML", for_clause.is_some()),
            ("SETTINGS", settings.is_some()),
            ("FORMAT", format_clause.is_some()),
        ])?;
        let ctes = match with {
            Some(with) => self.with(with, scope.nested())?,
            None => vec![],
        };
        let ctes = Names {
            names: ctes,
            array_depth: scope.array_depth,
            outer: scope.ctes,
        };
        let is_statement = scope.is_statement;
        let scope = Scope {
            ctes: Some(&ctes),
            ..scope.nested()
        };
        self.set_expr(
            body,
            Scope {
                is_statement,
                ..scope
            },
        )?;
        let order_by_scope = Scope {
            resolves_windows: matches!(**body, SetExpr::Select(_)),
            ..scope
        };
        if let Some(OrderBy {
            kind: OrderByKind::Expressions(exprs),
            interpolate: _,
        }) = order_by
        {
            self.order_by(exprs, order_by_scope)?;
        }
        match limit_clause {
            Some(LimitClause::LimitOffset {
                limit,
                offset,
                limit_by: _,
            }) => {
                self.exprs(limit, scope)?;
                if let Some(Offset { value, rows: _ }) = offset {
                    self.expr(value, scope)?;
                }
            }
            Some(LimitClause::OffsetCommaLimit { offset, limit }) => {
                self.exprs([offset, limit], scope)?;
            }
            None => {}
        }
        for operator in pipe_operators {
            self.pipe_operator(operator, scope)?;
        }
        Ok(())
    }

    fn with(&self, with: &With, scope: Scope) -> Result<Vec<String>> {
        let With {
            with_token: _,
            recursive,
            cte_tables,
        } = with;
        let name = |cte: &Cte| self.names.normalize(cte.alias.name.clone());
        for (index, cte) in cte_tables.iter().enumerate() {
            let Cte {
                alias,
                query,
                from,
                // It affects only how often the query runs.
                materialized: _,
                closing_paren_token: _,
            } = cte;
            refuse(&[("FROM after a query in WITH", from.is_some())])?;
            self.table_alias(Some(alias))?;
            if *recursive {
                check_recursive(query)?;
            }
            let visible = &cte_tables[..index + usize::from(*recursive)];
            let ctes = Names {
                names: visible.iter().map(name).collect(),
                array_depth: scope.array_depth,
                outer: scope.ctes,
            };
            let scope = Scope {
                ctes: Some(&ctes),
                ..scope
            };
            self.query(query, scope)?;
        }
        Ok(cte_tables.iter().map(name).collect())
    }

    fn set_expr(&self, mut body: &SetExpr, mut scope: Scope) -> Result<()> {
        // Recursing into a long chain of set operations would overflow the stack.
        while let SetExpr::SetOperation {
            left,
            op: _,
            set_quantifier: _,
            right,
        } = body
        {
            scope = scope.nested();
            self.set_expr(right, scope)?;
            body = left;
        }
        match body {
            SetExpr::Select(select) => self.select(select, scope),
            SetExpr::Query(query) => self.query(query, scope.nested()),
            SetExpr::Values(values) => self.values(values, scope),
            SetExpr::SetOperation { .. }
            | SetExpr::Insert(_)
            | SetExpr::Update(_)
            | SetExpr::Delete(_)
            | SetExpr::Merge(_)
            | SetExpr::Table(_) => Ok(()),
        }
    }

    pub(super) fn values(&self, values: &Values, scope: Scope) -> Result<()> {
        let Values {
            explicit_row: _,
            value_keyword: _,
            rows,
        } = values;
        for row in rows {
            self.exprs(&row.content, scope)?;
        }
        Ok(())
    }

    fn select(&self, select: &Select, scope: Scope) -> Result<()> {
        let Select {
            select_token: _,
            optimizer_hints,
            distinct,
            select_modifiers,
            top: _,
            top_before_distinct: _,
            projection,
            exclude,
            into,
            from,
            lateral_views: _,
            prewhere,
            selection,
            connect_by,
            group_by,
            cluster_by: _,
            distribute_by,
            sort_by: _,
            having,
            named_window,
            qualify,
            window_before_qualify: _,
            value_table_mode,
            flavor,
        } = select;
        refuse(&[
            (
                "FROM without SELECT; add SELECT *",
                *flavor == SelectFlavor::FromFirstNoSelect,
            ),
            ("optimizer hints", !optimizer_hints.is_empty()),
            (
                "modifiers after SELECT, such as STRAIGHT_JOIN",
                select_modifiers.is_some(),
            ),
            (
                "EXCLUDE after the columns; put it after *",
                exclude.is_some(),
            ),
            ("PREWHERE", prewhere.is_some()),
            ("START WITH and CONNECT BY", !connect_by.is_empty()),
            (
                "SELECT AS STRUCT and SELECT AS VALUE",
                value_table_mode.is_some(),
            ),
        ])?;
        if let Some(SelectInto {
            temporary,
            unlogged,
            table: _,
            targets,
        }) = into
        {
            refuse(&[
                ("INTO in a part of a query", !scope.is_statement),
                ("INTO TEMPORARY", *temporary),
                ("INTO UNLOGGED", *unlogged),
                ("INTO with several targets", targets.len() != 1),
            ])?;
        }
        let scope = scope.nested();
        if let Some(Distinct::On(exprs)) = distinct {
            self.exprs(exprs, scope)?;
        }
        self.tables(from, scope)?;
        self.exprs(selection, scope)?;
        self.group_by(group_by, scope)?;
        self.exprs(distribute_by, scope)?;
        for NamedWindowDefinition(_, window) in named_window {
            if let NamedWindowExpr::WindowSpec(window) = window {
                self.window_spec(window, scope)?;
            }
        }
        let scope = Scope {
            resolves_windows: true,
            ..scope
        };
        self.select_items(projection, scope)?;
        self.exprs(having, scope)?;
        self.exprs(qualify, scope)
    }

    fn select_items(&self, items: &[SelectItem], scope: Scope) -> Result<()> {
        for item in items {
            match item {
                SelectItem::UnnamedExpr(expr)
                | SelectItem::ExprWithAlias { expr, alias: _ }
                | SelectItem::ExprWithAliases { expr, aliases: _ } => {
                    self.expr(expr, scope)?;
                }
                SelectItem::QualifiedWildcard(kind, options) => {
                    if let SelectItemQualifiedWildcardKind::Expr(expr) = kind {
                        self.expr(expr, scope)?;
                    }
                    self.wildcard(options, scope)?;
                }
                SelectItem::Wildcard(options) => self.wildcard(options, scope)?,
            }
        }
        Ok(())
    }

    fn wildcard(&self, options: &WildcardAdditionalOptions, scope: Scope) -> Result<()> {
        let WildcardAdditionalOptions {
            wildcard_token: _,
            opt_ilike,
            opt_exclude: _,
            opt_except: _,
            opt_replace,
            opt_rename: _,
            opt_alias: _,
        } = options;
        refuse(&[("ILIKE after *", opt_ilike.is_some())])?;
        if let Some(ReplaceSelectItem { items }) = opt_replace {
            for item in items {
                let ReplaceSelectElement {
                    expr,
                    column_name: _,
                    as_keyword: _,
                } = item.as_ref();
                self.expr(expr, scope)?;
            }
        }
        Ok(())
    }

    fn group_by(&self, group_by: &GroupByExpr, scope: Scope) -> Result<()> {
        let (exprs, modifiers) = match group_by {
            GroupByExpr::All(modifiers) => (&[] as &[_], modifiers),
            GroupByExpr::Expressions(exprs, modifiers) => (exprs.as_slice(), modifiers),
        };
        refuse(&[(
            "WITH ROLLUP, WITH CUBE, WITH TOTALS and GROUPING SETS after the expressions \
             of GROUP BY; use GROUP BY ROLLUP (...), CUBE (...) or GROUPING SETS (...)",
            !modifiers.is_empty(),
        )])?;
        self.exprs(exprs, scope)
    }

    pub(super) fn order_by(&self, exprs: &[OrderByExpr], scope: Scope) -> Result<()> {
        for OrderByExpr {
            expr,
            options: _,
            with_fill: _,
        } in exprs
        {
            self.expr(expr, scope)?;
        }
        Ok(())
    }

    fn pipe_operator(&self, operator: &PipeOperator, scope: Scope) -> Result<()> {
        match operator {
            PipeOperator::Limit { expr, offset } => {
                self.expr(expr, scope)?;
                self.exprs(offset, scope)
            }
            PipeOperator::Where { expr } => self.expr(expr, scope),
            PipeOperator::OrderBy { exprs } => self.order_by(exprs, scope),
            PipeOperator::Select { exprs } | PipeOperator::Extend { exprs } => {
                self.select_items(exprs, scope)
            }
            PipeOperator::Aggregate {
                full_table_exprs,
                group_by_expr,
            } => {
                for expr in full_table_exprs.iter().chain(group_by_expr) {
                    let ExprWithAliasAndOrderBy {
                        expr: ExprWithAlias { expr, alias: _ },
                        order_by: OrderByOptions { sort, nulls_first },
                    } = expr;
                    refuse(&[(
                        "an order in |> AGGREGATE; use |> ORDER BY",
                        sort.is_some() || nulls_first.is_some(),
                    )])?;
                    self.expr(expr, scope)?;
                }
                Ok(())
            }
            PipeOperator::Union {
                set_quantifier: _,
                queries,
            }
            | PipeOperator::Intersect {
                set_quantifier: _,
                queries,
            }
            | PipeOperator::Except {
                set_quantifier: _,
                queries,
            } => {
                for query in queries {
                    self.query(query, scope)?;
                }
                Ok(())
            }
            PipeOperator::Join(join) => self.join(join, scope),
            PipeOperator::As { alias: _ }
            | PipeOperator::Set { .. }
            | PipeOperator::Drop { .. }
            | PipeOperator::TableSample { .. }
            | PipeOperator::Rename { .. }
            | PipeOperator::Call { .. }
            | PipeOperator::Pivot { .. }
            | PipeOperator::Unpivot { .. } => Ok(()),
        }
    }

    pub(super) fn tables(&self, tables: &[TableWithJoins], scope: Scope) -> Result<()> {
        for TableWithJoins { relation, joins } in tables {
            self.table_factor(relation, scope)?;
            for join in joins {
                self.join(join, scope)?;
            }
        }
        Ok(())
    }

    fn join(&self, join: &Join, scope: Scope) -> Result<()> {
        let Join {
            relation,
            global,
            join_operator,
        } = join;
        refuse(&[("GLOBAL JOIN", *global)])?;
        self.table_factor(relation, scope)?;
        let (is_outer, constraint) = match join_operator {
            JoinOperator::Left(constraint)
            | JoinOperator::LeftOuter(constraint)
            | JoinOperator::Right(constraint)
            | JoinOperator::RightOuter(constraint)
            | JoinOperator::FullOuter(constraint) => (true, constraint),
            JoinOperator::Join(constraint)
            | JoinOperator::Inner(constraint)
            | JoinOperator::CrossJoin(constraint)
            | JoinOperator::Semi(constraint)
            | JoinOperator::LeftSemi(constraint)
            | JoinOperator::RightSemi(constraint)
            | JoinOperator::Anti(constraint)
            | JoinOperator::LeftAnti(constraint)
            | JoinOperator::RightAnti(constraint)
            | JoinOperator::StraightJoin(constraint) => (false, constraint),
            JoinOperator::AsOf {
                match_condition,
                constraint,
            } => {
                self.expr(match_condition, scope)?;
                (false, constraint)
            }
            JoinOperator::CrossApply
            | JoinOperator::OuterApply
            | JoinOperator::ArrayJoin
            | JoinOperator::LeftArrayJoin
            | JoinOperator::InnerArrayJoin => return Ok(()),
        };
        match constraint {
            JoinConstraint::On(expr) => self.expr(expr, scope),
            // Without common columns, the planner makes it a cross join.
            JoinConstraint::Natural => {
                refuse(&[("NATURAL in an outer join; use USING", is_outer)])
            }
            JoinConstraint::Using(_) | JoinConstraint::None => Ok(()),
        }
    }

    pub(super) fn table_factor(&self, table: &TableFactor, scope: Scope) -> Result<()> {
        match table {
            TableFactor::Table {
                name,
                alias,
                args,
                with_hints,
                version,
                with_ordinality,
                partitions,
                json_path,
                sample,
                index_hints,
            } => {
                refuse(&[
                    ("table hints in WITH (...)", !with_hints.is_empty()),
                    ("a table version", version.is_some()),
                    ("WITH ORDINALITY", *with_ordinality),
                    ("PARTITION", !partitions.is_empty()),
                    ("a path into a table", json_path.is_some()),
                    ("TABLESAMPLE", sample.is_some()),
                    ("index hints", !index_hints.is_empty()),
                ])?;
                if let [ObjectNamePart::Identifier(name)] = name.0.as_slice() {
                    let name = self.names.normalize(name.clone());
                    refuse(&[(
                        "WITH in a subquery in ARRAY[...]; use make_array()",
                        args.is_none() && scope.forgets(scope.ctes, &name),
                    )])?;
                }
                if let Some(TableFunctionArgs { args, settings }) = args {
                    refuse(&[
                        ("SETTINGS", settings.is_some()),
                        ("a schema before a table function", name.0.len() > 1),
                    ])?;
                    self.function_args(args, scope)?;
                }
                self.table_alias(alias.as_ref())
            }
            TableFactor::Derived {
                lateral: _,
                subquery,
                alias,
                sample,
            } => {
                refuse(&[("TABLESAMPLE", sample.is_some())])?;
                self.query(subquery, scope)?;
                self.table_alias(alias.as_ref())
            }
            TableFactor::Function {
                lateral: _,
                name,
                args,
                with_ordinality,
                alias,
            } => {
                let is_named =
                    |arg: &FunctionArg| !matches!(arg, FunctionArg::Unnamed(_));
                refuse(&[
                    ("WITH ORDINALITY", *with_ordinality),
                    ("a schema before a table function", name.0.len() > 1),
                    (
                        "names of arguments in a LATERAL function",
                        args.iter().any(is_named),
                    ),
                ])?;
                self.function_args(args, scope)?;
                self.table_alias(alias.as_ref())
            }
            TableFactor::UNNEST {
                alias,
                array_exprs,
                with_offset: _,
                with_offset_alias: _,
                with_ordinality: _,
            } => {
                self.exprs(array_exprs, scope)?;
                self.table_alias(alias.as_ref())
            }
            TableFactor::NestedJoin {
                table_with_joins,
                alias,
            } => {
                self.tables(std::slice::from_ref(table_with_joins), scope)?;
                self.table_alias(alias.as_ref())
            }
            TableFactor::TableFunction { .. }
            | TableFactor::JsonTable { .. }
            | TableFactor::OpenJsonTable { .. }
            | TableFactor::Pivot { .. }
            | TableFactor::Unpivot { .. }
            | TableFactor::UnpivotExpr { .. }
            | TableFactor::MatchRecognize { .. }
            | TableFactor::XmlTable { .. }
            | TableFactor::SemanticView { .. } => Ok(()),
        }
    }

    pub(super) fn table_alias(&self, alias: Option<&TableAlias>) -> Result<()> {
        let Some(alias) = alias else {
            return Ok(());
        };
        let TableAlias {
            explicit: _,
            name: _,
            columns,
            at,
        } = alias;
        let has_type = |column: &TableAliasColumnDef| {
            let TableAliasColumnDef { name: _, data_type } = column;
            data_type.is_some()
        };
        refuse(&[
            ("AT after an alias", at.is_some()),
            (
                "types of columns in a table's alias",
                columns.iter().any(has_type),
            ),
        ])
    }
}

/// The planner takes only the two sides from a `UNION` in `WITH RECURSIVE`.
fn check_recursive(query: &Query) -> Result<()> {
    let Query {
        with,
        body,
        // It has no effect, as a query in WITH has no order.
        order_by: _,
        limit_clause,
        fetch,
        locks: _,
        for_clause: _,
        settings: _,
        format_clause: _,
        pipe_operators,
    } = query;
    let is_union = matches!(
        **body,
        SetExpr::SetOperation {
            op: SetOperator::Union,
            ..
        }
    );
    if is_union
        && (with.is_some()
            || limit_clause.is_some()
            || fetch.is_some()
            || !pipe_operators.is_empty())
    {
        return not_impl_err!(
            "WITH, LIMIT, OFFSET, FETCH and |> beside a UNION in WITH RECURSIVE aren't \
             supported: DataFusion would ignore them. Put the UNION in parentheses, or the \
             clause into the query that reads it"
        );
    }
    Ok(())
}
