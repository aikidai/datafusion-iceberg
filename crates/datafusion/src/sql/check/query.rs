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
    Cte, Distinct, Expr, ExprWithAlias, ExprWithAliasAndOrderBy, FunctionArg,
    GroupByExpr, Ident, Join, JoinConstraint, JoinOperator, LimitClause,
    NamedWindowDefinition, NamedWindowExpr, ObjectNamePart, Offset, OrderBy, OrderByExpr,
    OrderByKind, OrderByOptions, PipeOperator, Query, Select, SelectFlavor, SelectInto,
    SelectItem, SelectItemQualifiedWildcardKind, SetExpr, SetOperator, SetQuantifier,
    Spanned, TableAlias, TableAliasColumnDef, TableFactor, TableFunctionArgs,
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
        let is_by_position = |by: &OrderBy| match &by.kind {
            OrderByKind::All(_) => true,
            OrderByKind::Expressions(exprs) => {
                exprs.iter().any(|by| matches!(by.expr, Expr::Value(_)))
            }
        };
        let allows_moved_columns = is_statement
            && pipe_operators.is_empty()
            && !order_by.as_ref().is_some_and(is_by_position);
        let scope = Scope {
            ctes: Some(&ctes),
            ..scope.nested()
        };
        self.set_expr(
            body,
            Scope {
                is_statement,
                allows_moved_columns,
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
            refuse(&[
                ("FROM after a query in WITH", from.is_some()),
                (
                    "the quotes of a name with a dot in WITH",
                    alias.name.value.contains('.'),
                ),
            ])?;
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
            op,
            set_quantifier,
            right,
        } = body
        {
            refuse(&[(
                "ALL after INTERSECT or EXCEPT; leave it out, and number equal rows with \
                 row_number() to keep duplicates",
                *op != SetOperator::Union && is_all(*set_quantifier),
            )])?;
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
            optimizer_hints: _,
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
        let has_star = |item: &SelectItem| matches!(item, SelectItem::Wildcard(_));
        let has_star = projection.iter().any(has_star);
        let groups_by_position = matches!(
            group_by,
            GroupByExpr::Expressions(exprs, _)
                if exprs.iter().any(|expr| matches!(expr, Expr::Value(_)))
        );
        let allows_moved_columns =
            scope.allows_moved_columns && into.is_none() && !groups_by_position;
        let key = merged_key(from);
        refuse(&[
            (
                "the key in * over a LEFT JOIN with USING; use ON, and coalesce(a.id, b.id) \
                 for the key, or name the columns",
                has_star && key == MergedKey::Lost,
            ),
            (
                "the order of the columns in * over a join with USING or NATURAL; use ON, \
                 and coalesce(a.id, b.id) for the key, or name the columns",
                has_star && key == MergedKey::Moved && !allows_moved_columns,
            ),
        ])?;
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
                SelectItem::ExprWithAlias { expr, alias } => {
                    refuse_split_number(expr, alias)?;
                    self.expr(expr, scope)?;
                }
                SelectItem::UnnamedExpr(expr)
                | SelectItem::ExprWithAliases { expr, aliases: _ } => {
                    self.expr(expr, scope)?;
                }
                SelectItem::QualifiedWildcard(kind, options) => {
                    if let SelectItemQualifiedWildcardKind::Expr(expr) = kind {
                        self.expr(expr, scope)?;
                    }
                    wildcard(options)?;
                }
                SelectItem::Wildcard(options) => wildcard(options)?,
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
                        expr: ExprWithAlias { expr, alias },
                        order_by: OrderByOptions { sort, nulls_first },
                    } = expr;
                    refuse(&[(
                        "an order in |> AGGREGATE; use |> ORDER BY",
                        sort.is_some() || nulls_first.is_some(),
                    )])?;
                    if let Some(alias) = alias {
                        refuse_split_number(expr, alias)?;
                    }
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
            PipeOperator::Join(join) => {
                refuse(&[(
                    "USING and NATURAL in |> JOIN; use ON, and coalesce(a.id, b.id) for the \
                     key",
                    join_key(&join.join_operator) != MergedKey::None,
                )])?;
                self.join(join, scope)
            }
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
        let (is_inner, takes_left_key, constraint) = match join_operator {
            JoinOperator::Right(constraint)
            | JoinOperator::RightOuter(constraint)
            | JoinOperator::FullOuter(constraint) => (false, true, constraint),
            JoinOperator::Join(constraint)
            | JoinOperator::Inner(constraint)
            | JoinOperator::CrossJoin(constraint)
            | JoinOperator::StraightJoin(constraint) => (true, false, constraint),
            JoinOperator::Left(constraint)
            | JoinOperator::LeftOuter(constraint)
            | JoinOperator::Semi(constraint)
            | JoinOperator::LeftSemi(constraint)
            | JoinOperator::RightSemi(constraint)
            | JoinOperator::Anti(constraint)
            | JoinOperator::LeftAnti(constraint)
            | JoinOperator::RightAnti(constraint) => (false, false, constraint),
            JoinOperator::AsOf {
                match_condition,
                constraint,
            } => {
                self.expr(match_condition, scope)?;
                (false, false, constraint)
            }
            JoinOperator::CrossApply
            | JoinOperator::OuterApply
            | JoinOperator::ArrayJoin
            | JoinOperator::LeftArrayJoin
            | JoinOperator::InnerArrayJoin => return Ok(()),
        };
        let shows_one_table = matches!(
            join_operator,
            JoinOperator::Semi(_)
                | JoinOperator::LeftSemi(_)
                | JoinOperator::RightSemi(_)
                | JoinOperator::Anti(_)
                | JoinOperator::LeftAnti(_)
                | JoinOperator::RightAnti(_)
        );
        match constraint {
            JoinConstraint::On(expr) => self.expr(expr, scope),
            // Without common columns, the planner makes it a cross join.
            JoinConstraint::Natural => refuse(&[
                ("NATURAL in a semi or anti join; use ON", shows_one_table),
                (
                    "NATURAL in an outer join; use ON, and coalesce(a.id, b.id) for the key",
                    !is_inner,
                ),
            ]),
            JoinConstraint::Using(_) => refuse(&[(
                "USING in a RIGHT or FULL JOIN; use ON, and coalesce(a.id, b.id) for the key",
                takes_left_key,
            )]),
            JoinConstraint::None => Ok(()),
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
                    ("TABLESAMPLE; use LIMIT or WHERE", sample.is_some()),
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
                refuse(&[("TABLESAMPLE; use LIMIT or WHERE", sample.is_some())])?;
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

fn wildcard(options: &WildcardAdditionalOptions) -> Result<()> {
    let WildcardAdditionalOptions {
        wildcard_token: _,
        opt_ilike,
        opt_exclude: _,
        opt_except: _,
        opt_replace,
        opt_rename: _,
        opt_alias: _,
    } = options;
    refuse(&[
        ("ILIKE after *", opt_ilike.is_some()),
        // It does nothing for a name that isn't a column.
        ("REPLACE after *; name the columns", opt_replace.is_some()),
    ])
}

/// The parser takes `1_000` for the number 1 with the alias `_000`.
fn refuse_split_number(expr: &Expr, alias: &Ident) -> Result<()> {
    let is_split = expr.span().end == alias.span.start
        && alias.quote_style.is_none()
        && alias.value.starts_with('_');
    refuse(&[("an underscore in a number", is_split)])
}

fn is_all(quantifier: SetQuantifier) -> bool {
    matches!(quantifier, SetQuantifier::All | SetQuantifier::AllByName)
}

/// What the planner does with the key of a join with `USING` in `*`: it takes it from the
/// table whose name sorts first.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum MergedKey {
    None,
    Moved,
    Lost,
}

fn join_key(operator: &JoinOperator) -> MergedKey {
    let (key, constraint) = match operator {
        JoinOperator::Join(constraint) | JoinOperator::Inner(constraint) => {
            (MergedKey::Moved, constraint)
        }
        JoinOperator::Left(constraint)
        | JoinOperator::LeftOuter(constraint)
        | JoinOperator::AsOf { constraint, .. } => (MergedKey::Lost, constraint),
        _ => return MergedKey::None,
    };
    match constraint {
        JoinConstraint::Using(_) | JoinConstraint::Natural => key,
        JoinConstraint::On(_) | JoinConstraint::None => MergedKey::None,
    }
}

fn merged_key(tables: &[TableWithJoins]) -> MergedKey {
    let nested = |relation: &TableFactor| match relation {
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => merged_key(std::slice::from_ref(table_with_joins)),
        _ => MergedKey::None,
    };
    let keys = tables.iter().flat_map(|table| {
        let joins = table.joins.iter();
        let joins =
            joins.map(|join| join_key(&join.join_operator).max(nested(&join.relation)));
        joins.chain([nested(&table.relation)])
    });
    keys.max().unwrap_or(MergedKey::None)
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
    refuse(&[(
        "BY NAME in WITH RECURSIVE; list the columns of both queries in the same order",
        matches!(
            **body,
            SetExpr::SetOperation {
                set_quantifier: SetQuantifier::ByName
                    | SetQuantifier::AllByName
                    | SetQuantifier::DistinctByName,
                ..
            }
        ),
    )])?;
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
