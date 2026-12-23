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

use datafusion::error::Result;
use datafusion::logical_expr::AggregateUDF;
use datafusion::sql::sqlparser::ast::{
    AccessExpr, Array, ArrayElemTypeDef, CaseWhen, DataType, DictionaryField,
    DuplicateTreatment, ExactNumberInfo, Expr, Function, FunctionArg, FunctionArgExpr,
    FunctionArgumentClause, FunctionArgumentList, FunctionArguments, Ident, Interval,
    JsonPath, JsonPathElem, LambdaFunction, LambdaFunctionParameter, Map, MapEntry,
    NullTreatment, ObjectName, StructField, Subscript, TimezoneInfo, TypedString,
    UnaryOperator, Value, WindowFrame, WindowFrameBound, WindowSpec, WindowType,
};

use super::{Checker, Names, Scope, refuse};

impl Checker<'_> {
    pub(super) fn exprs<'e>(
        &self,
        exprs: impl IntoIterator<Item = &'e Expr>,
        scope: Scope,
    ) -> Result<()> {
        exprs
            .into_iter()
            .try_for_each(|expr| self.expr(expr, scope))
    }

    pub(super) fn expr(&self, mut expr: &Expr, scope: Scope) -> Result<()> {
        // Recursing into a long chain of operators would overflow the stack.
        while let Expr::BinaryOp { left, op: _, right } = expr {
            self.expr(right, scope)?;
            expr = left;
        }
        match expr {
            Expr::Identifier(ident) => {
                refuse(&[(
                    "DEFAULT as a value; quote it if it is a column",
                    scope.is_new_value
                        && ident.quote_style.is_none()
                        && ident.value.eq_ignore_ascii_case("default"),
                )])?;
                self.column(ident, scope)
            }
            Expr::CompoundIdentifier(idents) => idents
                .first()
                .map_or(Ok(()), |ident| self.column(ident, scope)),
            Expr::Value(_) | Expr::Wildcard(_) | Expr::QualifiedWildcard(_, _) => Ok(()),
            Expr::CompoundFieldAccess { root, access_chain } => {
                let is_index = matches!(
                    access_chain.first(),
                    Some(AccessExpr::Subscript(Subscript::Index { .. }))
                );
                refuse(&[(
                    "DISTINCT in array_agg(...)[...]; use array_element(array_agg(...), ...)",
                    is_index && self.is_distinct_array_agg(root),
                )])?;
                self.expr(root, scope)?;
                for access in access_chain {
                    match access {
                        AccessExpr::Dot(expr) => self.expr(expr, scope)?,
                        AccessExpr::Subscript(Subscript::Index { index }) => {
                            self.expr(index, scope)?;
                        }
                        AccessExpr::Subscript(Subscript::Slice {
                            lower_bound,
                            upper_bound,
                            stride,
                        }) => {
                            let bounds = [lower_bound, upper_bound, stride];
                            self.exprs(bounds.into_iter().flatten(), scope)?;
                        }
                    }
                }
                Ok(())
            }
            Expr::JsonAccess {
                value,
                path: JsonPath { path },
            } => {
                for element in path {
                    match element {
                        JsonPathElem::Dot { key: _, quoted: _ } => {}
                        JsonPathElem::Bracket { key }
                        | JsonPathElem::ColonBracket { key } => self.expr(key, scope)?,
                    }
                }
                self.expr(value, scope)
            }
            Expr::IsFalse(expr)
            | Expr::IsNotFalse(expr)
            | Expr::IsTrue(expr)
            | Expr::IsNotTrue(expr)
            | Expr::IsNull(expr)
            | Expr::IsNotNull(expr)
            | Expr::IsUnknown(expr)
            | Expr::IsNotUnknown(expr)
            | Expr::Nested(expr)
            | Expr::Extract {
                field: _,
                syntax: _,
                expr,
            }
            | Expr::Ceil { expr, field: _ }
            | Expr::Floor { expr, field: _ }
            | Expr::Named { expr, name: _ } => self.expr(expr, scope),
            Expr::IsDistinctFrom(left, right)
            | Expr::IsNotDistinctFrom(left, right)
            | Expr::AnyOp {
                left,
                compare_op: _,
                right,
                is_some: _,
            }
            | Expr::AllOp {
                left,
                compare_op: _,
                right,
            }
            | Expr::AtTimeZone {
                timestamp: left,
                time_zone: right,
            }
            | Expr::Position {
                expr: left,
                r#in: right,
            } => self.exprs([left.as_ref(), right.as_ref()], scope),
            Expr::InList {
                expr,
                list,
                negated: _,
            } => {
                self.expr(expr, scope)?;
                self.exprs(list, scope)
            }
            Expr::InSubquery {
                expr,
                subquery,
                negated: _,
            } => {
                self.expr(expr, scope)?;
                self.query(subquery, scope.nested())
            }
            Expr::Between {
                expr,
                negated: _,
                low,
                high,
            } => self.exprs([expr, low, high].map(|expr| expr.as_ref()), scope),
            Expr::Like {
                negated: _,
                any: _,
                expr,
                pattern,
                escape_char,
            }
            | Expr::ILike {
                negated: _,
                any: _,
                expr,
                pattern,
                escape_char,
            }
            | Expr::SimilarTo {
                negated: _,
                expr,
                pattern,
                escape_char,
            } => {
                self.exprs([expr.as_ref(), pattern.as_ref()], scope)?;
                self.exprs(escape_char.as_deref(), scope)
            }
            Expr::UnaryOp {
                op: UnaryOperator::Minus,
                expr,
            } if let Expr::Interval(interval) = expr.as_ref() => {
                self.interval(interval, true, scope)
            }
            Expr::UnaryOp { op: _, expr } => self.expr(expr, scope),
            Expr::Cast {
                kind: _,
                expr,
                data_type,
                format: _,
            } => {
                self.data_type(data_type)?;
                self.expr(expr, scope)
            }
            Expr::TypedString(TypedString {
                data_type,
                value: _,
                uses_odbc_syntax: _,
            }) => self.data_type(data_type),
            Expr::Substring {
                expr,
                substring_from,
                substring_for,
                special: _,
                shorthand: _,
            } => {
                self.expr(expr, scope)?;
                self.exprs(substring_from.as_deref(), scope)?;
                self.exprs(substring_for.as_deref(), scope)
            }
            Expr::Trim {
                expr,
                trim_where: _,
                trim_what,
                trim_characters,
            } => {
                let characters = trim_characters.as_deref().unwrap_or_default();
                refuse(&[("TRIM with more than two arguments", characters.len() > 1)])?;
                self.expr(expr, scope)?;
                self.exprs(trim_what.as_deref(), scope)?;
                self.exprs(characters, scope)
            }
            Expr::Overlay {
                expr,
                overlay_what,
                overlay_from,
                overlay_for,
            } => {
                let args = [expr, overlay_what, overlay_from];
                self.exprs(args.map(|expr| expr.as_ref()), scope)?;
                self.exprs(overlay_for.as_deref(), scope)
            }
            Expr::Function(function) => self.function(function, scope),
            Expr::Case {
                case_token: _,
                end_token: _,
                operand,
                conditions,
                else_result,
            } => {
                self.exprs(operand.as_deref(), scope)?;
                for CaseWhen { condition, result } in conditions {
                    self.exprs([condition, result], scope)?;
                }
                self.exprs(else_result.as_deref(), scope)
            }
            Expr::Exists {
                subquery,
                negated: _,
            }
            | Expr::Subquery(subquery) => self.query(subquery, scope.nested()),
            Expr::GroupingSets(sets) | Expr::Cube(sets) | Expr::Rollup(sets) => {
                self.exprs(sets.iter().flatten(), scope)
            }
            Expr::Tuple(exprs) => self.exprs(exprs, scope),
            Expr::Struct { values, fields: _ } => self.exprs(values, scope),
            Expr::Dictionary(fields) => {
                for DictionaryField { key: _, value } in fields {
                    self.expr(value, scope)?;
                }
                Ok(())
            }
            Expr::Map(Map { entries }) => {
                for MapEntry { key, value } in entries {
                    self.exprs([key.as_ref(), value.as_ref()], scope)?;
                }
                Ok(())
            }
            Expr::Array(Array { elem, named: _ }) => self.exprs(
                elem,
                Scope {
                    array_depth: scope.array_depth + 1,
                    ..scope
                },
            ),
            Expr::Interval(interval) => self.interval(interval, false, scope),
            Expr::Lambda(LambdaFunction {
                params,
                body,
                syntax: _,
            }) => {
                let name = |LambdaFunctionParameter { name, data_type: _ }: &_| {
                    self.names.normalize(name.clone())
                };
                let params = Names {
                    names: params.iter().map(name).collect(),
                    array_depth: scope.array_depth,
                    outer: scope.params,
                };
                let scope = Scope {
                    params: Some(&params),
                    ..scope
                };
                self.expr(body, scope)
            }
            Expr::BinaryOp { .. }
            | Expr::IsJson { .. }
            | Expr::IsNormalized { .. }
            | Expr::InUnnest { .. }
            | Expr::RLike { .. }
            | Expr::Convert { .. }
            | Expr::Collate { .. }
            | Expr::Prefixed { .. }
            | Expr::MatchAgainst { .. }
            | Expr::OuterJoin(_)
            | Expr::Prior(_)
            | Expr::MemberOf(_) => Ok(()),
        }
    }

    fn interval(&self, interval: &Interval, negated: bool, scope: Scope) -> Result<()> {
        refuse(&[(
            "a minus before an INTERVAL with several parts, or two minuses; give each part its \
             own sign, as in INTERVAL '-1 month -2 days'",
            negates_one_part(&interval.value, negated),
        )])?;
        self.expr(&interval.value, scope)
    }

    fn is_distinct_array_agg(&self, mut expr: &Expr) -> bool {
        while let Expr::Nested(inner) = expr {
            expr = inner;
        }
        let Expr::Function(function) = expr else {
            return false;
        };
        let is_distinct = matches!(
            &function.args,
            FunctionArguments::List(args)
                if args.duplicate_treatment == Some(DuplicateTreatment::Distinct)
        );
        is_distinct
            && function.over.is_none()
            && matches!(
                self.function_kind(&function.name, false),
                FunctionKind::Aggregate(function) if function.name() == "array_agg"
            )
    }

    fn column(&self, name: &Ident, scope: Scope) -> Result<()> {
        let name = self.names.normalize(name.clone());
        refuse(&[(
            "the parameter of a lambda function in ARRAY[...]; use make_array()",
            scope.forgets(scope.params, &name),
        )])
    }

    fn function(&self, function: &Function, scope: Scope) -> Result<()> {
        let Function {
            name,
            uses_odbc_syntax: _,
            parameters,
            args,
            within_group,
            filter,
            null_treatment,
            over,
        } = function;
        let is_query = matches!(args, FunctionArguments::Subquery(_));
        refuse(&[
            (
                "parameters before the arguments of a function",
                *parameters != FunctionArguments::None,
            ),
            (
                "a query in ARRAY(...); use array_agg(...) in the query",
                is_query && name.to_string().eq_ignore_ascii_case("array"),
            ),
            (
                "a query as the argument of a function; put it in parentheses twice",
                is_query,
            ),
        ])?;
        let no_args = FunctionArgumentList {
            duplicate_treatment: None,
            args: vec![],
            clauses: vec![],
        };
        let FunctionArgumentList {
            duplicate_treatment,
            args,
            clauses,
        } = match args {
            FunctionArguments::List(args) => args,
            FunctionArguments::None | FunctionArguments::Subquery(_) => &no_args,
        };
        let mut null_treatment = *null_treatment;
        let mut is_ordered = false;
        for clause in clauses {
            match clause {
                FunctionArgumentClause::IgnoreOrRespectNulls(treatment) => {
                    null_treatment = Some(*treatment);
                }
                FunctionArgumentClause::OrderBy(exprs) => {
                    is_ordered = true;
                    self.order_by(exprs, scope)?;
                }
                FunctionArgumentClause::Where(_)
                | FunctionArgumentClause::Limit(_)
                | FunctionArgumentClause::OnOverflow(_)
                | FunctionArgumentClause::Having(_)
                | FunctionArgumentClause::Separator(_)
                | FunctionArgumentClause::JsonNullClause(_)
                | FunctionArgumentClause::JsonReturningClause(_) => {}
            }
        }
        let is_distinct = *duplicate_treatment == Some(DuplicateTreatment::Distinct);
        let has_names = args
            .iter()
            .any(|arg| !matches!(arg, FunctionArg::Unnamed(_)));
        let refuse_for = |modifiers: &[(&str, bool)]| match modifiers
            .iter()
            .find(|(_, is_present)| *is_present)
        {
            Some((modifier, _)) => refuse(&[(&format!("{modifier} {name}"), true)]),
            None => Ok(()),
        };
        let kind = self.function_kind(name, over.is_some());
        if matches!(kind, FunctionKind::Scalar { .. }) {
            let part = format!("FILTER on the scalar function {name}; use CASE WHEN");
            refuse(&[(&part, filter.is_some())])?;
        }
        if let FunctionKind::Aggregate(function) = &kind {
            refuse(&[
                (
                    "DISTINCT in nth_value and approx_percentile_cont; aggregate over a \
                     subquery with SELECT DISTINCT",
                    is_distinct
                        && matches!(
                            function.name(),
                            "nth_value" | "approx_percentile_cont"
                        ),
                ),
                (
                    "ORDER BY in any_value; use first_value",
                    is_ordered && function.name() == "any_value",
                ),
            ])?;
        }
        match kind {
            FunctionKind::Scalar { resolves_names } => refuse_for(&[
                ("OVER on the scalar function", over.is_some()),
                (
                    "WITHIN GROUP on the scalar function",
                    !within_group.is_empty(),
                ),
                (
                    "IGNORE NULLS and RESPECT NULLS on the scalar function",
                    null_treatment.is_some(),
                ),
                ("ORDER BY in the scalar function", is_ordered),
                ("DISTINCT in the scalar function", is_distinct),
                (
                    "names of arguments in the function",
                    has_names && !resolves_names,
                ),
            ])?,
            FunctionKind::Window { can_ignore_nulls } => refuse_for(&[
                ("DISTINCT in the window function", is_distinct),
                (
                    "IGNORE NULLS on the window function",
                    null_treatment == Some(NullTreatment::IgnoreNulls)
                        && !can_ignore_nulls,
                ),
            ])?,
            FunctionKind::Aggregate(function) => refuse_for(&[(
                "IGNORE NULLS and RESPECT NULLS on the aggregate function",
                over.is_some()
                    && null_treatment.is_some()
                    && !function.supports_null_handling_clause(),
            )])?,
            FunctionKind::Unknown => {}
        }
        if let Some(over) = over {
            let base = match over {
                WindowType::WindowSpec(window) => {
                    self.window_spec(window, scope)?;
                    window.window_name.as_ref()
                }
                WindowType::NamedWindow(name) => Some(name),
            };
            refuse(&[(
                "the name of a window outside the columns, HAVING, QUALIFY and ORDER BY of \
                 a SELECT",
                base.is_some() && !scope.resolves_windows,
            )])?;
        }
        self.order_by(within_group, scope)?;
        self.exprs(filter.as_deref(), scope)?;
        self.function_args(args, scope)
    }

    /// The planner looks into the session's functions in this order.
    fn function_kind(&self, name: &ObjectName, has_over: bool) -> FunctionKind<'_> {
        let [name] = name.0.as_slice() else {
            return FunctionKind::Unknown;
        };
        let Some(name) = name.as_ident() else {
            return FunctionKind::Unknown;
        };
        let name = match name.quote_style {
            Some(_) => name.value.clone(),
            None => name.value.to_ascii_lowercase(),
        };
        let name = name.as_str();
        if matches!(name, "map" | "make_map" | "unnest" | "unnest_outer") {
            return FunctionKind::Scalar {
                resolves_names: false,
            };
        }
        if self.state.scalar_functions().contains_key(name) {
            return FunctionKind::Scalar {
                resolves_names: true,
            };
        }
        if self.state.higher_order_functions().contains_key(name) {
            return FunctionKind::Scalar {
                resolves_names: false,
            };
        }
        let is_window = |function: &AggregateUDF| {
            has_over
                && matches!(function.name(), "first_value" | "last_value" | "nth_value")
        };
        let aggregate = self.state.aggregate_functions().get(name);
        if let Some(function) = aggregate.filter(|function| !is_window(function)) {
            return FunctionKind::Aggregate(function);
        }
        if !has_over {
            return FunctionKind::Unknown;
        }
        match self.state.window_functions().get(name) {
            Some(function) => FunctionKind::Window {
                can_ignore_nulls: !matches!(
                    function.name(),
                    "row_number"
                        | "rank"
                        | "dense_rank"
                        | "percent_rank"
                        | "cume_dist"
                        | "ntile"
                ),
            },
            None => FunctionKind::Unknown,
        }
    }

    pub(super) fn function_args(&self, args: &[FunctionArg], scope: Scope) -> Result<()> {
        for arg in args {
            let arg = match arg {
                FunctionArg::Named {
                    name: _,
                    arg,
                    operator: _,
                }
                | FunctionArg::ExprNamed {
                    name: _,
                    arg,
                    operator: _,
                }
                | FunctionArg::Unnamed(arg) => arg,
            };
            match arg {
                FunctionArgExpr::Expr(expr) => self.expr(expr, scope)?,
                FunctionArgExpr::QualifiedWildcard(_)
                | FunctionArgExpr::Wildcard
                | FunctionArgExpr::WildcardWithOptions(_) => {}
            }
        }
        Ok(())
    }

    pub(super) fn window_spec(&self, window: &WindowSpec, scope: Scope) -> Result<()> {
        let WindowSpec {
            window_name: _,
            partition_by,
            order_by,
            window_frame,
        } = window;
        self.exprs(partition_by, scope)?;
        self.order_by(order_by, scope)?;
        let Some(WindowFrame {
            units: _,
            start_bound,
            end_bound,
        }) = window_frame
        else {
            return Ok(());
        };
        for bound in std::iter::once(start_bound).chain(end_bound) {
            let (WindowFrameBound::Preceding(Some(offset))
            | WindowFrameBound::Following(Some(offset))) = bound
            else {
                continue;
            };
            if let Expr::Interval(Interval {
                value: _,
                leading_field: _,
                leading_precision,
                last_field,
                fractional_seconds_precision,
            }) = offset.as_ref()
            {
                refuse(&[(
                    "a precision or a second unit in the INTERVAL of a window's frame",
                    leading_precision.is_some()
                        || last_field.is_some()
                        || fractional_seconds_precision.is_some(),
                )])?;
            }
        }
        Ok(())
    }

    pub(super) fn data_type(&self, data_type: &DataType) -> Result<()> {
        match data_type {
            DataType::Char(length)
            | DataType::Varchar(length)
            | DataType::Nvarchar(length)
            | DataType::CharVarying(length)
            | DataType::CharacterVarying(length) => refuse(&[(
                "the length of a string type; leave it out, or use substr()",
                length.is_some(),
            )]),
            DataType::String(length) => refuse(&[(
                "the length of a string type; leave it out, or use substr()",
                length.is_some(),
            )]),
            DataType::Float(precision) => refuse(&[(
                "FLOAT with more than 24 bits or with a scale; use DOUBLE or DECIMAL",
                match precision {
                    ExactNumberInfo::None => false,
                    ExactNumberInfo::Precision(bits) => *bits > 24,
                    ExactNumberInfo::PrecisionAndScale(_, _) => true,
                },
            )]),
            DataType::Timestamp(_, TimezoneInfo::WithTimeZone | TimezoneInfo::Tz) => {
                refuse(&[(
                    "the time zone of a TIMESTAMP WITH TIME ZONE; set \
                 datafusion.execution.time_zone first",
                    self.state.config_options().execution.time_zone.is_none(),
                )])
            }
            DataType::Array(
                ArrayElemTypeDef::AngleBracket(element)
                | ArrayElemTypeDef::SquareBracket(element, _),
            ) => self.data_type(element),
            DataType::Map(key, value, _) => {
                self.data_type(key)?;
                self.data_type(value)
            }
            DataType::Struct(fields, _) => {
                for StructField {
                    field_name: _,
                    field_type,
                    options,
                } in fields
                {
                    refuse(&[("options of a struct's field", options.is_some())])?;
                    self.data_type(field_type)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

enum FunctionKind<'a> {
    Scalar { resolves_names: bool },
    Window { can_ignore_nulls: bool },
    Aggregate(&'a AggregateUDF),
    Unknown,
}

/// Whether the planner puts a minus before `value` that doesn't apply to all of it, or a
/// second one.
fn negates_one_part(value: &Expr, negated: bool) -> bool {
    match value {
        Expr::BinaryOp { left, right, .. } => {
            negated || negates_one_part(left, false) || negates_one_part(right, false)
        }
        Expr::UnaryOp { op, expr } => {
            let is_minus = *op == UnaryOperator::Minus;
            (negated && is_minus) || negates_one_part(expr, negated != is_minus)
        }
        Expr::Value(value) => match &value.value {
            Value::SingleQuotedString(text) | Value::DoubleQuotedString(text) => {
                let unit = text.trim().trim_start_matches(|c: char| {
                    c.is_ascii_digit() || matches!(c, '+' | '-' | '.')
                });
                negated && !unit.trim_start().chars().all(char::is_alphabetic)
            }
            _ => false,
        },
        _ => false,
    }
}
