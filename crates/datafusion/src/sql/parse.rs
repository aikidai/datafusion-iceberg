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

//! Parses `INSERT OVERWRITE t PARTITION (a = 1) (b, c) SELECT …`. Only the Hive dialect takes
//! the columns after the clause, as Spark does. The others want them before it.

use datafusion::common::{not_impl_err, plan_datafusion_err};
use datafusion::error::Result;
use datafusion::execution::SessionState;
use datafusion::sql::parser::{DFParserBuilder, Statement};
use datafusion::sql::sqlparser::dialect::{Dialect, dialect_from_str};
use datafusion::sql::sqlparser::keywords::Keyword;
use datafusion::sql::sqlparser::parser::ParserError;
use datafusion::sql::sqlparser::tokenizer::{
    Token, TokenWithSpan, Tokenizer, TokenizerError,
};

/// Parses one statement, like `SessionState::sql_to_statement`.
pub fn parse_statement(state: &SessionState, sql: &str) -> Result<Statement> {
    let options = &state.config().options().sql_parser;
    let dialect = dialect_from_str(options.dialect).ok_or_else(|| {
        plan_datafusion_err!("Unsupported SQL dialect: {}", options.dialect)
    })?;
    let tokens = tokenize(dialect.as_ref(), sql).map_err(ParserError::from)?;
    let mut statements = DFParserBuilder::new(tokens)
        .with_dialect(dialect.as_ref())
        .with_recursion_limit(options.recursion_limit.get())
        .build()?
        .parse_statements()?;
    if statements.len() > 1 {
        return not_impl_err!("Only a single SQL statement is supported");
    }
    statements
        .pop_front()
        .ok_or_else(|| plan_datafusion_err!("The SQL has no statement"))
}

/// The tokens of `sql`, with a column list that follows a `PARTITION` clause moved before it,
/// where every dialect takes it.
pub fn tokenize(
    dialect: &dyn Dialect,
    sql: &str,
) -> Result<Vec<TokenWithSpan>, TokenizerError> {
    let mut tokens = Tokenizer::new(dialect, sql).tokenize_with_location()?;
    let code: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter(|(_, token)| !matches!(token.token, Token::Whitespace(_)))
        .map(|(index, _)| index)
        .collect();
    let moves: Vec<_> = (0..code.len())
        .filter_map(|start| columns_after_partition(&tokens, &code[start..]))
        .collect();
    for Move {
        clause,
        columns,
        end,
    } in moves
    {
        tokens[clause..end].rotate_left(columns - clause);
    }
    Ok(tokens)
}

/// Where a clause starts, and where the column list after it starts and ends.
struct Move {
    clause: usize,
    columns: usize,
    end: usize,
}

/// `code` has the places of `tokens` without the whitespace, from the start of a statement.
fn columns_after_partition(tokens: &[TokenWithSpan], code: &[usize]) -> Option<Move> {
    let token = |at: usize| code.get(at).map(|index| &tokens[*index].token);
    let is_word = |at: usize| matches!(token(at), Some(Token::Word(_)));
    let is_keyword = |at: usize, keyword: Keyword| matches!(token(at), Some(Token::Word(word)) if word.keyword == keyword);
    if !is_keyword(0, Keyword::INSERT) {
        return None;
    }
    let mut at = 1;
    while [Keyword::OVERWRITE, Keyword::INTO, Keyword::TABLE]
        .iter()
        .any(|keyword| is_keyword(at, *keyword))
    {
        at += 1;
    }
    while is_word(at) && token(at + 1) == Some(&Token::Period) {
        at += 2;
    }
    let clause = at + 1;
    if !is_word(at)
        || !is_keyword(clause, Keyword::PARTITION)
        || token(clause + 1) != Some(&Token::LParen)
    {
        return None;
    }
    let mut depth = 0;
    let mut columns = clause + 1;
    loop {
        match token(columns)? {
            Token::LParen => depth += 1,
            Token::RParen => depth -= 1,
            _ => {}
        }
        columns += 1;
        if depth == 0 {
            break;
        }
    }
    if token(columns) != Some(&Token::LParen) {
        return None;
    }
    let mut end = columns + 1;
    loop {
        if !is_word(end) {
            return None;
        }
        end += 2;
        match token(end - 1)? {
            Token::Comma => {}
            Token::RParen => break,
            _ => return None,
        }
    }
    Some(Move {
        clause: code[clause],
        columns: code[columns],
        end: code[end - 1] + 1,
    })
}

#[cfg(test)]
mod tests {
    use datafusion::sql::sqlparser::dialect::GenericDialect;

    use super::*;

    fn moved(sql: &str) -> String {
        let tokens = tokenize(&GenericDialect {}, sql).unwrap();
        tokens.iter().map(|token| token.token.to_string()).collect()
    }

    #[test]
    fn moves_only_a_column_list_after_the_clause() {
        for (sql, expected) in [
            (
                "EXPLAIN INSERT OVERWRITE a.t PARTITION (x = f(1), y) (b, \"C\") SELECT 1",
                "EXPLAIN INSERT OVERWRITE a.t (b, \"C\")PARTITION (x = f(1), y)  SELECT 1",
            ),
            (
                "INSERT INTO TABLE t PARTITION(x)(b)SELECT 1;INSERT INTO t PARTITION(y)(c)",
                "INSERT INTO TABLE t (b)PARTITION(x)SELECT 1;INSERT INTO t (c)PARTITION(y)",
            ),
        ] {
            assert_eq!(moved(sql), expected);
        }
        for sql in [
            "INSERT OVERWRITE t PARTITION (x = 1) (SELECT b)",
            "INSERT OVERWRITE t PARTITION (x = 1) (VALUES (1))",
            "INSERT OVERWRITE t PARTITION (x = 1) (b, 1)",
            "INSERT OVERWRITE t PARTITION (x = 1) (b,",
            "INSERT OVERWRITE t PARTITION (x = 1",
            "INSERT OVERWRITE t PARTITION (x = 1) SELECT f(b)",
            "INSERT OVERWRITE t (b) SELECT 1",
            "SELECT t PARTITION (x) (b)",
            "INSERT",
        ] {
            assert_eq!(moved(sql), sql);
        }
    }
}
