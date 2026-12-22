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

//! What writes take from the table's metadata beyond its columns: their defaults, and
//! the partition spec new files are written with.

use std::error::Error;
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int32Array, RecordBatch};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::execution::context::SessionContext;
use datafusion::physical_plan::collect;
use iceberg::spec::{
    ListType, Literal, NestedField, NestedFieldRef, PrimitiveLiteral, PrimitiveType,
    Schema, Transform, Type, UnboundPartitionField, UnboundPartitionSpec,
};
use iceberg::{NamespaceIdent, TableIdent};
use iceberg_datafusion::sql::create_logical_plan;
use iceberg_datafusion::{IcebergCatalogProvider, IcebergTableProvider};
use iceberg_datafusion_test_tools::{FixtureCatalog, FixtureTable};

type TestResult<T = ()> = Result<T, Box<dyn Error + Send + Sync>>;

fn optional(id: i32, name: &str, ty: PrimitiveType) -> NestedField {
    NestedField::optional(id, name, Type::Primitive(ty))
}

async fn create_table(
    fixtures: &FixtureCatalog,
    fields: Vec<NestedField>,
) -> TestResult<FixtureTable> {
    let fields: Vec<NestedFieldRef> = fields.into_iter().map(Into::into).collect();
    let schema = Schema::builder().with_fields(fields).build()?;
    let ident = TableIdent::new(NamespaceIdent::new("ns".to_string()), "t".to_string());
    Ok(fixtures.table(ident, schema).create().await?)
}

/// A session in which `t` is `table`, as a statement of the query engine sees it.
async fn session(table: &FixtureTable) -> TestResult<SessionContext> {
    let ctx = SessionContext::new();
    let loaded = table.catalog().load_table(table.ident()).await?;
    let provider = IcebergTableProvider::pinned(table.catalog(), loaded)?;
    ctx.register_table("t", Arc::new(provider))?;
    Ok(ctx)
}

async fn run(table: &FixtureTable, sql: &str) -> TestResult<String> {
    let ctx = session(table).await?;
    let plan = create_logical_plan(&ctx.state(), sql).await?;
    let batches = ctx.execute_logical_plan(plan).await?.collect().await?;
    Ok(pretty_format_batches(&batches)?.to_string())
}

#[tokio::test]
async fn fills_omitted_columns_with_their_write_default() -> TestResult {
    let int = |v| Literal::Primitive(PrimitiveLiteral::Int(v));
    let long = |v| Literal::Primitive(PrimitiveLiteral::Long(v));
    let bytes = || Literal::Primitive(PrimitiveLiteral::Binary(vec![0xab, 0xcd]));
    let fields = || {
        vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)),
            NestedField::required(2, "n", Type::Primitive(PrimitiveType::Int))
                .with_write_default(int(7)),
            optional(3, "s", PrimitiveType::String)
                .with_write_default(Literal::string("new")),
            optional(4, "d", PrimitiveType::Date).with_write_default(int(20_000)),
            optional(5, "ts", PrimitiveType::Timestamptz)
                .with_write_default(long(1_700_000_000_000_000)),
            optional(
                6,
                "price",
                PrimitiveType::Decimal {
                    precision: 9,
                    scale: 2,
                },
            )
            .with_write_default(Literal::Primitive(PrimitiveLiteral::Int128(1250))),
            optional(7, "b", PrimitiveType::Boolean)
                .with_write_default(Literal::bool(true)),
            optional(8, "u", PrimitiveType::Uuid)
                .with_write_default(Literal::Primitive(PrimitiveLiteral::UInt128(1))),
            optional(9, "none", PrimitiveType::Int),
            optional(10, "l", PrimitiveType::Long).with_write_default(long(1 << 40)),
            optional(11, "f", PrimitiveType::Float)
                .with_write_default(Literal::float(1.5_f32)),
            optional(12, "dbl", PrimitiveType::Double)
                .with_write_default(Literal::double(2.25)),
            optional(13, "t", PrimitiveType::Time)
                .with_write_default(long(3_600_000_000)),
            optional(14, "tsn", PrimitiveType::Timestamp)
                .with_write_default(long(1_700_000_000_000_000)),
            optional(15, "bin", PrimitiveType::Binary).with_write_default(bytes()),
            optional(16, "fix", PrimitiveType::Fixed(2)).with_write_default(bytes()),
        ]
    };
    let merge = |insert: &str| {
        format!(
            "MERGE INTO t USING (VALUES (1)) AS s(id) ON t.id = s.id
             WHEN NOT MATCHED THEN {insert}"
        )
    };
    let query = "SELECT id, n, s, d, ts, price, b, encode(u, 'hex') AS u, none FROM t";
    let more = "SELECT l, f, dbl, t, tsn, encode(bin, 'hex') AS bin,
                       encode(fix, 'hex') AS fix FROM t";
    for write in [
        "INSERT INTO t (id) VALUES (1)".to_string(),
        "INSERT OVERWRITE t (id) VALUES (1)".to_string(),
        merge("INSERT (id) VALUES (s.id)"),
    ] {
        let fixtures = FixtureCatalog::try_new().await?;
        let table = create_table(&fixtures, fields()).await?;
        run(&table, &write).await?;
        let rows = run(&table, query).await?;
        let more = run(&table, more).await?;
        insta::allow_duplicates! {
            insta::assert_snapshot!(rows, @r"
            +----+---+-----+------------+----------------------+-------+------+----------------------------------+------+
            | id | n | s   | d          | ts                   | price | b    | u                                | none |
            +----+---+-----+------------+----------------------+-------+------+----------------------------------+------+
            | 1  | 7 | new | 2024-10-04 | 2023-11-14T22:13:20Z | 12.50 | true | 00000000000000000000000000000001 |      |
            +----+---+-----+------------+----------------------+-------+------+----------------------------------+------+
            ");
            insta::assert_snapshot!(more, @r"
            +---------------+-----+------+----------+---------------------+------+------+
            | l             | f   | dbl  | t        | tsn                 | bin  | fix  |
            +---------------+-----+------+----------+---------------------+------+------+
            | 1099511627776 | 1.5 | 2.25 | 01:00:00 | 2023-11-14T22:13:20 | abcd | abcd |
            +---------------+-----+------+----------+---------------------+------+------+
            ");
        }
    }

    for write in [
        "INSERT INTO t (id, s) VALUES (1, NULL)".to_string(),
        "INSERT OVERWRITE t (id, s) VALUES (1, NULL)".to_string(),
        merge("INSERT (id, s) VALUES (s.id, NULL)"),
    ] {
        let fixtures = FixtureCatalog::try_new().await?;
        let table = create_table(&fixtures, fields()).await?;
        run(&table, &write).await?;
        let rows = run(&table, "SELECT n, s FROM t").await?;
        insta::allow_duplicates! {
            insta::assert_snapshot!(rows, @r"
            +---+---+
            | n | s |
            +---+---+
            | 7 |   |
            +---+---+
            ");
        }
    }
    Ok(())
}

/// The omitted columns' nulls are equal, although their types differ.
#[tokio::test]
async fn merges_nulls_into_timestamps_with_and_without_a_zone() -> TestResult {
    let fixtures = FixtureCatalog::try_new().await?;
    let table = create_table(
        &fixtures,
        vec![
            optional(1, "id", PrimitiveType::Int),
            optional(2, "a", PrimitiveType::Timestamptz),
            optional(3, "b", PrimitiveType::Timestamp),
        ],
    )
    .await?;
    run(&table, "INSERT INTO t VALUES (1, now(), now())").await?;
    run(
        &table,
        "MERGE INTO t USING (VALUES (1), (2)) AS s(id) ON t.id = s.id
         WHEN MATCHED THEN UPDATE SET id = 3
         WHEN NOT MATCHED THEN INSERT (id) VALUES (s.id)",
    )
    .await?;
    assert_eq!(
        run(
            &table,
            "SELECT id, a IS NULL AS a, b IS NULL AS b FROM t ORDER BY id"
        )
        .await?,
        run(
            &table,
            "SELECT * FROM (VALUES (2, true, true), (3, false, false)) AS r(id, a, b)
                     ORDER BY id"
        )
        .await?
    );
    Ok(())
}

#[tokio::test]
async fn applies_defaults_through_a_registered_catalog() -> TestResult {
    let fixtures = FixtureCatalog::try_new().await?;
    let table = create_table(
        &fixtures,
        vec![
            optional(1, "id", PrimitiveType::Int),
            optional(2, "v", PrimitiveType::Int).with_write_default(Literal::int(7)),
        ],
    )
    .await?;
    let ctx = SessionContext::new();
    let catalog = IcebergCatalogProvider::catalog_builder(fixtures.catalog())
        .build()
        .await?;
    ctx.register_catalog("iceberg", Arc::new(catalog));
    for write in [
        "INSERT INTO iceberg.ns.t (id) VALUES (1)",
        "MERGE INTO iceberg.ns.t AS t USING (VALUES (2)) AS s(id) ON t.id = s.id
         WHEN NOT MATCHED THEN INSERT (id) VALUES (s.id)",
    ] {
        let plan = create_logical_plan(&ctx.state(), write).await?;
        ctx.execute_logical_plan(plan).await?.collect().await?;
    }
    assert_eq!(
        run(&table, "SELECT id, v FROM t ORDER BY id").await?,
        run(
            &table,
            "SELECT * FROM (VALUES (1, 7), (2, 7)) AS r(id, v) ORDER BY id"
        )
        .await?
    );
    Ok(())
}

#[tokio::test]
async fn rejects_defaults_too_large_for_their_type() -> TestResult {
    let fixtures = FixtureCatalog::try_new().await?;
    let ty = PrimitiveType::Decimal {
        precision: 9,
        scale: 0,
    };
    let default = Literal::Primitive(PrimitiveLiteral::Int128((1 << 32) + 1));
    let table = create_table(
        &fixtures,
        vec![
            optional(1, "id", PrimitiveType::Int),
            optional(2, "d", ty).with_write_default(default),
        ],
    )
    .await?;
    for write in [
        "INSERT INTO t (id) VALUES (1)",
        "INSERT OVERWRITE t (id) VALUES (1)",
        "MERGE INTO t USING (VALUES (1)) AS s(id) ON t.id = s.id
         WHEN NOT MATCHED THEN INSERT (id) VALUES (s.id)",
    ] {
        let error = run(&table, write).await.unwrap_err();
        assert!(error.to_string().contains("too large"), "{error}");
    }
    run(&table, "SELECT * FROM t").await?;
    Ok(())
}

/// Leaving the column out would store a null instead of its default.
#[tokio::test]
async fn rejects_defaults_of_nested_columns() -> TestResult {
    let fixtures = FixtureCatalog::try_new().await?;
    let list = Type::List(ListType::new(
        NestedField::list_element(3, Type::Primitive(PrimitiveType::Int), false).into(),
    ));
    let table = create_table(
        &fixtures,
        vec![
            optional(1, "id", PrimitiveType::Int),
            NestedField::optional(2, "l", list).with_write_default(Literal::List(vec![])),
        ],
    )
    .await?;
    for write in [
        "INSERT INTO t (id) VALUES (1)",
        "INSERT OVERWRITE t (id) VALUES (1)",
        "MERGE INTO t USING (VALUES (1)) AS s(id) ON t.id = s.id
         WHEN NOT MATCHED THEN INSERT (id) VALUES (s.id)",
    ] {
        let error = run(&table, write).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("nested column l has a write default"),
            "{error}"
        );
    }
    run(&table, "SELECT * FROM t").await?;
    Ok(())
}

/// The planned files belong to the old spec, which may be removed once it isn't the
/// default.
#[tokio::test]
async fn rejects_a_changed_partition_spec() -> TestResult {
    for write in [
        "INSERT INTO t VALUES (2, 2)",
        "INSERT OVERWRITE t VALUES (2, 2)",
        "MERGE INTO t USING (VALUES (1, 2)) AS s(id, v) ON t.id = s.id
         WHEN MATCHED THEN UPDATE SET v = s.v",
    ] {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = create_table(
            &fixtures,
            vec![
                optional(1, "id", PrimitiveType::Int),
                optional(2, "v", PrimitiveType::Int),
            ],
        )
        .await?;
        let one = || Arc::new(Int32Array::from(vec![1])) as ArrayRef;
        let batch = RecordBatch::try_from_iter_with_nullable([
            ("id", one(), true),
            ("v", one(), true),
        ])?;
        table.append().file(batch).commit().await?;
        let ctx = session(&table).await?;
        let plan = create_logical_plan(&ctx.state(), write).await?;
        let planned = ctx.state().create_physical_plan(&plan).await?;

        let spec = UnboundPartitionSpec::builder()
            .add_partition_field(
                UnboundPartitionField::builder()
                    .source_ids(vec![1])
                    .name("id".to_string())
                    .transform(Transform::Identity)
                    .build()?,
            )?
            .build();
        let metadata = table
            .table()
            .metadata()
            .clone()
            .into_builder(None)
            .add_default_partition_spec(spec)?
            .build()?
            .metadata;
        table.commit(metadata).await?;

        let error = collect(planned, ctx.task_ctx()).await.unwrap_err();
        assert!(
            error.to_string().contains("partition spec changed"),
            "{write}: {error}"
        );
        assert_eq!(
            run(&table, "SELECT id, v FROM t").await?,
            run(&table, "SELECT 1 AS id, 1 AS v").await?
        );
    }
    Ok(())
}
