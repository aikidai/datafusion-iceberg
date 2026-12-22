<!--
  ~ Licensed to the Apache Software Foundation (ASF) under one
  ~ or more contributor license agreements.  See the NOTICE file
  ~ distributed with this work for additional information
  ~ regarding copyright ownership.  The ASF licenses this file
  ~ to you under the Apache License, Version 2.0 (the
  ~ "License"); you may not use this file except in compliance
  ~ with the License.  You may obtain a copy of the License at
  ~
  ~   http://www.apache.org/licenses/LICENSE-2.0
  ~
  ~ Unless required by applicable law or agreed to in writing,
  ~ software distributed under the License is distributed on an
  ~ "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  ~ KIND, either express or implied.  See the License for the
  ~ specific language governing permissions and limitations
  ~ under the License.
-->

# Apache Iceberg Table Provider for Apache DataFusion

This repository connects [Apache Iceberg](https://iceberg.apache.org/) tables to
[Apache DataFusion](https://datafusion.apache.org/). The `iceberg-datafusion`
crate provides table providers for querying Iceberg data and for inserting rows
through an Iceberg catalog.

## Workspace

- [`crates/datafusion`](crates/datafusion): the DataFusion integration library.
- [`crates/sqllogictest`](crates/sqllogictest): SQL logic tests for the integration.
- [`crates/playground`](crates/playground): a command-line SQL playground backed
  by DataFusion and Iceberg catalogs.
- [`crates/test-tools`](crates/test-tools): builders for the Iceberg tables the
  tests read.

## Query an existing table

Register `IcebergTableProviderFactory` in a DataFusion session, then point an
external table at an existing Iceberg metadata file:

```rust
use std::sync::Arc;

use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::prelude::SessionContext;
use iceberg_datafusion::IcebergTableProviderFactory;

async fn query_table() -> datafusion::error::Result<()> {
    let mut state = SessionStateBuilder::new().with_default_features().build();
    state.table_factories_mut().insert(
        "ICEBERG".to_string(),
        Arc::new(IcebergTableProviderFactory::new()),
    );
    let ctx = SessionContext::new_with_state(state);

    ctx.sql(
        "CREATE EXTERNAL TABLE trips STORED AS ICEBERG \
         LOCATION '/absolute/path/to/table/metadata/v1.metadata.json'",
    )
    .await?
    .collect()
    .await?;

    let batches = ctx
        .sql("SELECT * FROM trips LIMIT 10")
        .await?
        .collect()
        .await?;
    println!("{batches:?}");
    Ok(())
}
```

Replace the metadata path with one from an existing table whose data files are
accessible to the process. External-table registration reads an existing table;
it does not create one. For catalog-backed access and inserts, register an
`IcebergCatalogProvider` with a configured Iceberg `Catalog`. See the
[catalog provider](crates/datafusion/tests/catalog_provider.rs) and
[insert](crates/datafusion/tests/insert_into.rs) tests for examples.

## Register an Iceberg catalog

Pass a REST client, an in-memory catalog, or a caching wrapper to
`IcebergCatalogProvider::catalog_builder(client).build().await?`. To expose a fixed
set of writable tables, supply their identifiers before building.

```rust
let reporting = IcebergCatalogProvider::catalog_builder(client)
    .with_fixed_tables([TableIdent::from_strs(["sales", "orders"])?])
    .build().await?;
let archive = IcebergCatalogProvider::static_builder()
    .add_static_table(orders)
    .add_snapshot(shipments, snapshot_id)
    .build()?;
```

The workspace uses a pinned `iceberg-rust` Git revision. Applications that
also depend on Iceberg crates should use the same revision shown in
[`Cargo.toml`](Cargo.toml) so Cargo uses one Iceberg crate source.

## Write distribution

Set the Iceberg table property `write.distribution-mode=hash` to send all rows
for each Iceberg partition to one write task per insert. This can reduce small
files when input tasks share a partition key. A hot key can limit write
parallelism because all its rows go to the same task.

The default, `none`, accepts the input distribution. The writer currently
treats `range` as `hash`. Support for the table's sort order is tracked in
[#162](https://github.com/apache/datafusion-iceberg/issues/162). On unpartitioned
tables, both modes accept the input distribution. Mode names are case-insensitive.
Unknown modes fail during planning.

## Row changes

`MERGE INTO`, `UPDATE` and `DELETE` must be planned with
`iceberg_datafusion::sql::create_logical_plan` (feature `sql`, on by default):

```rust
let plan = create_logical_plan(&ctx.state(), "DELETE FROM sales.orders WHERE id = 7").await?;
let result = ctx.execute_logical_plan(plan).await?.collect().await?;
```

`SessionContext::sql` refuses them, because DataFusion's planner ignores or misreads parts of
some statements, such as `TABLESAMPLE` or `FILTER` on a scalar function, and doesn't tell the
table. `create_logical_plan` plans any statement, but refuses the syntax and the planner bugs
that we have found to give wrong results. There may be others. `check_statement` does only
that check, so use it for queries and inserts you plan yourself. Among others, it refuses:

- lengths of strings (`VARCHAR(10)`), and `DEFAULT` as a new value
- `NATURAL` outer joins, `USING` in `RIGHT` and `FULL` joins, and `*` over a `LEFT JOIN` with
  `USING`; `*` over an inner join with `USING` or `NATURAL` only passes in the outermost
  `SELECT` of a query
- `INTERSECT ALL`, `EXCEPT ALL`, `* REPLACE`, `GROUP BY ... WITH ROLLUP` and `FOR UPDATE`
- `TIMESTAMP WITH TIME ZONE` if `datafusion.execution.time_zone` isn't set

[`tests/sql_check.rs`](crates/datafusion/tests/sql_check.rs) lists everything it refuses.

`UPDATE` and `DELETE` don't support subqueries, parameters, volatile functions in `WHERE`,
fields of a struct in `SET`, `LIMIT`, `RETURNING`, `FROM`, `USING` or joins, nor an alias in
`DELETE`. `EXPLAIN ANALYZE` refuses all three statements, as it would run them. For a plan
that wasn't made from SQL, use `prepare_row_changes`.

These statements rewrite the data files with changed rows. On format version 3 tables, set
`write.merge.mode`, `write.update.mode` or `write.delete.mode` to `merge-on-read` to mark
the old rows as deleted and write only the new ones. Version 2 tables are always
rewritten. A `DELETE` of all rows removes the files without reading them.

Set a memory pool, such as `FairSpillPool`. The changed rows are sorted, and without a pool
that never spills to disk: a merge-on-read `DELETE` of 2 of 4 million rows took 700 MB. With
a pool too small for the statement, it fails and commits nothing. The positions of all rows
marked as deleted stay in memory until the commit, up to 16 bytes for each.

A logical plan changes the table as it is when the plan runs, including rows added since it
was made. Only a physical plan is tied to a snapshot. If the table has a newer one when the
statement commits, or its schema changed since the logical plan was made, the statement
fails, and `from_datafusion_error` returns an error of kind `ErrorKind::Commit`:
`StaleSnapshot`, `Conflict`, `PartitionSpecChanged` or `TableReplaced`. Nothing was
committed, so plan the statement again. After `StateUnknown` or any error of another kind,
look at the table first, because the change may have been committed.

## Run scans in other processes

With the `proto` feature, `iceberg_datafusion::codec::IcebergPhysicalCodec` is a
DataFusion `PhysicalExtensionCodec` for Iceberg scans, for engines that send
plans to other processes or across FFI. It encodes scans planned with
`iceberg.execution.eager_file_planning`; a `FileScanTaskProviderCodec` encodes
scans whose files come from other providers.

## Development

The repository's [`rust-toolchain.toml`](rust-toolchain.toml) selects the Rust
toolchain used by CI. From the repository root, run:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --locked --all-targets -- -D warnings
cargo clippy --workspace --locked --all-targets --all-features -- -D warnings
cargo test --workspace --locked --all-features
```

This project is licensed under the Apache License, Version 2.0. See
[`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
