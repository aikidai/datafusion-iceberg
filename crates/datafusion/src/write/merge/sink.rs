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
//! Commits the result of a `MERGE INTO`.

use std::collections::HashSet;
use std::fmt::Formatter;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::array::AsArray;
use datafusion::arrow::datatypes::{SchemaRef as ArrowSchemaRef, UInt64Type};
use datafusion::common::{internal_datafusion_err, internal_err};
use datafusion::datasource::sink::DataSink;
use datafusion::error::Result;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::{DisplayAs, DisplayFormatType};
use futures::TryStreamExt;
use iceberg::Catalog;
use iceberg::spec::DataFile;
use iceberg::table::Table;
use iceberg::transaction::{ApplyTransactionAction, Transaction};

use super::exec::{
    AFFECTED_ROWS_COL_NAME, IcebergMergeWriteExec, REWRITTEN_FILE_COL_NAME,
};
use crate::to_datafusion_error;
use crate::write::commit::{decode_data_files, live_data_files};
use crate::write::exec::DATA_FILES_COL_NAME;

/// Commits what an [`IcebergMergeWriteExec`] wrote, in one [`Transaction::overwrite`]
/// that adds the new data files and removes the rewritten ones.
///
/// The commit fails if the table's current snapshot is no longer the one the merge was
/// planned on. A row that another writer added since then could match a source row, so
/// the merge must run again. A merge that changes no rows commits nothing.
///
/// Run it in a `DataSinkExec` over the write, coalesced to one partition. The
/// `DataSinkExec` outputs one row with the number of rows inserted, updated and deleted.
#[derive(Debug)]
pub struct IcebergMergeSink {
    table: Table,
    catalog: Arc<dyn Catalog>,
    schema: ArrowSchemaRef,
}

impl IcebergMergeSink {
    /// Commits to `table`, as loaded when the merge was planned, through `catalog`.
    pub fn new(table: Table, catalog: Arc<dyn Catalog>) -> Self {
        Self {
            table,
            catalog,
            schema: IcebergMergeWriteExec::make_result_schema(),
        }
    }

    /// The table this sink commits to, as loaded when the plan was built.
    pub fn table(&self) -> &Table {
        &self.table
    }
}

impl DisplayAs for IcebergMergeSink {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
        write!(f, "IcebergMergeSink(table={})", self.table.identifier())
    }
}

#[async_trait]
impl DataSink for IcebergMergeSink {
    fn schema(&self) -> &ArrowSchemaRef {
        &self.schema
    }

    async fn write_all(
        &self,
        mut data: SendableRecordBatchStream,
        _context: &Arc<TaskContext>,
    ) -> Result<u64> {
        let mut added: Vec<DataFile> = vec![];
        let mut rewritten: HashSet<String> = HashSet::new();
        let mut affected_rows = 0;
        while let Some(batch) = data.try_next().await? {
            let column = |name: &str| {
                batch.column_by_name(name).ok_or_else(|| {
                    internal_datafusion_err!("IcebergMergeSink input lacks {name}")
                })
            };
            let payloads = column(DATA_FILES_COL_NAME)?.as_binary::<i64>();
            for payload in payloads.iter().flatten() {
                added.extend(decode_data_files(&self.table, payload)?);
            }
            let paths = column(REWRITTEN_FILE_COL_NAME)?.as_string::<i32>();
            for path in paths.iter().flatten() {
                if !rewritten.insert(path.to_string()) {
                    return internal_err!("Two merge tasks rewrote data file {path}");
                }
            }
            affected_rows += column(AFFECTED_ROWS_COL_NAME)?
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .sum::<u64>();
        }
        if added.is_empty() && rewritten.is_empty() {
            return Ok(0);
        }

        let removed: Vec<DataFile> = if rewritten.is_empty() {
            vec![]
        } else {
            live_data_files(&self.table)
                .await?
                .into_iter()
                .filter(|file| rewritten.contains(file.file_path()))
                .collect()
        };
        let removed_paths: HashSet<_> = removed.iter().map(DataFile::file_path).collect();
        if removed_paths.len() != rewritten.len() {
            return internal_err!("A rewritten data file isn't in the merged snapshot");
        }

        let tx = Transaction::new(&self.table).require_default_partition_spec();
        tx.overwrite()
            .add_data_files(added)
            .delete_data_files(removed)
            .require_snapshot(self.table.metadata().current_snapshot_id())
            .apply(tx)
            .map_err(to_datafusion_error)?
            .commit(self.catalog.as_ref())
            .await
            .map_err(to_datafusion_error)?;
        Ok(affected_rows)
    }
}
