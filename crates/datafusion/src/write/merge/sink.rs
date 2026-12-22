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

use std::collections::{HashMap, HashSet};
use std::fmt::Formatter;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::array::AsArray;
use datafusion::arrow::datatypes::{Int64Type, SchemaRef as ArrowSchemaRef, UInt64Type};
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
use iceberg::writer::base_writer::deletion_vector_writer::DeletionVectorWriter;

use super::exec::{
    AFFECTED_ROWS_COL_NAME, CHANGED_FILE_COL_NAME, DELETED_POSITIONS_COL_NAME,
    IcebergMergeWriteExec,
};
use crate::to_datafusion_error;
use crate::write::commit::{
    decode_data_files, live_data_files, live_deletion_vector_sizes,
};
use crate::write::exec::DATA_FILES_COL_NAME;

/// Commits what an [`IcebergMergeWriteExec`] wrote, in one snapshot.
///
/// A [`Transaction::overwrite`] adds the new data files and removes the rewritten ones. In
/// merge-on-read mode, a [`Transaction::row_delta`] adds the new data files and the
/// deletion vectors for the changed rows instead, unless every file with changed rows has
/// no others left. Those are removed too.
///
/// The commit fails with [`CommitErrorKind::StaleSnapshot`] if the table's current snapshot
/// is no longer the one the statement was planned on. A row that another writer added since
/// then could match too, so the statement must run again. A statement that changes no rows
/// commits nothing.
///
/// [`CommitErrorKind::StaleSnapshot`]: iceberg::CommitErrorKind::StaleSnapshot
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

impl IcebergMergeSink {
    /// Whether one of `files` keeps rows once those in `deleted` are gone. False if
    /// `deleted` is empty.
    async fn leaves_rows_in_files(
        &self,
        deleted: &HashMap<String, Vec<u64>>,
        files: &[DataFile],
    ) -> Result<bool> {
        if deleted.is_empty() {
            return Ok(false);
        }
        let already_deleted = live_deletion_vector_sizes(&self.table).await?;
        Ok(files.iter().any(|file| {
            let path = file.file_path();
            let now = deleted.get(path).map_or(0, |rows| rows.len() as u64);
            let before = already_deleted.get(path).copied().unwrap_or_default();
            now + before < file.record_count()
        }))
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
        let mut deleted: HashMap<String, Vec<u64>> = HashMap::new();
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
            let paths = column(CHANGED_FILE_COL_NAME)?.as_string::<i32>();
            let positions = column(DELETED_POSITIONS_COL_NAME)?.as_list::<i64>();
            for (path, positions) in paths.iter().zip(positions.iter()) {
                let Some(path) = path else {
                    continue;
                };
                let is_new = match positions {
                    None => rewritten.insert(path.to_string()),
                    Some(rows) => {
                        let rows = rows.as_primitive::<Int64Type>().values();
                        let rows = rows.iter().map(|row| row.cast_unsigned()).collect();
                        deleted.insert(path.to_string(), rows).is_none()
                    }
                };
                if !is_new {
                    return internal_err!("Two merge tasks changed data file {path}");
                }
            }
            affected_rows += column(AFFECTED_ROWS_COL_NAME)?
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .sum::<u64>();
        }
        if !rewritten.is_empty() && !deleted.is_empty() {
            return internal_err!("Merge tasks both rewrote files and marked rows");
        }
        if added.is_empty() && rewritten.is_empty() && deleted.is_empty() {
            return Ok(0);
        }

        let changed: HashSet<&str> = rewritten
            .iter()
            .chain(deleted.keys())
            .map(String::as_str)
            .collect();
        let mut changed_files = vec![];
        if !changed.is_empty() {
            changed_files = live_data_files(&self.table).await?;
            changed_files.retain(|file| changed.contains(file.file_path()));
        }
        let live: HashSet<_> = changed_files.iter().map(DataFile::file_path).collect();
        if live.len() != changed.len() {
            return internal_err!("A changed data file isn't in the planned snapshot");
        }

        let snapshot_id = self.table.metadata().current_snapshot_id();
        let tx = Transaction::new(&self.table).require_default_partition_spec();
        let tx = if self.leaves_rows_in_files(&deleted, &changed_files).await? {
            let mut vectors = DeletionVectorWriter::new(&self.table);
            for (path, rows) in deleted {
                vectors.delete(path, rows);
            }
            let vectors = vectors.close().await.map_err(to_datafusion_error)?;
            tx.row_delta()
                .add_data_files(added)
                .add_deletion_vectors(vectors)
                .require_snapshot(snapshot_id)
                .apply(tx)
        } else {
            tx.overwrite()
                .add_data_files(added)
                .delete_data_files(changed_files)
                .require_snapshot(snapshot_id)
                .apply(tx)
        };
        tx.map_err(to_datafusion_error)?
            .commit(self.catalog.as_ref())
            .await
            .map_err(to_datafusion_error)?;
        Ok(affected_rows)
    }
}
