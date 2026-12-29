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

use std::collections::{HashMap, HashSet};

use async_trait::async_trait;
use uuid::Uuid;

use crate::error::{Result, invalid_data};
use crate::spec::{DataContentType, DataFile, Operation, TableMetadataRef};
use crate::table::Table;
use crate::transaction::action::CommitStatus;
use crate::transaction::snapshot::merging::{MergingIntent, MergingSnapshotProducer};
use crate::transaction::{ActionCommit, TransactionAction};

/// Replaces live data files with new files containing the same rows.
///
/// Plan and write the replacements from the transaction's starting snapshot.
/// Commit rejects a changed snapshot, live delete files, missing or ambiguous
/// inputs, live output paths and unequal record counts. It does not read data
/// files: the caller must preserve values and row lineage and use fresh paths.
/// New data files use the starting snapshot's data sequence number and the
/// committing snapshot's file sequence number.
#[derive(Clone)]
pub struct RewriteFilesAction {
    base: TableMetadataRef,
    commit_uuid: Option<Uuid>,
    snapshot_properties: HashMap<String, String>,
    removed: Vec<DataFile>,
    added: Vec<DataFile>,
}

impl RewriteFilesAction {
    pub(crate) fn new(table: &Table) -> Self {
        Self {
            base: table.metadata_ref(),
            commit_uuid: None,
            snapshot_properties: HashMap::new(),
            removed: Vec::new(),
            added: Vec::new(),
        }
    }

    /// Selects the live data files to replace by path.
    pub fn delete_data_files(mut self, files: impl IntoIterator<Item = DataFile>) -> Self {
        self.removed.extend(files);
        self
    }

    /// Adds the newly written replacement data files.
    pub fn add_data_files(mut self, files: impl IntoIterator<Item = DataFile>) -> Self {
        self.added.extend(files);
        self
    }

    /// Set commit UUID for the snapshot.
    ///
    /// The UUID names the metadata files this action writes, so it must be
    /// unique to one execution of one action.
    pub fn set_commit_uuid(mut self, commit_uuid: Uuid) -> Self {
        self.commit_uuid = Some(commit_uuid);
        self
    }

    /// Set snapshot summary properties.
    ///
    /// Computed summary metrics take precedence over colliding keys.
    pub fn set_snapshot_properties(mut self, snapshot_properties: HashMap<String, String>) -> Self {
        self.snapshot_properties = snapshot_properties;
        self
    }
}

#[async_trait]
impl TransactionAction for RewriteFilesAction {
    type State = MergingSnapshotProducer;

    fn new_state(&self) -> Self::State {
        MergingSnapshotProducer::new(
            MergingIntent::builder()
                .commit_uuid(self.commit_uuid.unwrap_or_else(Uuid::now_v7))
                .operation(Operation::Replace)
                .snapshot_properties(self.snapshot_properties.clone())
                .data_sequence_number(self.base.current_snapshot().map(|s| s.sequence_number()))
                .removed_data_files(self.removed.clone())
                .added_data_files(self.added.clone())
                .fail_missing_delete_paths(true)
                .build(),
        )
    }

    async fn commit(&self, state: &mut Self::State, table: &Table) -> Result<ActionCommit> {
        let snapshot = self
            .base
            .current_snapshot()
            .ok_or_else(|| invalid_data!("Cannot rewrite files without a starting snapshot"))?;
        if table.metadata().uuid() != self.base.uuid()
            || table.metadata().current_snapshot_id() != Some(snapshot.snapshot_id())
        {
            return Err(invalid_data!(
                "Rewrite requires the original table and starting snapshot"
            ));
        }
        if self.removed.is_empty() || self.added.is_empty() {
            return Err(invalid_data!(
                "Rewrite requires both removed and added data files"
            ));
        }
        let mut inputs = HashSet::new();
        let mut outputs = HashSet::new();
        for (files, paths) in [(&self.removed, &mut inputs), (&self.added, &mut outputs)] {
            for file in files {
                if file.content_type() != DataContentType::Data || !paths.insert(file.file_path()) {
                    return Err(invalid_data!(
                        "Expected a unique data file: {}",
                        file.file_path()
                    ));
                }
            }
        }

        let mut seen = HashSet::new();
        let mut records = 0_u128;
        let list = table.manifest_list_reader(snapshot).load().await?;
        let reader = table.manifest_reader();
        for manifest in list.entries() {
            let manifest = reader.read(manifest).await?;
            for entry in manifest.entries().iter().filter(|e| e.is_alive()) {
                if entry.content_type() != DataContentType::Data {
                    return Err(invalid_data!("Cannot rewrite data with live delete files"));
                }
                let path = entry.file_path();
                if outputs.contains(path) {
                    return Err(invalid_data!("Replacement path is already live: {path}"));
                }
                if let Some(&input) = inputs.get(path) {
                    if !seen.insert(input) {
                        return Err(invalid_data!("Multiple live entries for input: {path}"));
                    }
                    records += u128::from(entry.record_count());
                }
            }
        }
        if let Some(path) = inputs.difference(&seen).next() {
            return Err(invalid_data!("Missing live rewrite input: {path}"));
        }
        let added: u128 = self
            .added
            .iter()
            .map(|f| u128::from(f.record_count()))
            .sum();
        if records != added {
            return Err(invalid_data!(
                "Rewrite would change record count from {records} to {added}"
            ));
        }
        state.apply(table).await
    }

    async fn cleanup(self, _state: Self::State, _table: &Table, _status: CommitStatus) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Catalog;
    use crate::memory::tests::new_memory_catalog;
    use crate::test_utils::{append_to, commit_with_fresh_state, data_file};
    use crate::transaction::tests::{make_v2_minimal_table, make_v3_minimal_table_in_catalog};
    use crate::transaction::{ApplyTransactionAction, Transaction};

    #[tokio::test]
    async fn replace_preserves_totals_and_separates_data_and_file_sequences() {
        let catalog = new_memory_catalog().await;
        let table = make_v3_minimal_table_in_catalog(&catalog).await;
        let a = data_file(&table, "a", 1);
        let b = data_file(&table, "b", 2);
        let tx = Transaction::new(&table);
        let table = tx
            .fast_append()
            .add_data_files([a.clone(), b.clone(), data_file(&table, "kept", 4)])
            .apply(tx)
            .unwrap()
            .commit(&catalog)
            .await
            .unwrap();
        let parent = table.metadata().current_snapshot().unwrap();
        let tx = Transaction::new(&table);
        tx.rewrite_files()
            .delete_data_files([a, b])
            .add_data_files([data_file(&table, "new", 3)])
            .apply(tx)
            .unwrap()
            .commit(&catalog)
            .await
            .unwrap();
        let result = catalog.load_table(table.identifier()).await.unwrap();
        let child = result.metadata().current_snapshot().unwrap();
        assert_eq!(child.parent_snapshot_id(), Some(parent.snapshot_id()));
        assert_eq!(child.summary().operation, Operation::Replace);
        // The rewritten manifest reserves IDs for four existing rows as well.
        assert_eq!(child.row_range(), Some((table.metadata().next_row_id(), 7)));
        let summary = &child.summary().additional_properties;
        for (key, expected) in [
            ("total-records", "7"),
            ("total-data-files", "2"),
            ("total-files-size", "200"),
            ("added-data-files", "1"),
            ("deleted-data-files", "2"),
            ("added-records", "3"),
            ("deleted-records", "3"),
        ] {
            assert_eq!(summary[key], expected, "{key}");
        }
        for (snapshot, expected) in [
            (parent, vec!["a", "b", "kept"]),
            (child, vec!["kept", "new"]),
        ] {
            let list = result.manifest_list_reader(snapshot).load().await.unwrap();
            let mut live = Vec::new();
            for file in list.entries() {
                let manifest = result.manifest_reader().read(file).await.unwrap();
                for entry in manifest.entries().iter().filter(|e| e.is_alive()) {
                    live.push(entry.file_path().to_owned());
                    assert_eq!(entry.sequence_number(), Some(parent.sequence_number()));
                    let source = if entry.file_path() == "new" {
                        child
                    } else {
                        parent
                    };
                    assert_eq!(entry.file_sequence_number, Some(source.sequence_number()));
                }
            }
            live.sort();
            assert_eq!(live, expected);
        }
    }

    /// Appends `a` and `b`, then replaces them with `new` using the given setters.
    async fn rewrite_with(properties: HashMap<String, String>, commit_uuid: Option<Uuid>) -> Table {
        let catalog = new_memory_catalog().await;
        let table = make_v3_minimal_table_in_catalog(&catalog).await;
        let a = data_file(&table, "a", 1);
        let b = data_file(&table, "b", 2);
        let tx = Transaction::new(&table);
        let table = tx
            .fast_append()
            .add_data_files([a.clone(), b.clone()])
            .apply(tx)
            .unwrap()
            .commit(&catalog)
            .await
            .unwrap();
        let tx = Transaction::new(&table);
        let mut action = tx
            .rewrite_files()
            .delete_data_files([a, b])
            .add_data_files([data_file(&table, "new", 3)])
            .set_snapshot_properties(properties);
        if let Some(uuid) = commit_uuid {
            action = action.set_commit_uuid(uuid);
        }
        action.apply(tx).unwrap().commit(&catalog).await.unwrap();
        catalog.load_table(table.identifier()).await.unwrap()
    }

    #[tokio::test]
    async fn caller_properties_reach_the_replace_summary_but_not_metrics() {
        let result = rewrite_with(
            HashMap::from([
                ("icestac.work-id".to_owned(), "work-1".to_owned()),
                ("added-data-files".to_owned(), "99".to_owned()),
                ("deleted-records".to_owned(), "not-a-number".to_owned()),
            ]),
            None,
        )
        .await;
        let child = result.metadata().current_snapshot().unwrap();
        assert_eq!(child.summary().operation, Operation::Replace);
        let summary = &child.summary().additional_properties;
        assert_eq!(summary["icestac.work-id"], "work-1");
        assert_eq!(summary["added-data-files"], "1");
        assert_eq!(summary["deleted-records"], "3");
        assert_eq!(summary["total-records"], "3");
    }

    #[tokio::test]
    async fn commit_uuid_names_replace_manifests_and_manifest_list() {
        let uuid = Uuid::now_v7();
        let result = rewrite_with(HashMap::new(), Some(uuid)).await;
        let child = result.metadata().current_snapshot().unwrap();
        let uuid = uuid.to_string();
        assert!(
            child.manifest_list().contains(&uuid),
            "{}",
            child.manifest_list()
        );
        let list = result.manifest_list_reader(child).load().await.unwrap();
        // Manifests this commit wrote carry its UUID. Inherited ones keep their own.
        let written: Vec<_> = list
            .entries()
            .iter()
            .filter(|m| m.added_snapshot_id == child.snapshot_id())
            .map(|m| m.manifest_path.as_str())
            .collect();
        assert!(!written.is_empty());
        for path in written {
            assert!(path.contains(&uuid), "{path}");
        }
    }

    #[tokio::test]
    async fn stale_rewrite_does_not_rebase_over_an_append() {
        let catalog = new_memory_catalog().await;
        let table = make_v3_minimal_table_in_catalog(&catalog).await;
        let a = data_file(&table, "a", 1);
        let tx = Transaction::new(&table);
        let table = tx
            .fast_append()
            .add_data_files([a.clone()])
            .apply(tx)
            .unwrap()
            .commit(&catalog)
            .await
            .unwrap();
        let tx = Transaction::new(&table);
        let pending = tx
            .rewrite_files()
            .delete_data_files([a])
            .add_data_files([data_file(&table, "new", 1)])
            .apply(tx)
            .unwrap();
        let tx = Transaction::new(&table);
        let winner = tx
            .fast_append()
            .add_data_files([data_file(&table, "b", 1)])
            .apply(tx)
            .unwrap()
            .commit(&catalog)
            .await
            .unwrap();
        let err = pending.commit(&catalog).await.unwrap_err();
        assert!(err.message().contains("starting snapshot"), "{err}");
        let actual = catalog.load_table(table.identifier()).await.unwrap();
        assert_eq!(
            actual.metadata().current_snapshot_id(),
            winner.metadata().current_snapshot_id()
        );
    }

    #[tokio::test]
    async fn rejects_invalid_file_sets_and_counts_from_untrusted_descriptors() {
        let base = make_v2_minimal_table();
        let a = data_file(&base, "a", 1);
        let table = append_to(&base, vec![a.clone()]).await;
        let new = data_file(&table, "new", 1);
        let deletes = DataFile {
            content: DataContentType::PositionDeletes,
            ..new.clone()
        };
        for (removed, added, reason) in [
            (vec![], vec![new.clone()], "requires both"),
            (vec![a.clone()], vec![], "requires both"),
            (vec![a.clone()], vec![a.clone()], "already live"),
            (
                vec![a.clone(), a.clone()],
                vec![new.clone()],
                "unique data file",
            ),
            (
                vec![a.clone()],
                vec![new.clone(), new.clone()],
                "unique data file",
            ),
            (vec![a.clone()], vec![deletes], "unique data file"),
            (
                vec![data_file(&table, "missing", 1)],
                vec![new],
                "Missing live",
            ),
            (
                vec![data_file(&table, "a", 2)],
                vec![data_file(&table, "new", 2)],
                "record count",
            ),
        ] {
            let action = Transaction::new(&table)
                .rewrite_files()
                .delete_data_files(removed)
                .add_data_files(added);
            let err = commit_with_fresh_state(action, &table).await.err().unwrap();
            assert!(err.message().contains(reason), "{err}");
        }
    }

    #[tokio::test]
    async fn rejects_snapshotless_and_ambiguous_inputs() {
        let base = make_v2_minimal_table();
        let a = data_file(&base, "a", 1);
        let first = append_to(&base, vec![a.clone()]).await;
        let duplicate = append_to(&first, vec![a.clone()]).await;
        for (table, reason) in [
            (&base, "without a starting snapshot"),
            (&duplicate, "Multiple live entries"),
        ] {
            let action = Transaction::new(table)
                .rewrite_files()
                .delete_data_files([a.clone()])
                .add_data_files([data_file(table, "new", 2)]);
            let err = commit_with_fresh_state(action, table).await.err().unwrap();
            assert!(err.message().contains(reason), "{err}");
        }
    }

    #[tokio::test]
    async fn rejects_live_deletes_already_present_at_planning() {
        let base = make_v2_minimal_table();
        let a = data_file(&base, "a", 1);
        let table = append_to(&base, vec![a.clone()]).await;
        let deletes = DataFile {
            content: DataContentType::PositionDeletes,
            ..data_file(&table, "deletes", 1)
        };
        let mut producer = MergingSnapshotProducer::new(
            MergingIntent::builder()
                .operation(Operation::Overwrite)
                .added_delete_files(vec![deletes])
                .build(),
        );
        let updates = producer.apply(&table).await.unwrap().take_updates();
        let table = Transaction::update_table_metadata(table, &updates).unwrap();
        let action = Transaction::new(&table)
            .rewrite_files()
            .delete_data_files([a])
            .add_data_files([data_file(&table, "new", 1)]);
        let err = commit_with_fresh_state(action, &table).await.err().unwrap();
        assert!(err.message().contains("live delete files"), "{err}");
    }
}
