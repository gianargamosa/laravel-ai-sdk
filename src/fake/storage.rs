//! What a faked [`Ai`] records of stored files and vector stores, and the assertions on it.

use std::sync::{MutexGuard, PoisonError};
use std::time::Duration;

use serde_json::{Map, Value};

use crate::events::CreatingStore;
use crate::files::{StoredFile, Upload};
use crate::stores::{self, Store};
use crate::{Ai, Attachment, Provider};

/// Everything stored, deleted, added, and removed.
#[derive(Debug, Default)]
pub(super) struct Storage {
    uploads: Vec<Upload>,
    deleted_files: Vec<String>,
    created_stores: Vec<CreatedStore>,
    deleted_stores: Vec<String>,
    added: Vec<AddedFile>,
    removed: Vec<(String, String)>,
}

/// A [vector store](crate::stores) a faked [`Ai`] created.
#[derive(Debug, Clone, PartialEq)]
pub struct CreatedStore {
    pub name: String,
    pub description: Option<String>,
    pub expires_when_idle_for: Option<Duration>,
    pub file_ids: Vec<String>,
    pub provider: Provider,
}

/// A file a faked [`Ai`] added to a vector store.
#[derive(Debug, Clone, PartialEq)]
pub struct AddedFile {
    pub store_id: String,
    /// The stored file's id, which for a file uploaded on the way is
    /// [`ai::files::fake_id`](crate::files::fake_id) of its name.
    pub file_id: String,
    /// The file as it was given: an upload, or a [stored file](crate::Document::from_id).
    pub file: Attachment,
    pub metadata: Map<String, Value>,
}

/// An id from a hash of `text`, so the same name always gets the same id.
pub(crate) fn fake_id(prefix: &str, text: &str) -> String {
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    });

    format!("{prefix}{hash:016x}")
}

impl Ai {
    fn storage(&self) -> MutexGuard<'_, Storage> {
        self.expect_fake()
            .storage
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn fake_store_file(&self, upload: Upload, id: String) -> StoredFile {
        let stored = StoredFile {
            id,
            mime_type: Some(upload.mime_type.clone()),
            provider: upload.provider,
        };

        self.storage().uploads.push(upload);
        stored
    }

    pub(crate) fn fake_delete_file(&self, id: &str) {
        self.storage().deleted_files.push(id.to_owned());
    }

    pub(crate) fn fake_create_store(&self, store: &CreatingStore) -> Store {
        self.storage().created_stores.push(CreatedStore {
            name: store.name.clone(),
            description: store.description.clone(),
            expires_when_idle_for: store.expires_when_idle_for,
            file_ids: store.file_ids.clone(),
            provider: store.provider,
        });

        Store::fake(stores::fake_id(&store.name), &store.name, store.provider)
    }

    pub(crate) fn fake_delete_store(&self, id: &str) {
        self.storage().deleted_stores.push(id.to_owned());
    }

    /// Add a file, returning the document's id, which is the file's.
    pub(crate) fn fake_add_file(
        &self,
        store: &str,
        file_id: &str,
        file: Attachment,
        metadata: Map<String, Value>,
    ) -> String {
        self.storage().added.push(AddedFile {
            store_id: store.to_owned(),
            file_id: file_id.to_owned(),
            file,
            metadata,
        });

        file_id.to_owned()
    }

    pub(crate) fn fake_remove_file(&self, store: &str, document: &str) {
        self.storage().removed.push((store.to_owned(), document.to_owned()));
    }

    /// Every file uploaded, oldest first.
    pub fn stored_files(&self) -> Vec<Upload> {
        self.storage().uploads.clone()
    }

    /// Assert that an uploaded file matches `predicate`:
    ///
    /// ```ignore
    /// ai.assert_file_stored(|file| file.name == "hello.txt" && file.text() == "Hello!");
    /// ```
    #[track_caller]
    pub fn assert_file_stored(&self, predicate: impl Fn(&Upload) -> bool) {
        let uploads = self.stored_files();

        assert!(
            uploads.iter().any(predicate),
            "expected a matching file to be stored, but none of the {} files matched: {uploads:#?}",
            uploads.len()
        );
    }

    #[track_caller]
    pub fn assert_file_not_stored(&self, predicate: impl Fn(&Upload) -> bool) {
        let matching: Vec<_> = self.stored_files().into_iter().filter(predicate).collect();

        assert!(
            matching.is_empty(),
            "expected no matching file to be stored, but found: {matching:#?}"
        );
    }

    #[track_caller]
    pub fn assert_nothing_stored(&self) {
        let uploads = self.stored_files();

        assert!(
            uploads.is_empty(),
            "expected no files to be stored, received: {uploads:#?}"
        );
    }

    #[track_caller]
    pub fn assert_file_deleted(&self, id: &str) {
        let deleted = self.storage().deleted_files.clone();

        assert!(
            deleted.iter().any(|deleted| deleted == id),
            "expected file `{id}` to be deleted, but the deleted files were: {deleted:?}"
        );
    }

    #[track_caller]
    pub fn assert_file_not_deleted(&self, id: &str) {
        let deleted = self.storage().deleted_files.clone();

        assert!(
            !deleted.iter().any(|deleted| deleted == id),
            "expected file `{id}` not to be deleted"
        );
    }

    #[track_caller]
    pub fn assert_no_files_deleted(&self) {
        let deleted = self.storage().deleted_files.clone();

        assert!(
            deleted.is_empty(),
            "expected no files to be deleted, but deleted: {deleted:?}"
        );
    }

    /// Every vector store created, oldest first.
    pub fn created_stores(&self) -> Vec<CreatedStore> {
        self.storage().created_stores.clone()
    }

    /// Assert that a vector store named `name` was created. Check its other details with
    /// [`created_stores`](Ai::created_stores).
    #[track_caller]
    pub fn assert_store_created(&self, name: &str) {
        let created = self.created_stores();

        assert!(
            created.iter().any(|store| store.name == name),
            "expected a store named `{name}` to be created, but the stores created were: {created:#?}"
        );
    }

    #[track_caller]
    pub fn assert_store_not_created(&self, name: &str) {
        let created = self.created_stores();

        assert!(
            !created.iter().any(|store| store.name == name),
            "expected no store named `{name}` to be created"
        );
    }

    #[track_caller]
    pub fn assert_no_stores_created(&self) {
        let created = self.created_stores();

        assert!(
            created.is_empty(),
            "expected no stores to be created, received: {created:#?}"
        );
    }

    #[track_caller]
    pub fn assert_store_deleted(&self, id: &str) {
        let deleted = self.storage().deleted_stores.clone();

        assert!(
            deleted.iter().any(|deleted| deleted == id),
            "expected store `{id}` to be deleted, but the deleted stores were: {deleted:?}"
        );
    }

    #[track_caller]
    pub fn assert_store_not_deleted(&self, id: &str) {
        let deleted = self.storage().deleted_stores.clone();

        assert!(
            !deleted.iter().any(|deleted| deleted == id),
            "expected store `{id}` not to be deleted"
        );
    }

    #[track_caller]
    pub fn assert_no_stores_deleted(&self) {
        let deleted = self.storage().deleted_stores.clone();

        assert!(
            deleted.is_empty(),
            "expected no stores to be deleted, but deleted: {deleted:?}"
        );
    }

    /// Every file added to a vector store, oldest first.
    pub fn added_files(&self) -> Vec<AddedFile> {
        self.storage().added.clone()
    }

    /// Assert that the file `file_id` was added to the store `store_id`.
    #[track_caller]
    pub fn assert_added(&self, store_id: &str, file_id: &str) {
        let added = self.added_files();

        assert!(
            added
                .iter()
                .any(|added| added.store_id == store_id && added.file_id == file_id),
            "expected file `{file_id}` to be added to store `{store_id}`, but the files added were: {added:#?}"
        );
    }

    #[track_caller]
    pub fn assert_not_added(&self, store_id: &str, file_id: &str) {
        let added = self.added_files();

        assert!(
            !added
                .iter()
                .any(|added| added.store_id == store_id && added.file_id == file_id),
            "expected file `{file_id}` not to be added to store `{store_id}`"
        );
    }

    /// Assert that the document `document_id` was removed from the store `store_id`.
    #[track_caller]
    pub fn assert_removed(&self, store_id: &str, document_id: &str) {
        let removed = self.storage().removed.clone();

        assert!(
            removed
                .iter()
                .any(|(store, document)| store == store_id && document == document_id),
            "expected document `{document_id}` to be removed from store `{store_id}`, but the removals were: \
             {removed:?}"
        );
    }

    #[track_caller]
    pub fn assert_not_removed(&self, store_id: &str, document_id: &str) {
        let removed = self.storage().removed.clone();

        assert!(
            !removed
                .iter()
                .any(|(store, document)| store == store_id && document == document_id),
            "expected document `{document_id}` not to be removed from store `{store_id}`"
        );
    }
}
