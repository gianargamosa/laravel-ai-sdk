//! Events fired while storing files and managing vector stores. Like a prompt's, each operation's
//! events share an `invocation`.

use std::time::Duration;

use laravel::event::Event;

use crate::files::StoredFile;
use crate::stores::Store;
use crate::{Attachment, Provider};

/// A file is about to be uploaded.
#[derive(Event, Debug, Clone)]
pub struct StoringFile {
    pub invocation: u64,
    pub provider: Provider,
    pub file: Attachment,
}

/// A file was uploaded.
#[derive(Event, Debug, Clone)]
pub struct FileStored {
    pub invocation: u64,
    pub provider: Provider,
    pub file: Attachment,
    pub stored: StoredFile,
}

/// A stored file was deleted.
#[derive(Event, Debug, Clone)]
pub struct FileDeleted {
    pub invocation: u64,
    pub provider: Provider,
    pub id: String,
}

/// A vector store is about to be created.
#[derive(Event, Debug, Clone)]
pub struct CreatingStore {
    pub invocation: u64,
    pub provider: Provider,
    pub name: String,
    pub description: Option<String>,
    pub expires_when_idle_for: Option<Duration>,
    pub file_ids: Vec<String>,
}

/// A vector store was created.
#[derive(Event, Debug, Clone)]
pub struct StoreCreated {
    pub invocation: u64,
    pub provider: Provider,
    pub name: String,
    pub description: Option<String>,
    pub expires_when_idle_for: Option<Duration>,
    pub file_ids: Vec<String>,
    pub store: Store,
}

/// A vector store was deleted.
#[derive(Event, Debug, Clone)]
pub struct StoreDeleted {
    pub invocation: u64,
    pub provider: Provider,
    pub id: String,
}

/// A stored file is about to be added to a vector store.
#[derive(Event, Debug, Clone)]
pub struct AddingFileToStore {
    pub invocation: u64,
    pub provider: Provider,
    pub store_id: String,
    pub file_id: String,
}

/// A stored file was added to a vector store, as the document `document_id`.
#[derive(Event, Debug, Clone)]
pub struct FileAddedToStore {
    pub invocation: u64,
    pub provider: Provider,
    pub store_id: String,
    pub file_id: String,
    pub document_id: String,
}

/// A document is about to be removed from a vector store.
#[derive(Event, Debug, Clone)]
pub struct RemovingFileFromStore {
    pub invocation: u64,
    pub provider: Provider,
    pub store_id: String,
    pub document_id: String,
}

/// A document was removed from a vector store.
#[derive(Event, Debug, Clone)]
pub struct FileRemovedFromStore {
    pub invocation: u64,
    pub provider: Provider,
    pub store_id: String,
    pub document_id: String,
}
