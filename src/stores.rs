//! Vector stores: collections of files the provider indexes, for the model to search with the
//! [`FileSearch`](crate::FileSearch) tool.
//!
//! ```no_run
//! use ai::{Agent, Document, FileSearch, Tools};
//!
//! # async fn example() -> laravel::Result<()> {
//! let store = ai::stores::create("Knowledge Base").description("Product manuals.").await?;
//!
//! let document = store
//!     .add(Document::from_path("manuals/router.pdf"))
//!     .metadata("product", "router")
//!     .await?;
//!
//! let tools = Tools::new().provider_tool(FileSearch::new([&store.id]));
//! # Ok(()) }
//! ```
//!
//! OpenAI's vector stores and Gemini's file search stores are supported; `AI_PROVIDER` picks the
//! provider unless the request chooses one.

use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::time::Duration;

use serde::Serialize;
use serde_json::{Map, Value};

use crate::agent::next_invocation;
use crate::events::{
    AddingFileToStore, CreatingStore, FileAddedToStore, FileRemovedFromStore, RemovingFileFromStore, StoreCreated,
    StoreDeleted,
};
use crate::files::{ProviderRequest, default_provider};
use crate::gateway::stores as gateway;
use crate::{Ai, Attachment, Error, Provider};

/// Create a vector store named `name`.
pub fn create(name: impl Into<String>) -> PendingStore {
    PendingStore {
        name: name.into(),
        description: None,
        expires_when_idle_for: None,
        file_ids: Vec::new(),
        provider: None,
    }
}

/// Look up a vector store by its id.
pub fn get(id: impl Into<String>) -> ProviderRequest<Store> {
    let id = id.into();

    ProviderRequest::new(move |provider| {
        Box::pin(async move {
            supports(provider)?;
            let ai = laravel::resolve::<Ai>().await?;

            match ai.is_fake() {
                true => Ok(Store::fake(id, "fake-store", provider)),
                false => gateway::get(provider, &id).await,
            }
        })
    })
}

/// Delete a vector store. Its files stay stored with the provider.
pub fn delete(id: impl Into<String>) -> ProviderRequest<()> {
    let id = id.into();

    ProviderRequest::new(move |provider| {
        Box::pin(async move {
            supports(provider)?;
            let ai = laravel::resolve::<Ai>().await?;

            match ai.is_fake() {
                true => ai.fake_delete_store(&id),
                false => gateway::delete(provider, &id).await?,
            }

            StoreDeleted {
                invocation: next_invocation(),
                provider,
                id,
            }
            .dispatch()
            .await
        })
    })
}

/// The id a faked [`Ai`] gives the store it creates named `name`.
pub fn fake_id(name: &str) -> String {
    crate::fake::fake_id("fake_store_", name)
}

/// A vector store to create. Await it.
#[derive(Debug, Clone)]
#[must_use = "the store is created only when awaited"]
pub struct PendingStore {
    name: String,
    description: Option<String>,
    expires_when_idle_for: Option<Duration>,
    file_ids: Vec<String>,
    provider: Option<Provider>,
}

impl PendingStore {
    /// What the store holds. OpenAI only.
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Delete the store once it's gone unused this long, rounded up to whole days. OpenAI only.
    pub fn expires_when_idle_for(mut self, idle: Duration) -> Self {
        self.expires_when_idle_for = Some(idle);
        self
    }

    /// Add these stored files to the new store.
    pub fn file_ids<S: Into<String>>(mut self, ids: impl IntoIterator<Item = S>) -> Self {
        self.file_ids = ids.into_iter().map(Into::into).collect();
        self
    }

    pub fn provider(mut self, provider: Provider) -> Self {
        self.provider = Some(provider);
        self
    }

    async fn create(self) -> laravel::Result<Store> {
        let provider = match self.provider {
            Some(provider) => provider,
            None => default_provider()?,
        };
        supports(provider)?;

        let invocation = next_invocation();
        let creating = CreatingStore {
            invocation,
            provider,
            name: self.name,
            description: self.description,
            expires_when_idle_for: self.expires_when_idle_for,
            file_ids: self.file_ids,
        };
        creating.clone().dispatch().await?;

        let ai = laravel::resolve::<Ai>().await?;
        let store = match ai.is_fake() {
            true => ai.fake_create_store(&creating),
            false => {
                gateway::create(
                    provider,
                    &creating.name,
                    creating.description.as_deref(),
                    creating.expires_when_idle_for,
                    &creating.file_ids,
                )
                .await?
            }
        };

        StoreCreated {
            invocation,
            provider,
            name: creating.name,
            description: creating.description,
            expires_when_idle_for: creating.expires_when_idle_for,
            file_ids: creating.file_ids,
            store: store.clone(),
        }
        .dispatch()
        .await?;

        Ok(store)
    }
}

impl IntoFuture for PendingStore {
    type Output = laravel::Result<Store>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.create())
    }
}

/// A vector store. Its `id` is what [`FileSearch`](crate::FileSearch) takes: `vs_…` for OpenAI,
/// and `fileSearchStores/…` for Gemini.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Store {
    pub id: String,
    pub name: Option<String>,
    pub file_counts: FileCounts,
    /// Whether the provider has finished indexing the store's files, so searches find them all.
    pub ready: bool,
    pub provider: Provider,
}

/// How many of a store's files are indexed, still being indexed, or failed to index.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize)]
pub struct FileCounts {
    pub completed: u64,
    pub pending: u64,
    pub failed: u64,
}

/// A file in a vector store.
///
/// Gemini gives a file a new id in each store it's added to, so keep both ids: the document's to
/// [remove](Store::remove) it, and the file's to delete it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct StoreDocument {
    pub id: String,
    /// The stored file the document came from, when known. OpenAI's document ids are file ids.
    pub file_id: Option<String>,
}

impl From<&str> for StoreDocument {
    fn from(id: &str) -> Self {
        id.to_owned().into()
    }
}

impl From<String> for StoreDocument {
    fn from(id: String) -> Self {
        Self { id, file_id: None }
    }
}

impl From<&StoreDocument> for StoreDocument {
    fn from(document: &StoreDocument) -> Self {
        document.clone()
    }
}

impl Store {
    pub(crate) fn fake(id: String, name: &str, provider: Provider) -> Self {
        Self {
            id,
            name: Some(name.to_owned()),
            file_counts: FileCounts::default(),
            ready: true,
            provider,
        }
    }

    /// Add a file to the store. A file not yet stored with the provider is uploaded first, so
    /// pass [`Document::from_id`](crate::Document::from_id) or a
    /// [`StoredFile`](crate::files::StoredFile) for one that is.
    ///
    /// Gemini waits until it has imported the file, which takes up to a few minutes.
    pub fn add(&self, file: impl Into<Attachment>) -> AddFile {
        AddFile {
            store: self.id.clone(),
            provider: self.provider,
            file: file.into(),
            metadata: Map::new(),
        }
    }

    /// Remove a document from the store. The file stays stored with the provider unless you
    /// also call [`delete_file`](RemoveFile::delete_file).
    pub fn remove(&self, document: impl Into<StoreDocument>) -> RemoveFile {
        RemoveFile {
            store: self.id.clone(),
            provider: self.provider,
            document: document.into(),
            delete_file: false,
        }
    }

    /// The store as the provider has it now, such as once it's [`ready`](Store::ready).
    pub async fn refresh(&self) -> laravel::Result<Store> {
        get(&self.id).provider(self.provider).await
    }

    pub async fn delete(&self) -> laravel::Result<()> {
        delete(&self.id).provider(self.provider).await
    }
}

/// A file to add to a store. Await it.
#[derive(Debug, Clone)]
#[must_use = "the file is added only when awaited"]
pub struct AddFile {
    store: String,
    provider: Provider,
    file: Attachment,
    metadata: Map<String, Value>,
}

impl AddFile {
    /// Describe the file, so searches can be narrowed with
    /// [`FileSearch::filter`](crate::FileSearch::filter).
    pub fn metadata(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    async fn add(self) -> laravel::Result<StoreDocument> {
        let file_id = match self.file.stored_id() {
            Some(id) => id.to_owned(),
            None => crate::files::put(self.file.clone()).provider(self.provider).await?.id,
        };
        let invocation = next_invocation();

        AddingFileToStore {
            invocation,
            provider: self.provider,
            store_id: self.store.clone(),
            file_id: file_id.clone(),
        }
        .dispatch()
        .await?;

        let ai = laravel::resolve::<Ai>().await?;
        let id = match ai.is_fake() {
            true => ai.fake_add_file(&self.store, &file_id, self.file, self.metadata),
            false => gateway::add(self.provider, &self.store, &file_id, &self.metadata).await?,
        };

        FileAddedToStore {
            invocation,
            provider: self.provider,
            store_id: self.store,
            file_id: file_id.clone(),
            document_id: id.clone(),
        }
        .dispatch()
        .await?;

        Ok(StoreDocument {
            id,
            file_id: Some(file_id),
        })
    }
}

impl IntoFuture for AddFile {
    type Output = laravel::Result<StoreDocument>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.add())
    }
}

/// A document to remove from a store. Await it.
#[derive(Debug, Clone)]
#[must_use = "the document is removed only when awaited"]
pub struct RemoveFile {
    store: String,
    provider: Provider,
    document: StoreDocument,
    delete_file: bool,
}

impl RemoveFile {
    /// Delete the stored file too: the document's [`file_id`](StoreDocument::file_id), or else
    /// its id, which is the file's for OpenAI.
    pub fn delete_file(mut self) -> Self {
        self.delete_file = true;
        self
    }

    async fn remove(self) -> laravel::Result<()> {
        let invocation = next_invocation();
        let document = self.document.id;

        RemovingFileFromStore {
            invocation,
            provider: self.provider,
            store_id: self.store.clone(),
            document_id: document.clone(),
        }
        .dispatch()
        .await?;

        let ai = laravel::resolve::<Ai>().await?;
        match ai.is_fake() {
            true => ai.fake_remove_file(&self.store, &document),
            false => gateway::remove(self.provider, &self.store, &document).await?,
        }

        FileRemovedFromStore {
            invocation,
            provider: self.provider,
            store_id: self.store,
            document_id: document.clone(),
        }
        .dispatch()
        .await?;

        if self.delete_file {
            let file = self.document.file_id.unwrap_or(document);
            crate::files::delete(file).provider(self.provider).await?;
        }

        Ok(())
    }
}

impl IntoFuture for RemoveFile {
    type Output = laravel::Result<()>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.remove())
    }
}

fn supports(provider: Provider) -> laravel::Result<()> {
    match provider {
        Provider::OpenAi | Provider::Gemini => Ok(()),
        other => Err(Error::UnsupportedStores(other).into()),
    }
}
