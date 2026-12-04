//! Files stored with a provider, uploaded once and then attached to prompts or added to vector
//! stores by their id.

use std::borrow::Cow;
use std::future::{Future, IntoFuture};
use std::marker::PhantomData;
use std::pin::Pin;

use laravel::http::client;
use serde::Serialize;

use super::{Attachment, Data, Document, Image, Kind, Source};
use crate::agent::next_invocation;
use crate::config::AiConfig;
use crate::events::{FileDeleted, FileStored, StoringFile};
use crate::gateway::files as gateway;
use crate::{Ai, Error, Provider};

type Run<T> = Box<dyn FnOnce(Provider) -> Pin<Box<dyn Future<Output = laravel::Result<T>> + Send>> + Send>;

/// Upload a file to the provider, to attach to prompts by its id or add to a
/// [vector store](crate::stores) without sending it again:
///
/// ```no_run
/// use ai::{Document, Provider};
///
/// # async fn example() -> laravel::Result<()> {
/// let stored = ai::files::put(Document::from_path("manuals/router.pdf"))
///     .provider(Provider::Anthropic)
///     .await?;
///
/// let response = ai::agent("You answer questions about the router.")
///     .prompt("How do I reset it?")
///     .attachments([stored.document()])
///     .await?;
/// # Ok(()) }
/// ```
///
/// OpenAI, Anthropic, and Gemini store files; `AI_PROVIDER` picks the provider unless the request
/// chooses one. Files on disk, on a storage disk, or at a URL are read and uploaded. A file given
/// by its id is already stored, so it comes back as it is.
pub fn put(file: impl Into<Attachment>) -> ProviderRequest<StoredFile> {
    let file = file.into();

    ProviderRequest::new(move |provider| Box::pin(store(file, provider)))
}

/// Look up a stored file by its id.
pub fn get(id: impl Into<String>) -> ProviderRequest<StoredFile> {
    let id = id.into();

    ProviderRequest::new(move |provider| {
        Box::pin(async move {
            supports(provider)?;
            let ai = laravel::resolve::<Ai>().await?;

            match ai.is_fake() {
                true => Ok(StoredFile {
                    id,
                    mime_type: None,
                    provider,
                }),
                false => gateway::get(provider, &id).await,
            }
        })
    })
}

/// Delete a stored file from the provider.
pub fn delete(id: impl Into<String>) -> ProviderRequest<()> {
    let id = id.into();

    ProviderRequest::new(move |provider| {
        Box::pin(async move {
            supports(provider)?;
            let ai = laravel::resolve::<Ai>().await?;

            match ai.is_fake() {
                true => ai.fake_delete_file(&id),
                false => gateway::delete(provider, &id).await?,
            }

            FileDeleted {
                invocation: next_invocation(),
                provider,
                id,
            }
            .dispatch()
            .await
        })
    })
}

/// The id a faked [`Ai`] gives a file it stores: one derived from the file's name, or from its
/// contents when it has no name.
pub fn fake_id(name: &str) -> String {
    crate::fake::fake_id("fake_file_", name)
}

/// A request to a provider's files or vector stores. Await it, after choosing the provider with
/// [`provider`](ProviderRequest::provider) if `AI_PROVIDER`'s isn't the one.
#[must_use = "the request is sent only when awaited"]
pub struct ProviderRequest<T> {
    provider: Option<Provider>,
    run: Run<T>,
    output: PhantomData<fn() -> T>,
}

impl<T> ProviderRequest<T> {
    pub(crate) fn new(
        run: impl FnOnce(Provider) -> Pin<Box<dyn Future<Output = laravel::Result<T>> + Send>> + Send + 'static,
    ) -> Self {
        Self {
            provider: None,
            run: Box::new(run),
            output: PhantomData,
        }
    }

    pub fn provider(mut self, provider: Provider) -> Self {
        self.provider = Some(provider);
        self
    }
}

impl<T: Send + 'static> IntoFuture for ProviderRequest<T> {
    type Output = laravel::Result<T>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move {
            let provider = match self.provider {
                Some(provider) => provider,
                None => default_provider()?,
            };

            (self.run)(provider).await
        })
    }
}

/// `AI_PROVIDER`'s provider.
pub(crate) fn default_provider() -> laravel::Result<Provider> {
    Ok(laravel::config().section::<AiConfig>().provider.parse()?)
}

/// A file the provider stores.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct StoredFile {
    /// The provider's id for the file: `file-…` for OpenAI, `file_…` for Anthropic, and
    /// `files/…` for Gemini.
    pub id: String,
    /// The file's type, when the provider reports it. OpenAI's is judged by the file's name.
    pub mime_type: Option<String>,
    pub provider: Provider,
}

impl StoredFile {
    /// The file as a document to attach to a prompt.
    pub fn document(&self) -> Attachment {
        Document::from_id(&self.id)
    }

    /// The file as an image to attach to a prompt.
    pub fn image(&self) -> Attachment {
        Image::from_id(&self.id)
    }
}

impl From<StoredFile> for Attachment {
    fn from(file: StoredFile) -> Self {
        file.document()
    }
}

impl From<&StoredFile> for Attachment {
    fn from(file: &StoredFile) -> Self {
        file.document()
    }
}

/// A file read and ready to upload, as a faked [`Ai`] records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Upload {
    /// The file's name, or one made up from its type, such as `document.pdf`.
    pub name: String,
    pub mime_type: String,
    pub contents: Vec<u8>,
    pub provider: Provider,
}

impl Upload {
    /// The contents as text.
    pub fn text(&self) -> Cow<'_, str> {
        String::from_utf8_lossy(&self.contents)
    }

    /// Read `attachment`, fetching it if it's at a URL.
    async fn read(attachment: &Attachment, provider: Provider) -> laravel::Result<Self> {
        let file = attachment.load().await?;
        let mime = file.mime().map(str::to_owned);
        let fallback_mime = file.mime_or_default().to_owned();
        let name = match (file.name.clone(), file.kind) {
            (Some(name), _) => Some(name),
            (None, Kind::Document) => Some(file.filename()),
            (None, Kind::Image) => None,
        };

        let (contents, fetched_type) = match file.data {
            Data::Inline(bytes) => (bytes, None),
            Data::Url(url) => {
                let response = client::get(url).send().await?.ensure_successful()?;
                let fetched_type = response
                    .header("content-type")
                    .and_then(|value| value.split(';').next())
                    .map(|value| value.trim().to_owned());

                (response.bytes().to_vec(), fetched_type)
            }
            Data::Id(_) => unreachable!("files stored by id aren't uploaded"),
        };

        let mime_type = mime.or(fetched_type).unwrap_or(fallback_mime);
        let name = name.unwrap_or_else(|| {
            let extension = mime_guess::get_mime_extensions_str(&mime_type)
                .and_then(|extensions| extensions.first())
                .map(|extension| format!(".{extension}"))
                .unwrap_or_default();
            format!("image{extension}")
        });

        Ok(Self {
            name,
            mime_type,
            contents,
            provider,
        })
    }
}

impl Attachment {
    /// Upload the file to the provider, as [`ai::files::put`](put) does.
    pub fn put(self) -> ProviderRequest<StoredFile> {
        put(self)
    }

    /// The provider's id for the file, if it's [already stored](Document::from_id).
    pub(crate) fn stored_id(&self) -> Option<&str> {
        match &self.source {
            Source::Provider(id) => Some(id),
            _ => None,
        }
    }

    /// The name of a file at a URL: the URL's last part, if it looks like a file name.
    fn url_name(&self) -> Option<&str> {
        let Source::Url(url) = &self.source else {
            return None;
        };
        let url = url.split(['?', '#']).next()?;
        let (_, path) = url.split_once("://").map_or(url, |(_, rest)| rest).split_once('/')?;
        let name = path.rsplit('/').next()?;

        name.contains('.').then_some(name)
    }
}

async fn store(file: Attachment, provider: Provider) -> laravel::Result<StoredFile> {
    supports(provider)?;

    if let Some(id) = file.stored_id() {
        return Ok(StoredFile {
            id: id.to_owned(),
            mime_type: file.mime.clone(),
            provider,
        });
    }

    let file = match (file.name(), file.url_name()) {
        (None, Some(name)) => {
            let name = name.to_owned();
            file.named(name)
        }
        _ => file,
    };
    let invocation = next_invocation();

    StoringFile {
        invocation,
        provider,
        file: file.clone(),
    }
    .dispatch()
    .await?;

    let upload = Upload::read(&file, provider).await?;
    let ai = laravel::resolve::<Ai>().await?;
    let stored = match ai.is_fake() {
        true => {
            let id = match file.name() {
                Some(name) => fake_id(name),
                None => fake_id(&upload.text()),
            };
            ai.fake_store_file(upload, id)
        }
        false => gateway::put(provider, &upload).await?,
    };

    FileStored {
        invocation,
        provider,
        file,
        stored: stored.clone(),
    }
    .dispatch()
    .await?;

    Ok(stored)
}

fn supports(provider: Provider) -> laravel::Result<()> {
    match provider {
        Provider::OpenAi | Provider::Anthropic | Provider::Gemini => Ok(()),
        other => Err(Error::UnsupportedFiles(other).into()),
    }
}
