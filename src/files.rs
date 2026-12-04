//! Images and documents to attach to a prompt or a message, and to store with the provider.

mod stored;

use std::path::{Path, PathBuf};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::UploadedFile;
use laravel::storage;
use serde::{Deserialize, Serialize};

pub(crate) use self::stored::default_provider;
pub use self::stored::{ProviderRequest, StoredFile, Upload, delete, fake_id, get, put};

/// The image types every provider reads. Other uploads are sent as documents.
const IMAGE_TYPES: [&str; 4] = ["image/jpeg", "image/png", "image/gif", "image/webp"];

/// An image or document for the model to read alongside the text, built with [`Image`] or
/// [`Document`]:
///
/// ```no_run
/// use ai::{Document, Image};
///
/// # async fn example() -> laravel::Result<()> {
/// let response = ai::agent("You review receipts.")
///     .prompt("What did I spend, and where?")
///     .attachments([
///         Image::from_path("receipts/lunch.jpg"),
///         Document::from_storage("statements/march.pdf"),
///     ])
///     .await?;
/// # Ok(()) }
/// ```
///
/// Attachments serialize with serde, in the same form as laravel/ai's, so a [`Message`] keeps
/// its attachments when you store the conversation. Files on disk are read when the prompt is
/// sent, so a stored message refers to them rather than holding their contents.
///
/// [`Message`]: crate::Message
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(into = "Stored", try_from = "Stored")]
pub struct Attachment {
    kind: Kind,
    source: Source,
    name: Option<String>,
    mime: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Image,
    Document,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Source {
    Base64(String),
    Path(PathBuf),
    Storage { path: String, disk: Option<String> },
    Url(String),
    Provider(String),
}

/// Builds image [`Attachment`]s.
pub struct Image;

/// Builds document [`Attachment`]s, such as PDFs and text files.
pub struct Document;

macro_rules! constructors {
    ($kind:expr) => {
        /// Base64-encoded contents.
        pub fn from_base64(base64: impl Into<String>, mime_type: impl Into<String>) -> Attachment {
            Attachment::new($kind, Source::Base64(base64.into())).with_mime_type(mime_type)
        }

        /// Raw contents.
        pub fn from_bytes(bytes: impl AsRef<[u8]>, mime_type: impl Into<String>) -> Attachment {
            Self::from_base64(STANDARD.encode(bytes), mime_type)
        }

        /// A file on this machine, read when the prompt is sent. Its type comes from its extension.
        pub fn from_path(path: impl Into<PathBuf>) -> Attachment {
            Attachment::new($kind, Source::Path(path.into()))
        }

        /// A file on the default storage disk.
        pub fn from_storage(path: impl Into<String>) -> Attachment {
            Attachment::new(
                $kind,
                Source::Storage {
                    path: path.into(),
                    disk: None,
                },
            )
        }

        /// A file on the storage disk called `disk`.
        pub fn from_disk(disk: impl Into<String>, path: impl Into<String>) -> Attachment {
            Attachment::new(
                $kind,
                Source::Storage {
                    path: path.into(),
                    disk: Some(disk.into()),
                },
            )
        }

        /// A file the provider fetches from a public URL.
        pub fn from_url(url: impl Into<String>) -> Attachment {
            Attachment::new($kind, Source::Url(url.into()))
        }

        /// A file already uploaded to the provider, by its id.
        pub fn from_id(id: impl Into<String>) -> Attachment {
            Attachment::new($kind, Source::Provider(id.into()))
        }

        /// A file the user uploaded, named as they named it.
        pub async fn from_upload(file: &UploadedFile) -> laravel::Result<Attachment> {
            let mime = upload_type(file).unwrap_or("application/octet-stream");

            Ok(Self::from_bytes(file.bytes().await?, mime).named(file.client_name()))
        }
    };
}

impl Image {
    constructors!(Kind::Image);
}

impl Document {
    constructors!(Kind::Document);

    /// Text, such as Markdown or CSV.
    pub fn from_string(text: impl AsRef<str>, mime_type: impl Into<String>) -> Attachment {
        Self::from_bytes(text.as_ref(), mime_type)
    }
}

impl Attachment {
    fn new(kind: Kind, source: Source) -> Self {
        Self {
            kind,
            source,
            name: None,
            mime: None,
        }
    }

    /// A file the user uploaded: an image if it's a JPEG, PNG, GIF, or WebP, else a document.
    pub async fn from_upload(file: &UploadedFile) -> laravel::Result<Self> {
        match upload_type(file).is_some_and(|mime| IMAGE_TYPES.contains(&mime)) {
            true => Image::from_upload(file).await,
            false => Document::from_upload(file).await,
        }
    }

    /// Name the file. Providers show a document's name to the model.
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Set the file's MIME type, instead of the type its name or disk suggests.
    pub fn with_mime_type(mut self, mime_type: impl Into<String>) -> Self {
        self.mime = Some(mime_type.into());
        self
    }

    /// The file's name, or the last part of its path.
    pub fn name(&self) -> Option<&str> {
        let path = match &self.source {
            Source::Path(path) => path.file_name().and_then(|name| name.to_str()),
            Source::Storage { path, .. } => Path::new(path).file_name().and_then(|name| name.to_str()),
            _ => None,
        };

        self.name.as_deref().or(path)
    }

    pub fn is_image(&self) -> bool {
        self.kind == Kind::Image
    }

    pub fn is_document(&self) -> bool {
        self.kind == Kind::Document
    }

    /// Read the file, if it's on this machine or a storage disk, to send it.
    pub(crate) async fn load(&self) -> laravel::Result<File> {
        let guess = |path: &Path| mime_guess::from_path(path).first_raw().map(str::to_owned);

        let (data, mime) = match &self.source {
            Source::Base64(base64) => (Data::Inline(STANDARD.decode(base64)?), None),
            Source::Path(path) => (Data::Inline(tokio::fs::read(path).await?), guess(path)),
            Source::Storage { path, disk } => {
                let disk = match disk {
                    Some(disk) => storage::disk(disk)?,
                    None => storage::default_disk()?,
                };

                (
                    Data::Inline(disk.get(path).await?.to_vec()),
                    disk.mime_type(path).await?,
                )
            }
            Source::Url(url) => (Data::Url(url.clone()), None),
            Source::Provider(id) => (Data::Id(id.clone()), None),
        };

        Ok(File {
            kind: self.kind,
            name: self.name().map(str::to_owned),
            mime: self.mime.clone().or(mime),
            data,
        })
    }
}

/// What the file is, judged by its contents, or by what the browser said for text files, which
/// have no signature to read.
fn upload_type(file: &UploadedFile) -> Option<&str> {
    file.content_type().or_else(|| file.client_content_type())
}

/// An attachment, read and ready to send.
#[derive(Debug)]
pub(crate) struct File {
    pub kind: Kind,
    pub name: Option<String>,
    mime: Option<String>,
    pub data: Data,
}

#[derive(Debug)]
pub(crate) enum Data {
    Inline(Vec<u8>),
    Url(String),
    Id(String),
}

impl File {
    pub fn is_image(&self) -> bool {
        self.kind == Kind::Image
    }

    pub fn mime(&self) -> Option<&str> {
        self.mime.as_deref()
    }

    /// The MIME type, or a generic one for providers that require a type.
    pub fn mime_or_default(&self) -> &str {
        self.mime().unwrap_or(match self.kind {
            Kind::Image => "image/png",
            Kind::Document => "application/octet-stream",
        })
    }

    pub fn is_text(&self) -> bool {
        self.mime().is_some_and(|mime| mime.starts_with("text/"))
    }

    pub fn base64(bytes: &[u8]) -> String {
        STANDARD.encode(bytes)
    }

    pub fn data_url(&self, bytes: &[u8]) -> String {
        format!("data:{};base64,{}", self.mime_or_default(), Self::base64(bytes))
    }

    /// A name for a document that has none, since some providers require one.
    pub fn filename(&self) -> String {
        if let Some(name) = &self.name {
            return name.clone();
        }

        let extension = match self.mime() {
            Some("text/plain") => ".txt",
            Some("text/markdown") => ".md",
            Some("text/csv") => ".csv",
            Some("text/html") => ".html",
            Some("application/pdf") => ".pdf",
            Some("application/json") => ".json",
            _ => "",
        };

        format!("document{extension}")
    }
}

/// laravel/ai's array form of a file, such as `{"type": "local-image", "path": "..."}`.
#[derive(Serialize, Deserialize)]
struct Stored {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    disk: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mime: Option<String>,
}

impl From<Attachment> for Stored {
    fn from(attachment: Attachment) -> Self {
        let mut stored = Stored {
            kind: String::new(),
            name: attachment.name,
            base64: None,
            path: None,
            disk: None,
            url: None,
            id: None,
            mime: attachment.mime,
        };

        let source = match attachment.source {
            Source::Base64(base64) => {
                stored.base64 = Some(base64);
                "base64"
            }
            Source::Path(path) => {
                stored.path = Some(path.to_string_lossy().into_owned());
                "local"
            }
            Source::Storage { path, disk } => {
                stored.path = Some(path);
                stored.disk = disk;
                "stored"
            }
            Source::Url(url) => {
                stored.url = Some(url);
                "remote"
            }
            Source::Provider(id) => {
                stored.id = Some(id);
                "provider"
            }
        };
        let kind = match attachment.kind {
            Kind::Image => "image",
            Kind::Document => "document",
        };

        stored.kind = format!("{source}-{kind}");
        stored
    }
}

impl TryFrom<Stored> for Attachment {
    type Error = String;

    fn try_from(stored: Stored) -> Result<Self, Self::Error> {
        let unknown = || format!("unknown attachment type `{}`", stored.kind);
        let (source, kind) = stored.kind.split_once('-').ok_or_else(unknown)?;
        let kind = match kind {
            "image" => Kind::Image,
            "document" => Kind::Document,
            _ => return Err(unknown()),
        };
        let missing = |field: &str| format!("a `{}` attachment needs `{field}`", stored.kind);

        let source = match source {
            "base64" => Source::Base64(stored.base64.clone().ok_or_else(|| missing("base64"))?),
            "local" => Source::Path(stored.path.clone().ok_or_else(|| missing("path"))?.into()),
            "stored" => Source::Storage {
                path: stored.path.clone().ok_or_else(|| missing("path"))?,
                disk: stored.disk.clone(),
            },
            "remote" => Source::Url(stored.url.clone().ok_or_else(|| missing("url"))?),
            "provider" => Source::Provider(stored.id.clone().ok_or_else(|| missing("id"))?),
            _ => return Err(unknown()),
        };

        Ok(Self {
            kind,
            source,
            name: stored.name,
            mime: stored.mime,
        })
    }
}
