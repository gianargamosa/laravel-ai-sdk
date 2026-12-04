use std::fmt;
use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::queue::{JobId, Queueable, job};
use laravel::storage;
use laravel::time::ExactDuration;
use serde::{Deserialize, Serialize};

use crate::agent::{is_unavailable, next_invocation};
use crate::config::{AiConfig, ImagesConfig};
use crate::events::{GeneratingImage, ImageFailedOver, ImageGenerated};
use crate::gateway::{Gateway, images};
use crate::{Ai, Attachment, Error, Provider, Usage};

/// Generate an image from `prompt`, with OpenAI, Gemini, or xAI:
///
/// ```no_run
/// # async fn example() -> laravel::Result<()> {
/// let image = ai::image("A donut sitting on the kitchen counter")
///     .landscape()
///     .quality(ai::ImageQuality::High)
///     .await?;
///
/// let path = image.store("donuts").disk("public").await?;
/// # Ok(()) }
/// ```
///
/// `AI_IMAGES_PROVIDER` picks the provider, Gemini unless set, as in laravel/ai.
pub fn image(prompt: impl Into<String>) -> PendingImage {
    PendingImage {
        prompt: prompt.into(),
        attachments: Vec::new(),
        size: None,
        quality: None,
        provider: None,
        model: None,
        failover: Vec::new(),
        timeout: None,
    }
}

/// How much detail to spend on an image. Each provider maps it onto its own setting: OpenAI's
/// `quality`, Gemini's `image_size` (1K, 2K, or 4K), and xAI's `resolution` (1k or 2k).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageQuality {
    Low,
    Medium,
    High,
}

impl ImageQuality {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// An image to generate. Await it, or call [`generate`](PendingImage::generate).
#[derive(Debug, Clone)]
#[must_use = "images are generated only when awaited"]
pub struct PendingImage {
    prompt: String,
    attachments: Vec<Attachment>,
    size: Option<String>,
    quality: Option<ImageQuality>,
    provider: Option<Provider>,
    model: Option<String>,
    failover: Vec<Provider>,
    timeout: Option<Duration>,
}

impl PendingImage {
    /// Reference images for the model to work from, such as a photo to restyle. Documents are
    /// rejected.
    pub fn attachments(mut self, attachments: impl IntoIterator<Item = Attachment>) -> Self {
        self.attachments.extend(attachments);
        self
    }

    /// A 1:1 image.
    pub fn square(self) -> Self {
        self.size("1:1")
    }

    /// A 2:3 image, taller than it's wide.
    pub fn portrait(self) -> Self {
        self.size("2:3")
    }

    /// A 3:2 image, wider than it's tall.
    pub fn landscape(self) -> Self {
        self.size("3:2")
    }

    /// An aspect ratio, such as `16:9`, or a size the provider takes as is, such as OpenAI's
    /// `1024x1024`. The ratios 1:1, 2:3, and 3:2 work with every provider.
    pub fn size(mut self, size: impl Into<String>) -> Self {
        self.size = Some(size.into());
        self
    }

    pub fn quality(mut self, quality: ImageQuality) -> Self {
        self.quality = Some(quality);
        self
    }

    /// Use another provider than `AI_IMAGES_PROVIDER`'s.
    pub fn provider(mut self, provider: Provider) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Use another model than the provider's default, or `AI_IMAGES_MODEL`.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Providers to try in turn, with their default image models, when the provider is rate
    /// limited, overloaded, or out of credits. Providers without an API key or an images API are
    /// skipped.
    pub fn failover(mut self, providers: impl IntoIterator<Item = Provider>) -> Self {
        self.failover = providers.into_iter().collect();
        self
    }

    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Generate the image on a queue worker instead, and store it there. Use stored attachments,
    /// such as [`Image::from_storage`](crate::Image::from_storage), rather than paths on this
    /// machine.
    pub fn queue(self) -> QueuedImage {
        QueuedImage {
            image: self,
            directory: String::new(),
            name: None,
            disk: None,
            queue: None,
        }
    }

    pub async fn generate(self) -> laravel::Result<ImageResponse> {
        if self.prompt.trim().is_empty() {
            return Err(Error::BlankImagePrompt.into());
        }

        let invocation = next_invocation();
        let mut runs = self.into_runs()?.into_iter().peekable();
        let ai = laravel::resolve::<Ai>().await?;

        while let Some(run) = runs.next() {
            match run.generate(&ai, invocation).await {
                Err(error) if is_unavailable(&error) && runs.peek().is_some() => {
                    ImageFailedOver {
                        invocation,
                        provider: run.provider,
                        model: run.model,
                        error: error.to_string(),
                    }
                    .dispatch()
                    .await?;
                }
                result => return result,
            }
        }

        unreachable!("there's always a first provider to try")
    }

    /// One run for the provider, then one for each failover provider that can take over.
    fn into_runs(self) -> laravel::Result<Vec<ImageRun>> {
        let config = laravel::config();
        let images = config.section::<ImagesConfig>();
        let provider = match self.provider {
            Some(provider) => provider,
            None => images.provider.parse()?,
        };

        if !generates_images(provider) {
            return Err(Error::UnsupportedImages(provider).into());
        }

        // The configured model belongs to the configured provider.
        let configured_model = images.model.clone().filter(|_| {
            self.provider
                .is_none_or(|chosen| images.provider.parse().ok() == Some(chosen))
        });
        let timeout = self
            .timeout
            .map(ExactDuration::from)
            .unwrap_or(config.section::<AiConfig>().timeout);
        let run = |provider: Provider, model: String| ImageRun {
            prompt: self.prompt.clone(),
            attachments: self.attachments.clone(),
            size: self.size.clone(),
            quality: self.quality,
            provider,
            model,
            timeout,
        };

        let fallbacks = self
            .failover
            .iter()
            .copied()
            .filter(|fallback| *fallback != provider && generates_images(*fallback))
            .filter(|fallback| Gateway::is_configured(*fallback))
            .map(|fallback| run(fallback, default_model(fallback).to_owned()));
        let model = self
            .model
            .clone()
            .or(configured_model)
            .unwrap_or_else(|| default_model(provider).to_owned());

        Ok([run(provider, model)].into_iter().chain(fallbacks).collect())
    }
}

impl IntoFuture for PendingImage {
    type Output = laravel::Result<ImageResponse>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.generate())
    }
}

/// A generated image.
#[derive(Clone, PartialEq)]
pub struct ImageResponse {
    /// The image's contents.
    pub bytes: Vec<u8>,
    /// Such as `image/png`.
    pub mime_type: String,
    /// The tokens the prompt and image took, where the provider reports them. xAI doesn't.
    pub usage: Usage,
    pub provider: Provider,
    pub model: String,
}

impl ImageResponse {
    /// The extension for the image's type, such as `png`.
    pub fn extension(&self) -> &'static str {
        match self.mime_type.as_str() {
            "image/jpeg" => "jpg",
            "image/webp" => "webp",
            "image/gif" => "gif",
            _ => "png",
        }
    }

    pub fn base64(&self) -> String {
        STANDARD.encode(&self.bytes)
    }

    /// A `data:` URL, for an `<img>`'s `src` without storing the image.
    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime_type, self.base64())
    }

    /// Store the image in `directory` of the default disk, under a random 40-character name with
    /// the image's extension. Await it for the path. Call `.disk(..)` to use another disk.
    pub fn store(&self, directory: impl Into<String>) -> StoreImage<'_> {
        StoreImage {
            image: self,
            directory: directory.into(),
            name: None,
            disk: None,
        }
    }

    /// Store the image as `directory/name`.
    pub fn store_as(&self, directory: impl Into<String>, name: impl Into<String>) -> StoreImage<'_> {
        StoreImage {
            name: Some(name.into()),
            ..self.store(directory)
        }
    }

    /// Store the image in `directory` of the `public` disk, which serves it at `/storage`. Disks,
    /// not files, are public in Laravel for Rust.
    pub fn store_publicly(&self, directory: impl Into<String>) -> StoreImage<'_> {
        self.store(directory).disk("public")
    }

    /// Store the image as `directory/name` on the `public` disk.
    pub fn store_publicly_as(&self, directory: impl Into<String>, name: impl Into<String>) -> StoreImage<'_> {
        self.store_as(directory, name).disk("public")
    }
}

impl fmt::Debug for ImageResponse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ImageResponse")
            .field("bytes", &format_args!("{} bytes", self.bytes.len()))
            .field("mime_type", &self.mime_type)
            .field("usage", &self.usage)
            .field("provider", &self.provider)
            .field("model", &self.model)
            .finish()
    }
}

/// An image on its way to a storage disk, from [`ImageResponse::store`]. Await it for the path.
#[must_use = "the image is stored only when awaited"]
pub struct StoreImage<'a> {
    image: &'a ImageResponse,
    directory: String,
    name: Option<String>,
    disk: Option<String>,
}

impl StoreImage<'_> {
    /// Store on this disk instead of the default one.
    pub fn disk(mut self, disk: impl Into<String>) -> Self {
        self.disk = Some(disk.into());
        self
    }

    async fn put(self) -> laravel::Result<String> {
        let name = self
            .name
            .unwrap_or_else(|| format!("{}.{}", laravel::str::random(40), self.image.extension()));
        let directory = self.directory.trim_matches('/');
        let path = match directory.is_empty() {
            true => name,
            false => format!("{directory}/{name}"),
        };
        let disk = match &self.disk {
            Some(disk) => storage::disk(disk)?,
            None => storage::default_disk()?,
        };

        disk.put(&path, &self.image.bytes).await?;

        Ok(path)
    }
}

impl<'a> IntoFuture for StoreImage<'a> {
    type Output = laravel::Result<String>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.put())
    }
}

/// An image to generate on a queue worker, from [`PendingImage::queue`]. Await it to push the
/// job, which returns its id.
///
/// A closure can't cross the queue, so the worker stores the image where you say, and fires
/// [`ImageGenerated`] for listeners to act on it.
#[must_use = "a queued image is pushed only when it's awaited"]
pub struct QueuedImage {
    image: PendingImage,
    directory: String,
    name: Option<String>,
    disk: Option<String>,
    queue: Option<String>,
}

impl QueuedImage {
    /// Store the image in `directory`, under a random name, as [`ImageResponse::store`] does.
    pub fn store(mut self, directory: impl Into<String>) -> Self {
        self.directory = directory.into();
        self
    }

    /// Store the image as `directory/name`.
    pub fn store_as(mut self, directory: impl Into<String>, name: impl Into<String>) -> Self {
        self.directory = directory.into();
        self.name = Some(name.into());
        self
    }

    /// Store on this disk instead of the default one.
    pub fn disk(mut self, disk: impl Into<String>) -> Self {
        self.disk = Some(disk.into());
        self
    }

    /// Push onto this queue instead of the default one.
    pub fn on_queue(mut self, queue: impl Into<String>) -> Self {
        self.queue = Some(queue.into());
        self
    }

    async fn push(self) -> laravel::Result<JobId> {
        let image = self.image;
        let job = GenerateImage {
            prompt: image.prompt,
            attachments: image.attachments,
            size: image.size,
            quality: image.quality,
            provider: image.provider,
            model: image.model,
            failover: image.failover,
            directory: self.directory,
            name: self.name,
            disk: self.disk,
        };

        match self.queue {
            Some(queue) => job.dispatch().on_queue(queue).await,
            None => job.dispatch().await,
        }
    }
}

impl IntoFuture for QueuedImage {
    type Output = laravel::Result<JobId>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.push())
    }
}

/// Generates and stores an image on a queue worker. Push one with [`PendingImage::queue`].
#[derive(Debug, Queueable)]
pub struct GenerateImage {
    pub prompt: String,
    pub attachments: Vec<Attachment>,
    pub size: Option<String>,
    pub quality: Option<ImageQuality>,
    pub provider: Option<Provider>,
    pub model: Option<String>,
    pub failover: Vec<Provider>,
    pub directory: String,
    pub name: Option<String>,
    pub disk: Option<String>,
}

#[job(name = "ai.generate_image")]
impl GenerateImage {
    async fn handle(self) -> laravel::Result<()> {
        let image = PendingImage {
            prompt: self.prompt,
            attachments: self.attachments,
            size: self.size,
            quality: self.quality,
            provider: self.provider,
            model: self.model,
            failover: self.failover,
            timeout: None,
        }
        .await?;
        let store = match self.name {
            Some(name) => image.store_as(self.directory, name),
            None => image.store(self.directory),
        };

        match self.disk {
            Some(disk) => store.disk(disk).await.map(drop),
            None => store.await.map(drop),
        }
    }
}

/// Everything a gateway needs to generate an image.
#[derive(Debug, Clone)]
pub(crate) struct ImageRun {
    pub prompt: String,
    pub attachments: Vec<Attachment>,
    pub size: Option<String>,
    pub quality: Option<ImageQuality>,
    pub provider: Provider,
    pub model: String,
    pub timeout: ExactDuration,
}

impl ImageRun {
    async fn generate(&self, ai: &Ai, invocation: u64) -> laravel::Result<ImageResponse> {
        GeneratingImage {
            invocation,
            provider: self.provider,
            model: self.model.clone(),
            prompt: self.prompt.clone(),
        }
        .dispatch()
        .await?;

        let response = match ai.is_fake() {
            true => ai.generate_image(self)?,
            false => images::generate(self).await?,
        };

        ImageGenerated {
            invocation,
            prompt: self.prompt.clone(),
            response: response.clone(),
        }
        .dispatch()
        .await?;

        Ok(response)
    }
}

fn generates_images(provider: Provider) -> bool {
    matches!(provider, Provider::OpenAi | Provider::Gemini | Provider::Xai)
}

/// laravel/ai's defaults.
pub(crate) fn default_model(provider: Provider) -> &'static str {
    match provider {
        Provider::OpenAi => "gpt-image-2.5-flare",
        Provider::Xai => "grok-imagine-image-2.0",
        _ => "gemini-3.1-flash-image",
    }
}
