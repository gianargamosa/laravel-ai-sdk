use std::fmt;
use std::future::{Future, IntoFuture};
use std::path::PathBuf;
use std::pin::Pin;
use std::time::Duration;

use laravel::http::UploadedFile;
use laravel::time::ExactDuration;
use serde::Serialize;

use crate::agent::next_invocation;
use crate::config::{AiConfig, ElevenLabsConfig, TranscriptionConfig};
use crate::events::{GeneratingTranscription, TranscriptionGenerated};
use crate::files::{Data, File};
use crate::gateway;
use crate::{Ai, Attachment, Document, Error, Provider, Usage};

/// Builds [`PendingTranscription`]s: speech to text, from a file, a storage disk, bytes, or an
/// upload.
///
/// ```no_run
/// use ai::Transcription;
///
/// # async fn example() -> laravel::Result<()> {
/// let transcript = Transcription::from_storage("calls/1234.mp3").diarize().await?;
///
/// for segment in &transcript.segments {
///     println!("{}: {}", segment.speaker, segment.text);
/// }
/// # Ok(()) }
/// ```
///
/// `AI_TRANSCRIPTION_PROVIDER` picks the provider, OpenAI unless set. OpenAI, Mistral, and
/// ElevenLabs transcribe.
pub struct Transcription;

impl Transcription {
    /// A file on this machine, read when the transcription is generated. Its type comes from its
    /// extension.
    pub fn from_path(path: impl Into<PathBuf>) -> PendingTranscription {
        PendingTranscription::new(Document::from_path(path))
    }

    /// A file on the default storage disk.
    pub fn from_storage(path: impl Into<String>) -> PendingTranscription {
        PendingTranscription::new(Document::from_storage(path))
    }

    /// A file on the storage disk called `disk`.
    pub fn from_disk(disk: impl Into<String>, path: impl Into<String>) -> PendingTranscription {
        PendingTranscription::new(Document::from_disk(disk, path))
    }

    /// Raw audio, such as `audio/mpeg`.
    pub fn from_bytes(bytes: impl AsRef<[u8]>, mime_type: impl Into<String>) -> PendingTranscription {
        PendingTranscription::new(Document::from_bytes(bytes, mime_type))
    }

    /// Base64-encoded audio.
    pub fn from_base64(base64: impl Into<String>, mime_type: impl Into<String>) -> PendingTranscription {
        PendingTranscription::new(Document::from_base64(base64, mime_type))
    }

    /// Audio the user uploaded. It's read now, because uploads are deleted once the request ends.
    pub async fn from_upload(file: &UploadedFile) -> laravel::Result<PendingTranscription> {
        Ok(PendingTranscription::new(Document::from_upload(file).await?))
    }
}

/// Audio to transcribe. Await it, or call [`generate`](PendingTranscription::generate).
#[derive(Debug, Clone)]
#[must_use = "audio is transcribed only when awaited"]
pub struct PendingTranscription {
    audio: Attachment,
    language: Option<String>,
    diarize: bool,
    provider: Option<Provider>,
    model: Option<String>,
    timeout: Option<Duration>,
}

impl PendingTranscription {
    fn new(audio: Attachment) -> Self {
        Self {
            audio,
            language: None,
            diarize: false,
            provider: None,
            model: None,
            timeout: None,
        }
    }

    /// The language the audio is in, in ISO-639-1, such as `en`, which helps accuracy. Unset, the
    /// provider detects it. Mistral can't take it with [`diarize`](Self::diarize), so it's
    /// dropped then.
    pub fn language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Split the transcript into [segments](TranscriptionResponse::segments) labelled with who
    /// spoke. OpenAI diarizes with `gpt-4o-transcribe-diarize`, which is used unless a model is
    /// chosen.
    pub fn diarize(mut self) -> Self {
        self.diarize = true;
        self
    }

    /// Use another provider than `AI_TRANSCRIPTION_PROVIDER`'s.
    pub fn provider(mut self, provider: Provider) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Use another model than the provider's default, or `AI_TRANSCRIPTION_MODEL`.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    pub async fn generate(self) -> laravel::Result<TranscriptionResponse> {
        let run = self.into_run()?;
        let ai = laravel::resolve::<Ai>().await?;

        GeneratingTranscription {
            invocation: run.invocation,
            provider: run.provider,
            model: run.model.clone(),
            language: run.language.clone(),
            diarize: run.diarize,
        }
        .dispatch()
        .await?;

        let response = match ai.is_fake() {
            true => ai.transcribe(&run)?,
            false => gateway::transcribe(&run).await?,
        };

        TranscriptionGenerated {
            invocation: run.invocation,
            response: response.clone(),
        }
        .dispatch()
        .await?;

        Ok(response)
    }

    fn into_run(self) -> laravel::Result<TranscriptionRun> {
        let config = laravel::config();
        let transcription = config.section::<TranscriptionConfig>();
        let provider = match self.provider {
            Some(provider) => provider,
            None => transcription.provider.parse()?,
        };

        if !transcribes(provider) {
            return Err(Error::UnsupportedTranscription(provider).into());
        }

        // The configured model belongs to the configured provider.
        let configured_model = transcription.model.clone().filter(|_| {
            self.provider
                .is_none_or(|chosen| transcription.provider.parse().ok() == Some(chosen))
        });
        let model = self
            .model
            .or(configured_model)
            .unwrap_or_else(|| default_model(provider, self.diarize));

        Ok(TranscriptionRun {
            invocation: next_invocation(),
            model: openai_model(provider, model, self.diarize)?,
            provider,
            audio: self.audio,
            language: self.language,
            diarize: self.diarize,
            timeout: self
                .timeout
                .map(ExactDuration::from)
                .unwrap_or(config.section::<AiConfig>().timeout),
        })
    }
}

impl IntoFuture for PendingTranscription {
    type Output = laravel::Result<TranscriptionResponse>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.generate())
    }
}

/// The text of the audio. Displays as its text.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TranscriptionResponse {
    pub text: String,
    /// Who said what, and when, in order. Empty unless the transcription was
    /// [diarized](PendingTranscription::diarize).
    pub segments: Vec<TranscriptionSegment>,
    /// The language the audio is in, as the provider detected or was told it, such as `en`.
    pub language: Option<String>,
    /// Tokens, for the providers that bill transcription by them.
    pub usage: Usage,
    /// How long the audio is, or for OpenAI's `whisper-1`, the seconds billed.
    pub audio_seconds: Option<f64>,
    pub provider: Provider,
    pub model: String,
}

impl fmt::Display for TranscriptionResponse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text)
    }
}

/// A stretch of a diarized transcript said by one speaker.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TranscriptionSegment {
    /// The provider's label for the speaker, such as `A` (OpenAI) or `speaker_0` (Mistral and
    /// ElevenLabs).
    pub speaker: String,
    pub text: String,
    /// When the segment starts, in seconds from the start of the audio.
    pub start: f64,
    pub end: f64,
}

/// Everything a gateway needs to transcribe audio.
#[derive(Debug, Clone)]
pub(crate) struct TranscriptionRun {
    pub invocation: u64,
    pub audio: Attachment,
    pub provider: Provider,
    pub model: String,
    pub language: Option<String>,
    pub diarize: bool,
    pub timeout: ExactDuration,
}

/// Audio, read and ready to upload.
pub(crate) struct Audio {
    pub bytes: Vec<u8>,
    pub filename: String,
    pub mime: Option<String>,
}

impl TranscriptionRun {
    pub async fn audio(&self) -> laravel::Result<Audio> {
        let file = self.audio.load().await?;
        let filename = filename(&file);
        let mime = file.mime().map(str::to_owned);

        let Data::Inline(bytes) = file.data else {
            return Err(Error::UnsupportedAttachment {
                provider: self.provider,
                attachment: "audio that isn't uploaded with the request",
            }
            .into());
        };

        if bytes.is_empty() {
            return Err(Error::EmptyAudio.into());
        }

        Ok(Audio { bytes, filename, mime })
    }
}

/// The file's name, or one whose extension matches its type, since OpenAI tells the format by
/// the extension.
fn filename(file: &File) -> String {
    if let Some(name) = &file.name {
        return name.clone();
    }

    let extension = match file.mime() {
        Some("audio/webm") => "webm",
        Some("audio/ogg" | "audio/ogg; codecs=opus") => "ogg",
        Some("audio/wav" | "audio/x-wav") => "wav",
        Some("audio/mp4" | "audio/m4a" | "audio/x-m4a") => "m4a",
        Some("audio/flac" | "audio/x-flac") => "flac",
        Some("audio/mpga") => "mpga",
        _ => "mp3",
    };

    format!("audio.{extension}")
}

fn transcribes(provider: Provider) -> bool {
    matches!(provider, Provider::OpenAi | Provider::Mistral | Provider::ElevenLabs)
}

/// laravel/ai's defaults. OpenAI's `gpt-transcribe` can't diarize, so diarizing uses its
/// diarizing model.
fn default_model(provider: Provider, diarize: bool) -> String {
    match provider {
        Provider::Mistral => "voxtral-mini-transcribe-3-0".to_owned(),
        Provider::ElevenLabs => laravel::config().section::<ElevenLabsConfig>().model.clone(),
        _ if diarize => "gpt-4o-transcribe-diarize".to_owned(),
        _ => "gpt-transcribe".to_owned(),
    }
}

/// Only OpenAI's `-diarize` models label speakers. Without diarizing, such a model is swapped
/// for its plain one, as laravel/ai does, so a configured diarizing model serves both.
fn openai_model(provider: Provider, model: String, diarize: bool) -> laravel::Result<String> {
    if provider != Provider::OpenAi {
        return Ok(model);
    }

    match (diarize, model.contains("diarize")) {
        (true, false) => Err(Error::UnsupportedDiarization { provider, model }.into()),
        (false, true) => Ok(model.replace("-diarize", "")),
        _ => Ok(model),
    }
}
