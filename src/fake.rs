use std::any::type_name;
use std::collections::VecDeque;
use std::fmt;
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::agent::Run;
use crate::embeddings::{self, EmbeddingsRun};
use crate::transcription::TranscriptionRun;
use crate::{
    Agent, AgentResponse, Attachment, EmbeddingsResponse, Error, Message, Provider, TranscriptionResponse,
    TranscriptionSegment, Usage,
};

type Responder = Box<dyn Fn(&Prompted) -> String + Send + Sync>;
type Embedder = Box<dyn Fn(&str) -> Vec<f32> + Send + Sync>;
type Transcriber = Box<dyn Fn(&Transcribed) -> String + Send + Sync>;

/// The AI service. [`AiServiceProvider`](crate::AiServiceProvider) registers a live one, and
/// tests swap in [`Ai::fake`] so prompts never reach a provider:
///
/// ```ignore
/// let ai = app.swap(Ai::fake().respond("Your order ships today."));
///
/// app.post("/support").form([("question", "Where is my order?")]).await.assert_ok();
///
/// ai.assert_prompted(|prompt| prompt.is::<SupportAgent>() && prompt.prompt.contains("order"));
/// ```
#[derive(Default)]
pub struct Ai {
    fake: Option<Fake>,
}

#[derive(Default)]
struct Fake {
    responses: Mutex<VecDeque<String>>,
    responder: Option<Responder>,
    prompts: Mutex<Vec<Prompted>>,
    embedder: Option<Embedder>,
    embedded: Mutex<Vec<Embedded>>,
    transcripts: Mutex<VecDeque<String>>,
    transcriber: Option<Transcriber>,
    transcribed: Mutex<Vec<Transcribed>>,
    prevent_stray_transcriptions: bool,
}

/// A [transcription](crate::Transcription) a faked [`Ai`] made.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcribed {
    /// The audio, which the fake doesn't read.
    pub audio: Attachment,
    pub language: Option<String>,
    pub diarize: bool,
    pub provider: Provider,
    pub model: String,
}

impl Transcribed {
    pub fn is_diarized(&self) -> bool {
        self.diarize
    }
}

/// [Embeddings](crate::embeddings) a faked [`Ai`] made.
#[derive(Debug, Clone, PartialEq)]
pub struct Embedded {
    pub inputs: Vec<String>,
    pub provider: Provider,
    pub model: String,
    pub dimensions: Option<u32>,
}

/// A prompt a faked [`Ai`] received.
#[derive(Debug, Clone, PartialEq)]
pub struct Prompted {
    /// The agent's type name, such as `app::agents::SupportAgent`.
    pub agent: &'static str,
    pub instructions: String,
    pub messages: Vec<Message>,
    pub prompt: String,
    /// The images and documents sent with the prompt.
    pub attachments: Vec<Attachment>,
    pub provider: Provider,
    pub model: String,
    /// The names of the agent's tools.
    pub tools: Vec<String>,
    /// The JSON schema a [structured](crate::Prompt::structured) prompt asked for.
    pub schema: Option<serde_json::Value>,
}

impl Prompted {
    /// Whether agent `A` received this prompt.
    pub fn is<A: Agent>(&self) -> bool {
        self.agent == type_name::<A>()
    }
}

impl Ai {
    /// The live service, which sends prompts to providers.
    pub fn new() -> Self {
        Self::default()
    }

    /// A fake that records prompts and replies from [`respond`](Ai::respond) and
    /// [`respond_using`](Ai::respond_using) instead of calling a provider.
    pub fn fake() -> Self {
        Self {
            fake: Some(Fake::default()),
        }
    }

    /// Queue a reply. Prompts take queued replies in order.
    ///
    /// # Panics
    ///
    /// Panics on the live service.
    pub fn respond(self, text: impl Into<String>) -> Self {
        self.expect_fake().responses().push_back(text.into());
        self
    }

    /// Reply to prompts with `responder` once the queued replies run out. Without one, a prompt
    /// that finds the queue empty fails with [`Error::NoFakeResponse`].
    ///
    /// # Panics
    ///
    /// Panics on the live service.
    pub fn respond_using(mut self, responder: impl Fn(&Prompted) -> String + Send + Sync + 'static) -> Self {
        self.expect_fake();
        if let Some(fake) = &mut self.fake {
            fake.responder = Some(Box::new(responder));
        }
        self
    }

    /// Embed each input with `embedder`. Without one, an input's embedding is a unit vector
    /// derived from its text, so equal texts get equal vectors and different texts almost never
    /// do.
    ///
    /// # Panics
    ///
    /// Panics on the live service.
    pub fn embed_using(mut self, embedder: impl Fn(&str) -> Vec<f32> + Send + Sync + 'static) -> Self {
        self.expect_fake();
        if let Some(fake) = &mut self.fake {
            fake.embedder = Some(Box::new(embedder));
        }
        self
    }

    /// Every embeddings request received, oldest first.
    pub fn embedded(&self) -> Vec<Embedded> {
        self.expect_fake().embedded().clone()
    }

    /// Assert that at least one embeddings request matches `predicate`.
    #[track_caller]
    pub fn assert_embedded(&self, predicate: impl Fn(&Embedded) -> bool) {
        let embedded = self.embedded();

        assert!(
            embedded.iter().any(predicate),
            "expected matching embeddings, but none of the {} requests matched: {embedded:#?}",
            embedded.len()
        );
    }

    #[track_caller]
    pub fn assert_nothing_embedded(&self) {
        let embedded = self.embedded();

        assert!(embedded.is_empty(), "expected no embeddings, received: {embedded:#?}");
    }

    /// Queue a transcript. Transcriptions take queued transcripts in order. A diarized one comes
    /// back as a single segment, by `Speaker 1`.
    ///
    /// # Panics
    ///
    /// Panics on the live service.
    pub fn transcript(self, text: impl Into<String>) -> Self {
        self.expect_fake().transcripts().push_back(text.into());
        self
    }

    /// Transcribe with `transcriber` once the queued transcripts run out. Without one, the
    /// transcript is `Fake transcription text.`, unless stray transcriptions are prevented.
    ///
    /// # Panics
    ///
    /// Panics on the live service.
    pub fn transcribe_using(mut self, transcriber: impl Fn(&Transcribed) -> String + Send + Sync + 'static) -> Self {
        self.expect_fake();
        if let Some(fake) = &mut self.fake {
            fake.transcriber = Some(Box::new(transcriber));
        }
        self
    }

    /// Fail a transcription that finds no queued transcript and no
    /// [`transcribe_using`](Ai::transcribe_using), with [`Error::NoFakeTranscription`].
    ///
    /// # Panics
    ///
    /// Panics on the live service.
    pub fn prevent_stray_transcriptions(mut self) -> Self {
        self.expect_fake();
        if let Some(fake) = &mut self.fake {
            fake.prevent_stray_transcriptions = true;
        }
        self
    }

    /// Every transcription made, oldest first.
    pub fn transcriptions(&self) -> Vec<Transcribed> {
        self.expect_fake().transcribed().clone()
    }

    /// Assert that at least one transcription matches `predicate`.
    #[track_caller]
    pub fn assert_transcribed(&self, predicate: impl Fn(&Transcribed) -> bool) {
        let transcribed = self.transcriptions();

        assert!(
            transcribed.iter().any(predicate),
            "expected a matching transcription, but none of the {} matched: {transcribed:#?}",
            transcribed.len()
        );
    }

    /// Assert that no transcription matches `predicate`.
    #[track_caller]
    pub fn assert_not_transcribed(&self, predicate: impl Fn(&Transcribed) -> bool) {
        let matching: Vec<_> = self.transcriptions().into_iter().filter(predicate).collect();

        assert!(
            matching.is_empty(),
            "expected no matching transcription, but found: {matching:#?}"
        );
    }

    #[track_caller]
    pub fn assert_nothing_transcribed(&self) {
        let transcribed = self.transcriptions();

        assert!(
            transcribed.is_empty(),
            "expected no transcriptions, received: {transcribed:#?}"
        );
    }

    pub fn is_fake(&self) -> bool {
        self.fake.is_some()
    }

    /// Every prompt received, oldest first.
    pub fn prompts(&self) -> Vec<Prompted> {
        self.expect_fake().prompts().clone()
    }

    /// Assert that at least one prompt matches `predicate`.
    #[track_caller]
    pub fn assert_prompted(&self, predicate: impl Fn(&Prompted) -> bool) {
        let prompts = self.prompts();

        assert!(
            prompts.iter().any(predicate),
            "expected a matching prompt, but none of the {} prompts matched: {prompts:#?}",
            prompts.len()
        );
    }

    /// Assert that no prompt matches `predicate`.
    #[track_caller]
    pub fn assert_not_prompted(&self, predicate: impl Fn(&Prompted) -> bool) {
        let matching: Vec<_> = self.prompts().into_iter().filter(predicate).collect();

        assert!(
            matching.is_empty(),
            "expected no matching prompt, but found: {matching:#?}"
        );
    }

    #[track_caller]
    pub fn assert_prompted_count(&self, count: usize) {
        let prompts = self.prompts();

        assert_eq!(prompts.len(), count, "expected {count} prompts, received: {prompts:#?}");
    }

    #[track_caller]
    pub fn assert_nothing_prompted(&self) {
        self.assert_prompted_count(0);
    }

    pub(crate) fn respond_to(&self, run: &Run) -> laravel::Result<AgentResponse> {
        let fake = self.expect_fake();
        let prompted = Prompted {
            agent: run.agent_type,
            instructions: run.instructions.clone(),
            messages: run.messages.clone(),
            prompt: run.prompt.clone(),
            attachments: run.attachments.clone(),
            provider: run.provider,
            model: run.model.clone(),
            tools: run.tools.names(),
            schema: run.schema.clone(),
        };

        let queued = fake.responses().pop_front();
        let text = queued
            .or_else(|| fake.responder.as_ref().map(|responder| responder(&prompted)))
            .ok_or_else(|| Error::NoFakeResponse(run.prompt.clone()));

        fake.prompts().push(prompted);

        Ok(AgentResponse {
            text: text?,
            ..AgentResponse::new(run.provider, run.model.clone())
        })
    }

    pub(crate) fn embed(&self, run: &EmbeddingsRun) -> EmbeddingsResponse {
        let fake = self.expect_fake();
        let dimensions = run
            .dimensions
            .unwrap_or_else(|| embeddings::default_dimensions(run.provider));

        fake.embedded().push(Embedded {
            inputs: run.inputs.clone(),
            provider: run.provider,
            model: run.model.clone(),
            dimensions: run.dimensions,
        });

        EmbeddingsResponse {
            embeddings: run
                .inputs
                .iter()
                .map(|input| match &fake.embedder {
                    Some(embedder) => embedder(input),
                    None => fake_embedding(input, dimensions),
                })
                .collect(),
            tokens: run
                .inputs
                .iter()
                .map(|input| input.split_whitespace().count() as u64)
                .sum(),
            provider: run.provider,
            model: run.model.clone(),
        }
    }

    pub(crate) fn transcribe(&self, run: &TranscriptionRun) -> laravel::Result<TranscriptionResponse> {
        let fake = self.expect_fake();
        let transcribed = Transcribed {
            audio: run.audio.clone(),
            language: run.language.clone(),
            diarize: run.diarize,
            provider: run.provider,
            model: run.model.clone(),
        };

        let queued = fake.transcripts().pop_front();
        let text = queued
            .or_else(|| fake.transcriber.as_ref().map(|transcriber| transcriber(&transcribed)))
            .or_else(|| (!fake.prevent_stray_transcriptions).then(|| "Fake transcription text.".to_owned()))
            .ok_or(Error::NoFakeTranscription);

        fake.transcribed().push(transcribed);
        let text = text?;

        Ok(TranscriptionResponse {
            segments: match run.diarize {
                true => vec![TranscriptionSegment {
                    speaker: "Speaker 1".to_owned(),
                    text: text.clone(),
                    start: 0.0,
                    end: 1.0,
                }],
                false => Vec::new(),
            },
            text,
            language: run.language.clone(),
            usage: Usage::default(),
            audio_seconds: None,
            provider: run.provider,
            model: run.model.clone(),
        })
    }

    #[track_caller]
    fn expect_fake(&self) -> &Fake {
        self.fake
            .as_ref()
            .expect("the AI service isn't faked; swap in `Ai::fake()` first")
    }
}

impl Fake {
    fn responses(&self) -> MutexGuard<'_, VecDeque<String>> {
        self.responses.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn prompts(&self) -> MutexGuard<'_, Vec<Prompted>> {
        self.prompts.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn embedded(&self) -> MutexGuard<'_, Vec<Embedded>> {
        self.embedded.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn transcripts(&self) -> MutexGuard<'_, VecDeque<String>> {
        self.transcripts.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn transcribed(&self) -> MutexGuard<'_, Vec<Transcribed>> {
        self.transcribed.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A unit vector from a pseudo-random sequence seeded by `text`'s FNV-1a hash.
fn fake_embedding(text: &str, dimensions: u32) -> Vec<f32> {
    let mut state = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    });
    let vector: Vec<f32> = (0..dimensions)
        .map(|_| {
            // xorshift64*
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40;
            (bits as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect();
    let length = vector
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt()
        .max(f32::EPSILON);

    vector.into_iter().map(|value| value / length).collect()
}

impl fmt::Debug for Ai {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = formatter.debug_struct("Ai");

        match &self.fake {
            Some(fake) => debug
                .field("queued_responses", &fake.responses().len())
                .field("prompts", &fake.prompts().len()),
            None => debug.field("fake", &false),
        }
        .finish()
    }
}
