use std::any::type_name;
use std::collections::VecDeque;
use std::fmt;
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::agent::Run;
use crate::embeddings::{self, EmbeddingsRun};
use crate::images::ImageRun;
use crate::{
    Agent, AgentResponse, Attachment, EmbeddingsResponse, Error, ImageQuality, ImageResponse, Message, Provider, Usage,
};

type Responder = Box<dyn Fn(&Prompted) -> String + Send + Sync>;
type Embedder = Box<dyn Fn(&str) -> Vec<f32> + Send + Sync>;
type Imager = Box<dyn Fn(&ImagePrompted) -> Vec<u8> + Send + Sync>;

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
    images: Mutex<VecDeque<Vec<u8>>>,
    imager: Option<Imager>,
    prevent_stray_images: bool,
    imaged: Mutex<Vec<ImagePrompted>>,
}

/// An [image](crate::image) a faked [`Ai`] generated.
#[derive(Debug, Clone, PartialEq)]
pub struct ImagePrompted {
    pub prompt: String,
    /// The reference images.
    pub attachments: Vec<Attachment>,
    /// The aspect ratio or size asked for, such as `3:2`.
    pub size: Option<String>,
    pub quality: Option<ImageQuality>,
    pub provider: Provider,
    pub model: String,
}

impl ImagePrompted {
    pub fn contains(&self, text: &str) -> bool {
        self.prompt.contains(text)
    }

    pub fn is_square(&self) -> bool {
        self.size.as_deref() == Some("1:1")
    }

    pub fn is_portrait(&self) -> bool {
        self.size.as_deref() == Some("2:3")
    }

    pub fn is_landscape(&self) -> bool {
        self.size.as_deref() == Some("3:2")
    }
}

/// What a faked image holds when no image was queued: a placeholder, as in laravel/ai.
const FAKE_IMAGE: &[u8] = b"fake-image-content";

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

    /// Queue an image's contents. Images take queued contents in order, then come from
    /// [`image_using`](Ai::image_using), or are a placeholder.
    ///
    /// # Panics
    ///
    /// Panics on the live service.
    pub fn image(self, bytes: impl Into<Vec<u8>>) -> Self {
        self.expect_fake().images().push_back(bytes.into());
        self
    }

    /// Make each image's contents with `imager` once the queued images run out.
    ///
    /// # Panics
    ///
    /// Panics on the live service.
    pub fn image_using(mut self, imager: impl Fn(&ImagePrompted) -> Vec<u8> + Send + Sync + 'static) -> Self {
        self.expect_fake();
        if let Some(fake) = &mut self.fake {
            fake.imager = Some(Box::new(imager));
        }
        self
    }

    /// Fail an image with [`Error::NoFakeImage`] when there's no queued image or
    /// [`image_using`](Ai::image_using), instead of making a placeholder.
    ///
    /// # Panics
    ///
    /// Panics on the live service.
    pub fn prevent_stray_images(mut self) -> Self {
        self.expect_fake();
        if let Some(fake) = &mut self.fake {
            fake.prevent_stray_images = true;
        }
        self
    }

    /// Every image generated, oldest first.
    pub fn images(&self) -> Vec<ImagePrompted> {
        self.expect_fake().imaged().clone()
    }

    /// Assert that at least one image generated matches `predicate`.
    #[track_caller]
    pub fn assert_image_generated(&self, predicate: impl Fn(&ImagePrompted) -> bool) {
        let images = self.images();

        assert!(
            images.iter().any(predicate),
            "expected a matching image, but none of the {} images matched: {images:#?}",
            images.len()
        );
    }

    /// Assert that no image generated matches `predicate`.
    #[track_caller]
    pub fn assert_image_not_generated(&self, predicate: impl Fn(&ImagePrompted) -> bool) {
        let matching: Vec<_> = self.images().into_iter().filter(predicate).collect();

        assert!(
            matching.is_empty(),
            "expected no matching image, but found: {matching:#?}"
        );
    }

    #[track_caller]
    pub fn assert_no_images_generated(&self) {
        let images = self.images();

        assert!(images.is_empty(), "expected no images, generated: {images:#?}");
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

    pub(crate) fn generate_image(&self, run: &ImageRun) -> laravel::Result<ImageResponse> {
        let fake = self.expect_fake();
        let prompted = ImagePrompted {
            prompt: run.prompt.clone(),
            attachments: run.attachments.clone(),
            size: run.size.clone(),
            quality: run.quality,
            provider: run.provider,
            model: run.model.clone(),
        };

        let queued = fake.images().pop_front();
        let bytes = queued
            .or_else(|| fake.imager.as_ref().map(|imager| imager(&prompted)))
            .or_else(|| (!fake.prevent_stray_images).then(|| FAKE_IMAGE.to_vec()))
            .ok_or_else(|| Error::NoFakeImage(run.prompt.clone()));

        fake.imaged().push(prompted);

        Ok(ImageResponse {
            bytes: bytes?,
            mime_type: "image/png".to_owned(),
            usage: Usage::default(),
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

    fn images(&self) -> MutexGuard<'_, VecDeque<Vec<u8>>> {
        self.images.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn imaged(&self) -> MutexGuard<'_, Vec<ImagePrompted>> {
        self.imaged.lock().unwrap_or_else(PoisonError::into_inner)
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
