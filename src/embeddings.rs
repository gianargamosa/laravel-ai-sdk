use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::time::Duration;

use laravel::time::ExactDuration;
use serde::Serialize;

use crate::config::{AiConfig, EmbeddingsConfig};
use crate::gateway::Gateway;
use crate::{Ai, Error, Provider};

/// Turn `inputs` into embeddings: vectors whose closeness reflects how close the texts are in
/// meaning, for storing in a vector column and searching with `similar_to`.
///
/// ```no_run
/// # async fn example() -> laravel::Result<()> {
/// let response = ai::embeddings(["Refunds take 5 days.", "We ship worldwide."])
///     .dimensions(1536)
///     .await?;
///
/// assert_eq!(response.embeddings.len(), 2);
/// # Ok(()) }
/// ```
///
/// `AI_EMBEDDINGS_PROVIDER` picks the provider, OpenAI unless set. OpenAI, Azure OpenAI, Gemini,
/// Mistral, Ollama, and OpenRouter make embeddings.
pub fn embeddings<I>(inputs: I) -> PendingEmbeddings
where
    I: IntoIterator,
    I::Item: Into<String>,
{
    PendingEmbeddings {
        inputs: inputs.into_iter().map(Into::into).collect(),
        provider: None,
        model: None,
        dimensions: None,
        timeout: None,
    }
}

/// Embeddings to generate. Await it, or call [`generate`](PendingEmbeddings::generate).
#[derive(Debug, Clone)]
#[must_use = "embeddings are generated only when awaited"]
pub struct PendingEmbeddings {
    inputs: Vec<String>,
    provider: Option<Provider>,
    model: Option<String>,
    dimensions: Option<u32>,
    timeout: Option<Duration>,
}

impl PendingEmbeddings {
    /// Use another provider than `AI_EMBEDDINGS_PROVIDER`'s.
    pub fn provider(mut self, provider: Provider) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Use another model than the provider's default, or `AI_EMBEDDINGS_MODEL`.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// How long each vector is, which must match the column it's stored in. Unset, the model
    /// decides, unless `AI_EMBEDDINGS_DIMENSIONS` is set. Mistral's models have a fixed size.
    pub fn dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    pub async fn generate(self) -> laravel::Result<EmbeddingsResponse> {
        if self.inputs.is_empty() {
            return Err(Error::InvalidEmbeddingsInput("there's nothing to embed".into()).into());
        }

        if let Some(index) = self.inputs.iter().position(|input| input.trim().is_empty()) {
            return Err(Error::InvalidEmbeddingsInput(format!("input {index} is blank")).into());
        }

        let run = self.into_run()?;
        let ai = laravel::resolve::<Ai>().await?;

        if ai.is_fake() {
            return Ok(ai.embed(&run));
        }

        Gateway::embed(&run).await
    }

    fn into_run(self) -> laravel::Result<EmbeddingsRun> {
        let config = laravel::config();
        let embeddings = config.section::<EmbeddingsConfig>();
        let provider = match self.provider {
            Some(provider) => provider,
            None => embeddings.provider.parse()?,
        };

        if !generates_embeddings(provider) {
            return Err(Error::UnsupportedEmbeddings(provider).into());
        }

        // The configured model belongs to the configured provider.
        let configured_model = embeddings.model.clone().filter(|_| {
            self.provider
                .is_none_or(|chosen| embeddings.provider.parse().ok() == Some(chosen))
        });

        Ok(EmbeddingsRun {
            model: self
                .model
                .or(configured_model)
                .unwrap_or_else(|| default_model(provider).to_owned()),
            provider,
            inputs: self.inputs,
            dimensions: self.dimensions.or(embeddings.dimensions),
            timeout: self
                .timeout
                .map(ExactDuration::from)
                .unwrap_or(config.section::<AiConfig>().timeout),
        })
    }
}

impl IntoFuture for PendingEmbeddings {
    type Output = laravel::Result<EmbeddingsResponse>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.generate())
    }
}

/// The embeddings, one per input and in the same order.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EmbeddingsResponse {
    pub embeddings: Vec<Vec<f32>>,
    /// The tokens the inputs took, which the provider bills.
    pub tokens: u64,
    pub provider: Provider,
    pub model: String,
}

impl EmbeddingsResponse {
    /// The first input's embedding, for when there's only one.
    pub fn first(&self) -> &[f32] {
        self.embeddings.first().map_or(&[], Vec::as_slice)
    }

    pub fn len(&self) -> usize {
        self.embeddings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.embeddings.is_empty()
    }
}

impl IntoIterator for EmbeddingsResponse {
    type Item = Vec<f32>;
    type IntoIter = std::vec::IntoIter<Vec<f32>>;

    fn into_iter(self) -> Self::IntoIter {
        self.embeddings.into_iter()
    }
}

/// Everything a gateway needs to make embeddings.
#[derive(Debug, Clone)]
pub(crate) struct EmbeddingsRun {
    pub inputs: Vec<String>,
    pub provider: Provider,
    pub model: String,
    pub dimensions: Option<u32>,
    pub timeout: ExactDuration,
}

fn generates_embeddings(provider: Provider) -> bool {
    matches!(
        provider,
        Provider::OpenAi
            | Provider::AzureOpenAi
            | Provider::Gemini
            | Provider::Mistral
            | Provider::Ollama
            | Provider::OpenRouter
    )
}

/// laravel/ai's defaults. Azure takes a deployment's name, so set `AI_EMBEDDINGS_MODEL` to yours.
pub(crate) fn default_model(provider: Provider) -> &'static str {
    match provider {
        Provider::Gemini => "gemini-embedding-001",
        Provider::Mistral => "mistral-embed",
        Provider::Ollama => "nomic-embed-text",
        Provider::OpenRouter => "google/gemini-embedding-001",
        _ => "text-embedding-3-small",
    }
}

/// How long the default model's vectors are when no dimensions are asked for.
pub(crate) fn default_dimensions(provider: Provider) -> u32 {
    match provider {
        Provider::Gemini => 3072,
        Provider::Mistral => 1024,
        Provider::Ollama => 768,
        _ => 1536,
    }
}
