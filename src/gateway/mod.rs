//! The requests each provider expects, and how its replies map onto this crate's types.
//!
//! A transcript is the conversation in the provider's own JSON. Replies are appended to it
//! verbatim, so blocks this crate doesn't model, such as Claude's thinking or OpenAI's reasoning
//! items, go back to the provider unchanged when the model calls a tool.

mod anthropic;
mod chat;
mod gemini;
mod openai;
mod transcription;

use laravel::http::client::{self, PendingRequest};
use serde_json::Value;

use crate::agent::Run;
use crate::config::{
    AnthropicConfig, AzureOpenAiConfig, DeepSeekConfig, ElevenLabsConfig, GeminiConfig, GroqConfig, MistralConfig,
    OllamaConfig, OpenAiConfig, OpenRouterConfig, XaiConfig,
};
use crate::embeddings::EmbeddingsRun;
use crate::files::File;
use crate::stream::Events;
use crate::{
    Attachment, Citation, EmbeddingsResponse, Error, FinishReason, Message, Provider, ProviderTool, Role, ToolCall,
    ToolResult, Usage,
};

pub(crate) use anthropic::Anthropic;
pub(crate) use chat::Chat;
pub(crate) use gemini::Gemini;
pub(crate) use openai::Responses;
pub(crate) use transcription::transcribe;

/// One request and the model's reply to it.
#[derive(Debug)]
pub(crate) struct Step {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: FinishReason,
    pub usage: Usage,
    pub model: String,
    /// The reply in the provider's JSON, to append to the transcript.
    pub replay: Vec<Value>,
    pub citations: Vec<Citation>,
    /// The provider paused a long turn of its own tools; sending the transcript back resumes it.
    pub paused: bool,
}

/// A message in the conversation, with its attachments read.
pub(crate) struct Turn {
    pub role: Role,
    pub text: String,
    pub files: Vec<File>,
}

impl Turn {
    /// The conversation so far, without empty messages, then the prompt.
    pub async fn load(messages: &[Message], prompt: &str, attachments: &[Attachment]) -> laravel::Result<Vec<Self>> {
        let mut turns = Vec::with_capacity(messages.len() + 1);
        let messages = messages
            .iter()
            .filter(|message| !message.content.trim().is_empty() || !message.attachments.is_empty())
            .map(|message| (message.role, message.content.as_str(), message.attachments.as_slice()));

        for (role, text, attachments) in messages.chain([(Role::User, prompt, attachments)]) {
            let mut files = Vec::with_capacity(attachments.len());

            if role == Role::User {
                for attachment in attachments {
                    files.push(attachment.load().await?);
                }
            }

            turns.push(Self {
                role,
                text: text.to_owned(),
                files,
            });
        }

        Ok(turns)
    }
}

fn supports(provider: Provider, tool: &ProviderTool) -> bool {
    matches!(
        (provider, tool),
        (
            Provider::Anthropic,
            ProviderTool::WebSearch(_) | ProviderTool::WebFetch(_)
        ) | (
            Provider::OpenAi,
            ProviderTool::WebSearch(_) | ProviderTool::FileSearch(_)
        ) | (Provider::Gemini, _)
            | (Provider::Xai, ProviderTool::WebSearch(_))
            | (Provider::AzureOpenAi, ProviderTool::FileSearch(_))
    )
}

/// The provider's key, or the error that names the variable to set.
fn key(provider: Provider, key: &Option<String>, variable: &'static str) -> laravel::Result<String> {
    key.clone()
        .filter(|key| !key.is_empty())
        .ok_or_else(|| Error::MissingKey { provider, variable }.into())
}

/// Add the agent's sampling options to `target`, under each provider's names for them.
fn sampling(target: &mut Value, run: &Run, top_p: &str) {
    if let Some(temperature) = run.temperature {
        target["temperature"] = serde_json::json!(temperature);
    }

    if let Some(value) = run.top_p {
        target[top_p] = serde_json::json!(value);
    }
}

/// Add the agent's provider options to the body, replacing fields of the same name.
fn provider_options(body: &mut Value, run: &Run) {
    if let (Some(options), Value::Object(body)) = (run.provider_options(), body) {
        body.extend(options.clone());
    }
}

/// A turn's text as a content part, for providers that take a list of parts. A turn with files
/// may have no text.
fn text_part(text: &str) -> Vec<Value> {
    match text.is_empty() {
        true => Vec::new(),
        false => vec![serde_json::json!({ "type": "text", "text": text })],
    }
}

pub(crate) enum Gateway {
    Anthropic(Anthropic),
    Gemini(Gemini),
    /// OpenAI, xAI, and Azure.
    Responses(Responses),
    /// DeepSeek, Groq, Mistral, Ollama, and OpenRouter.
    Chat(Chat),
}

impl Gateway {
    pub fn new(run: &Run) -> laravel::Result<Self> {
        if let Some(tool) = run
            .tools
            .provider_tools()
            .iter()
            .find(|tool| !supports(run.provider, tool))
        {
            return Err(Error::UnsupportedTool {
                provider: run.provider,
                tool: tool.name(),
            }
            .into());
        }

        Self::for_provider(run.provider)
    }

    fn for_provider(provider: Provider) -> laravel::Result<Self> {
        let config = laravel::config();

        Ok(match provider {
            Provider::Anthropic => Self::Anthropic(Anthropic::new(config.section::<AnthropicConfig>())?),
            Provider::Gemini => Self::Gemini(Gemini::new(config.section::<GeminiConfig>())?),
            Provider::OpenAi => Self::Responses(Responses::openai(config.section::<OpenAiConfig>())?),
            Provider::Xai => Self::Responses(Responses::xai(config.section::<XaiConfig>())?),
            Provider::AzureOpenAi => Self::Responses(Responses::azure(config.section::<AzureOpenAiConfig>())?),
            Provider::DeepSeek => Self::Chat(Chat::deepseek(config.section::<DeepSeekConfig>())?),
            Provider::Groq => Self::Chat(Chat::groq(config.section::<GroqConfig>())?),
            Provider::Mistral => Self::Chat(Chat::mistral(config.section::<MistralConfig>())?),
            Provider::OpenRouter => Self::Chat(Chat::openrouter(config.section::<OpenRouterConfig>())?),
            Provider::Ollama => Self::Chat(Chat::ollama(config.section::<OllamaConfig>())),
            Provider::ElevenLabs => return Err(Error::UnsupportedPrompts(provider).into()),
        })
    }

    /// Whether `provider` is set up, with its API key, so prompts can fail over to it. Ollama
    /// needs no key, so it always is.
    pub fn is_configured(provider: Provider) -> bool {
        Self::for_provider(provider).is_ok()
    }

    /// The model a provider uses when neither the agent nor the prompt chooses one.
    pub fn default_model(provider: Provider) -> String {
        let config = laravel::config();

        match provider {
            Provider::Anthropic => config.section::<AnthropicConfig>().model.clone(),
            Provider::OpenAi => config.section::<OpenAiConfig>().model.clone(),
            Provider::Gemini => config.section::<GeminiConfig>().model.clone(),
            Provider::DeepSeek => config.section::<DeepSeekConfig>().model.clone(),
            Provider::AzureOpenAi => config.section::<AzureOpenAiConfig>().model.clone(),
            Provider::Groq => config.section::<GroqConfig>().model.clone(),
            Provider::Mistral => config.section::<MistralConfig>().model.clone(),
            Provider::Ollama => config.section::<OllamaConfig>().model.clone(),
            Provider::OpenRouter => config.section::<OpenRouterConfig>().model.clone(),
            Provider::Xai => config.section::<XaiConfig>().model.clone(),
            Provider::ElevenLabs => config.section::<ElevenLabsConfig>().model.clone(),
        }
    }

    /// Make embeddings with `run`'s provider, which [`EmbeddingsRun`] has checked makes them.
    pub async fn embed(run: &EmbeddingsRun) -> laravel::Result<EmbeddingsResponse> {
        match Self::for_provider(run.provider)? {
            Self::Gemini(gateway) => gateway.embed(run).await,
            Self::Responses(gateway) => gateway.embed(run).await,
            Self::Chat(gateway) => gateway.embed(run).await,
            Self::Anthropic(_) => Err(Error::UnsupportedEmbeddings(run.provider).into()),
        }
    }

    pub fn transcript(&self, turns: &[Turn]) -> laravel::Result<Vec<Value>> {
        match self {
            Self::Anthropic(_) => Ok(anthropic::transcript(turns)),
            Self::Gemini(_) => Ok(gemini::transcript(turns)),
            Self::Responses(gateway) => openai::transcript(gateway.provider(), turns),
            Self::Chat(gateway) => chat::transcript(gateway.provider(), turns),
        }
    }

    pub async fn send(&self, run: &Run, transcript: &[Value]) -> laravel::Result<Step> {
        match self {
            Self::Anthropic(gateway) => gateway.send(run, transcript).await,
            Self::Gemini(gateway) => gateway.send(run, transcript).await,
            Self::Responses(gateway) => gateway.send(run, transcript).await,
            Self::Chat(gateway) => gateway.send(run, transcript).await,
        }
    }

    pub async fn stream(&self, run: &Run, transcript: &[Value], events: &Events) -> laravel::Result<Step> {
        match self {
            Self::Anthropic(gateway) => gateway.stream(run, transcript, events).await,
            Self::Gemini(gateway) => gateway.stream(run, transcript, events).await,
            Self::Responses(gateway) => gateway.stream(run, transcript, events).await,
            Self::Chat(gateway) => gateway.stream(run, transcript, events).await,
        }
    }

    pub fn record(&self, transcript: &mut Vec<Value>, step: &Step, results: &[ToolResult]) {
        transcript.extend(step.replay.iter().cloned());

        if results.is_empty() {
            return;
        }

        match self {
            Self::Anthropic(_) => transcript.push(anthropic::tool_results(results)),
            Self::Gemini(_) => transcript.extend(results.iter().map(gemini::tool_result)),
            Self::Responses(_) => transcript.extend(results.iter().map(openai::tool_result)),
            Self::Chat(_) => transcript.extend(results.iter().map(chat::tool_result)),
        }
    }
}

/// Make embeddings through an OpenAI-style `/embeddings` endpoint, with `request` already
/// pointing there and carrying the key. Mistral rejects `dimensions`.
async fn openai_embeddings(
    provider: Provider,
    request: PendingRequest,
    run: &EmbeddingsRun,
) -> laravel::Result<EmbeddingsResponse> {
    let mut body = serde_json::json!({ "model": run.model, "input": run.inputs });

    if let Some(dimensions) = run.dimensions.filter(|_| provider != Provider::Mistral) {
        body["dimensions"] = serde_json::json!(dimensions);
    }

    let response = send(provider, request.timeout(run.timeout).json(body)).await?;
    let mut data: Vec<&Value> = response["data"].as_array().into_iter().flatten().collect();
    data.sort_by_key(|item| item["index"].as_u64());

    complete(
        EmbeddingsResponse {
            embeddings: data
                .into_iter()
                .map(|item| vector(provider, &item["embedding"]))
                .collect::<laravel::Result<_>>()?,
            tokens: tokens(&response["usage"]["prompt_tokens"]).max(tokens(&response["usage"]["total_tokens"])),
            provider,
            model: response["model"].as_str().unwrap_or(&run.model).to_owned(),
        },
        run,
    )
}

/// A JSON array of numbers as a vector.
fn vector(provider: Provider, value: &Value) -> laravel::Result<Vec<f32>> {
    value
        .as_array()
        .ok_or_else(|| unexpected(provider, "an embedding isn't a list of numbers"))?
        .iter()
        .map(|number| {
            number
                .as_f64()
                .map(|number| number as f32)
                .ok_or_else(|| unexpected(provider, "an embedding isn't a list of numbers"))
        })
        .collect()
}

/// The response, if it has an embedding for every input.
fn complete(response: EmbeddingsResponse, run: &EmbeddingsRun) -> laravel::Result<EmbeddingsResponse> {
    match response.embeddings.len() == run.inputs.len() {
        true => Ok(response),
        false => Err(unexpected(
            run.provider,
            format!(
                "{} embeddings came back for {} inputs",
                response.embeddings.len(),
                run.inputs.len()
            ),
        )),
    }
}

/// Send a request and return its JSON body, or the provider's error.
async fn send(provider: Provider, request: PendingRequest) -> laravel::Result<Value> {
    let response = request.send().await?;

    if !response.successful() {
        return Err(api_error(provider, Some(response.status().as_u16()), &response.text()));
    }

    response.json::<Value>().map_err(|error| unexpected(provider, error))
}

/// Send a streaming request and return its server-sent events, or the provider's error.
async fn stream(
    provider: Provider,
    request: PendingRequest,
) -> laravel::Result<impl laravel::stream::Stream<Item = Result<client::ServerSentEvent, client::Error>> + Unpin> {
    let response = request.stream().await?;

    if !response.successful() {
        let status = response.status().as_u16();
        let body = response.into_response().await?;

        return Err(api_error(provider, Some(status), &body.text()));
    }

    Ok(response.events())
}

/// Read an error body. Every provider sends `{"error": {.., "message": ..}}`, naming the kind of
/// error in `type` (Anthropic, OpenAI, DeepSeek), `status` (Gemini), or `code`.
fn api_error(provider: Provider, status: Option<u16>, body: &str) -> laravel::Error {
    let body_json: Value = serde_json::from_str(body).unwrap_or_default();

    error_from(provider, status, &body_json["error"], body)
}

fn error_from(provider: Provider, status: Option<u16>, error: &Value, fallback: &str) -> laravel::Error {
    let text = |key: &str| match &error[key] {
        Value::String(text) if !text.is_empty() => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    };

    Error::Api {
        provider,
        status,
        kind: ["type", "status", "code"]
            .into_iter()
            .find_map(text)
            .unwrap_or_else(|| "unknown".to_owned()),
        message: text("message").unwrap_or_else(|| fallback.trim().to_owned()),
    }
    .into()
}

fn unexpected(provider: Provider, detail: impl ToString) -> laravel::Error {
    Error::UnexpectedResponse {
        provider,
        detail: detail.to_string(),
    }
    .into()
}

/// The text of a server-sent event as JSON, skipping events without data.
fn event_json(provider: Provider, event: &client::ServerSentEvent) -> laravel::Result<Option<Value>> {
    let data = event.data().trim();

    if data.is_empty() || data == "[DONE]" {
        return Ok(None);
    }

    serde_json::from_str(data)
        .map(Some)
        .map_err(|error| unexpected(provider, error))
}

fn tokens(value: &Value) -> u64 {
    value.as_u64().unwrap_or_default()
}
