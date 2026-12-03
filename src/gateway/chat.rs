//! The Chat Completions API, as DeepSeek, Groq, Mistral, OpenRouter, and Ollama serve it:
//! <https://platform.openai.com/docs/api-reference/chat>. Their differences are in
//! [`Dialect`].

use laravel::http::client::{self, PendingRequest};
use laravel::stream::TryStreamExt;
use serde_json::{Map, Value, json};

use super::{Step, Turn, event_json, text_part, tokens, unexpected};
use crate::agent::Run;
use crate::config::{DeepSeekConfig, GroqConfig, MistralConfig, OllamaConfig, OpenRouterConfig};
use crate::embeddings::EmbeddingsRun;
use crate::files::{Data, File};
use crate::stream::Events;
use crate::{EmbeddingsResponse, Error, FinishReason, Provider, Role, StreamEvent, ToolCall, ToolResult, Usage};

pub(crate) struct Chat {
    provider: Provider,
    key: Option<String>,
    url: String,
    max_tokens: Option<u32>,
}

impl Chat {
    pub fn deepseek(config: &DeepSeekConfig) -> laravel::Result<Self> {
        let key = super::key(Provider::DeepSeek, &config.key, "DEEPSEEK_API_KEY")?;

        Ok(Self::new(Provider::DeepSeek, Some(key), &config.url, config.max_tokens))
    }

    pub fn groq(config: &GroqConfig) -> laravel::Result<Self> {
        let key = super::key(Provider::Groq, &config.key, "GROQ_API_KEY")?;

        Ok(Self::new(Provider::Groq, Some(key), &config.url, config.max_tokens))
    }

    pub fn mistral(config: &MistralConfig) -> laravel::Result<Self> {
        let key = super::key(Provider::Mistral, &config.key, "MISTRAL_API_KEY")?;

        Ok(Self::new(Provider::Mistral, Some(key), &config.url, config.max_tokens))
    }

    pub fn openrouter(config: &OpenRouterConfig) -> laravel::Result<Self> {
        let key = super::key(Provider::OpenRouter, &config.key, "OPENROUTER_API_KEY")?;

        Ok(Self::new(
            Provider::OpenRouter,
            Some(key),
            &config.url,
            config.max_tokens,
        ))
    }

    /// A local Ollama needs no key.
    pub fn ollama(config: &OllamaConfig) -> Self {
        let key = config.key.clone().filter(|key| !key.is_empty());

        Self::new(Provider::Ollama, key, &config.url, config.max_tokens)
    }

    fn new(provider: Provider, key: Option<String>, url: &str, max_tokens: Option<u32>) -> Self {
        Self {
            provider,
            key,
            url: url.trim_end_matches('/').to_owned(),
            max_tokens,
        }
    }

    pub fn provider(&self) -> Provider {
        self.provider
    }

    pub async fn send(&self, run: &Run, transcript: &[Value]) -> laravel::Result<Step> {
        let completion = super::send(self.provider, self.request(run, transcript, false)).await?;

        step(self.provider, &completion)
    }

    /// Chunks carry deltas of one message: its text, its reasoning, and its tool calls, which
    /// arrive by index with their arguments in pieces. The last chunk before `[DONE]` has the usage.
    pub async fn stream(&self, run: &Run, transcript: &[Value], events: &Events) -> laravel::Result<Step> {
        let mut stream = super::stream(self.provider, self.request(run, transcript, true)).await?;
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        let mut finish_reason = Value::Null;
        let mut usage = Value::Null;
        let mut model = Value::Null;

        while let Some(event) = stream.try_next().await? {
            let Some(chunk) = event_json(self.provider, &event)? else {
                continue;
            };

            if chunk["error"].is_object() {
                return Err(super::error_from(self.provider, None, &chunk["error"], "stream error"));
            }

            if chunk["usage"].is_object() {
                usage = chunk["usage"].clone();
            }

            if chunk["model"].is_string() {
                model = chunk["model"].clone();
            }

            let choice = &chunk["choices"][0];
            let delta = &choice["delta"];

            let text = text_of(&delta["content"]);
            if !text.is_empty() {
                content.push_str(&text);
                let _ = events.send(Ok(StreamEvent::TextDelta(text)));
            }

            if let Some(text) = delta["reasoning_content"].as_str() {
                reasoning.push_str(text);
            }

            for call in delta["tool_calls"].as_array().into_iter().flatten() {
                let index = call["index"].as_u64().unwrap_or_default() as usize;

                if tool_calls.len() <= index {
                    tool_calls.resize(
                        index + 1,
                        json!({ "type": "function", "function": { "arguments": "" } }),
                    );
                }

                let entry = &mut tool_calls[index];

                if let Some(id) = call["id"].as_str() {
                    entry["id"] = json!(id);
                }

                if let Some(name) = call["function"]["name"].as_str() {
                    entry["function"]["name"] = json!(name);
                }

                if let Some(arguments) = call["function"]["arguments"].as_str() {
                    let existing = entry["function"]["arguments"].as_str().unwrap_or_default();
                    entry["function"]["arguments"] = json!(format!("{existing}{arguments}"));
                }
            }

            if !choice["finish_reason"].is_null() {
                finish_reason = choice["finish_reason"].clone();
            }
        }

        let mut message = json!({ "role": "assistant", "content": content });

        if !reasoning.is_empty() {
            message["reasoning_content"] = json!(reasoning);
        }

        if !tool_calls.is_empty() {
            message["tool_calls"] = json!(tool_calls);
        }

        step(
            self.provider,
            &json!({
                "model": model,
                "choices": [{ "message": message, "finish_reason": finish_reason }],
                "usage": usage,
            }),
        )
    }

    fn request(&self, run: &Run, transcript: &[Value], stream: bool) -> PendingRequest {
        let dialect = Dialect::of(self.provider);
        let instructions = match &run.schema {
            Some(schema) if !dialect.json_schema => format!(
                "{}\n\nReply with only a JSON object that matches this JSON schema:\n{schema}",
                run.instructions
            ),
            _ => run.instructions.clone(),
        };
        let instructions = instructions.trim();
        let system = (!instructions.is_empty()).then(|| json!({ "role": "system", "content": instructions }));
        let messages: Vec<&Value> = system.iter().chain(transcript).collect();
        let mut body = json!({ "model": run.model, "messages": messages });

        if !run.tools.is_empty() {
            body["tools"] = run
                .tools
                .definitions()
                .map(|tool| {
                    json!({
                        "type": "function",
                        "function": { "name": tool.name, "description": tool.description, "parameters": tool.schema },
                    })
                })
                .collect();
            body["tool_choice"] = json!("auto");
        }

        if let Some(max_tokens) = run.max_tokens.or(self.max_tokens) {
            body[dialect.max_tokens] = json!(max_tokens);
        }

        if let Some(schema) = &run.schema {
            body["response_format"] = match dialect.json_schema {
                true => json!({
                    "type": "json_schema",
                    "json_schema": { "name": "response", "schema": schema, "strict": false },
                }),
                false => json!({ "type": "json_object" }),
            };
        }

        super::sampling(&mut body, run, "top_p");
        super::provider_options(&mut body, run);

        if stream {
            body["stream"] = json!(true);
            body["stream_options"] = json!({ "include_usage": true });
        }

        self.post("chat/completions").timeout(run.timeout).json(body)
    }

    pub async fn embed(&self, run: &EmbeddingsRun) -> laravel::Result<EmbeddingsResponse> {
        super::openai_embeddings(self.provider, self.post("embeddings"), run).await
    }

    fn post(&self, path: &str) -> PendingRequest {
        let request = client::post(format!("{}/{path}", self.url));

        match &self.key {
            Some(key) => request.token(key),
            None => request,
        }
    }
}

pub(super) fn transcript(provider: Provider, turns: &[Turn]) -> laravel::Result<Vec<Value>> {
    turns
        .iter()
        .map(|turn| {
            Ok(match turn.role {
                Role::User if !turn.files.is_empty() => {
                    let mut content = text_part(&turn.text);
                    for file in &turn.files {
                        content.push(attachment(provider, file)?);
                    }

                    json!({ "role": "user", "content": content })
                }
                Role::User => json!({ "role": "user", "content": turn.text }),
                Role::Assistant => json!({ "role": "assistant", "content": turn.text }),
            })
        })
        .collect()
}

/// Images go by URL or inline. Only OpenRouter takes documents, inline as `file` parts, and no
/// provider here takes another provider's file ids.
fn attachment(provider: Provider, file: &File) -> laravel::Result<Value> {
    let unsupported = |attachment| Error::UnsupportedAttachment { provider, attachment };

    match &file.data {
        Data::Id(_) => Err(unsupported("files uploaded to another provider").into()),
        _ if !file.is_image() && !provider.reads_documents() => Err(unsupported("documents").into()),
        Data::Url(url) if file.is_image() => Ok(json!({ "type": "image_url", "image_url": { "url": url } })),
        Data::Inline(bytes) if file.is_image() => {
            Ok(json!({ "type": "image_url", "image_url": { "url": file.data_url(bytes) } }))
        }
        Data::Url(url) => Ok(json!({ "type": "file", "file": { "filename": file.filename(), "file_data": url } })),
        Data::Inline(bytes) => Ok(json!({
            "type": "file",
            "file": { "filename": file.filename(), "file_data": file.data_url(bytes) },
        })),
    }
}

pub(super) fn tool_result(result: &ToolResult) -> Value {
    json!({ "role": "tool", "tool_call_id": result.id, "content": result.output })
}

fn step(provider: Provider, completion: &Value) -> laravel::Result<Step> {
    if completion["error"].is_object() {
        return Err(super::error_from(
            provider,
            None,
            &completion["error"],
            "the completion failed",
        ));
    }

    let choice = &completion["choices"][0];
    let Some(message) = choice["message"].as_object() else {
        return Err(unexpected(provider, "the completion has no message"));
    };

    let tool_calls: Vec<ToolCall> = message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|call| {
            let arguments = call["function"]["arguments"].as_str().unwrap_or("{}");

            ToolCall {
                id: call["id"].as_str().unwrap_or_default().to_owned(),
                name: call["function"]["name"].as_str().unwrap_or_default().to_owned(),
                // Malformed arguments stay a string, which fails the tool's schema and tells the model.
                input: serde_json::from_str(arguments).unwrap_or_else(|_| json!(arguments)),
            }
        })
        .collect();

    let finish_reason = match choice["finish_reason"].as_str().unwrap_or_default() {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "tool_calls" => FinishReason::ToolCalls,
        "content_filter" => FinishReason::Refusal,
        other => FinishReason::Other(other.to_owned()),
    };

    Ok(Step {
        citations: Vec::new(),
        paused: false,
        text: message.get("content").map(text_of).unwrap_or_default(),
        tool_calls,
        finish_reason,
        usage: Usage {
            input_tokens: tokens(&completion["usage"]["prompt_tokens"]),
            output_tokens: tokens(&completion["usage"]["completion_tokens"]),
        },
        model: completion["model"].as_str().unwrap_or_default().to_owned(),
        replay: vec![replay(provider, message)],
    })
}

/// The assistant message to send back. DeepSeek's thinking models need the turn's reasoning with
/// its tool calls, and an empty one when there was none. Other providers reject the field.
fn replay(provider: Provider, message: &Map<String, Value>) -> Value {
    let mut replay = json!({ "role": "assistant", "content": message.get("content").cloned().unwrap_or(Value::Null) });

    if let Some(tool_calls) = message
        .get("tool_calls")
        .filter(|calls| calls.as_array().is_some_and(|calls| !calls.is_empty()))
    {
        replay["tool_calls"] = tool_calls.clone();
        if Dialect::of(provider).replays_reasoning {
            replay["reasoning_content"] = message.get("reasoning_content").cloned().unwrap_or_else(|| json!(""));
        }
    }

    replay
}

/// A message's text, from a string, or from Mistral's list of chunks, whose `thinking` chunks
/// aren't part of the reply.
fn text_of(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(chunks) => chunks
            .iter()
            .filter(|chunk| chunk["type"] == "text")
            .filter_map(|chunk| chunk["text"].as_str())
            .collect(),
        _ => String::new(),
    }
}

/// Where the providers' Chat Completions APIs differ.
struct Dialect {
    /// The field for the reply's token limit.
    max_tokens: &'static str,
    /// Whether `response_format` takes a JSON schema, rather than only JSON mode.
    json_schema: bool,
    /// Whether the turn's `reasoning_content` must go back with its tool calls.
    replays_reasoning: bool,
}

impl Dialect {
    fn of(provider: Provider) -> Self {
        match provider {
            Provider::DeepSeek => Self {
                max_tokens: "max_completion_tokens",
                json_schema: false,
                replays_reasoning: true,
            },
            Provider::Groq => Self {
                max_tokens: "max_completion_tokens",
                json_schema: true,
                replays_reasoning: false,
            },
            _ => Self {
                max_tokens: "max_tokens",
                json_schema: true,
                replays_reasoning: false,
            },
        }
    }
}
