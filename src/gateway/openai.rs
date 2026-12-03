//! OpenAI's Responses API: <https://platform.openai.com/docs/api-reference/responses>. xAI and
//! Azure serve the same API.

use laravel::http::client::{self, PendingRequest};
use laravel::stream::TryStreamExt;
use serde_json::{Value, json};

use super::{Step, Turn, event_json, tokens, unexpected};
use crate::agent::Run;
use crate::config::{AzureOpenAiConfig, OpenAiConfig, XaiConfig};
use crate::embeddings::EmbeddingsRun;
use crate::files::{Data, File};
use crate::stream::Events;
use crate::{
    Citation, EmbeddingsResponse, Error, FinishReason, Provider, ProviderTool, Role, StreamEvent, ToolCall, ToolResult,
    Usage,
};

pub(crate) struct Responses {
    provider: Provider,
    auth: Auth,
    url: String,
    max_tokens: Option<u32>,
}

/// How the provider takes its key: a bearer token, or Azure's `api-key` header.
enum Auth {
    Bearer(String),
    ApiKey(String),
}

impl Responses {
    pub fn openai(config: &OpenAiConfig) -> laravel::Result<Self> {
        let key = super::key(Provider::OpenAi, &config.key, "OPENAI_API_KEY")?;

        Ok(Self::new(
            Provider::OpenAi,
            Auth::Bearer(key),
            &config.url,
            config.max_tokens,
        ))
    }

    pub fn xai(config: &XaiConfig) -> laravel::Result<Self> {
        let key = super::key(Provider::Xai, &config.key, "XAI_API_KEY")?;

        Ok(Self::new(
            Provider::Xai,
            Auth::Bearer(key),
            &config.url,
            config.max_tokens,
        ))
    }

    /// Azure serves the Responses API under `/openai/v1` on the resource's endpoint.
    pub fn azure(config: &AzureOpenAiConfig) -> laravel::Result<Self> {
        let key = super::key(Provider::AzureOpenAi, &config.key, "AZURE_OPENAI_API_KEY")?;
        let url = super::key(Provider::AzureOpenAi, &config.url, "AZURE_OPENAI_URL")?;
        let url = format!("{}/openai/v1", url.trim_end_matches('/'));

        Ok(Self::new(
            Provider::AzureOpenAi,
            Auth::ApiKey(key),
            &url,
            config.max_tokens,
        ))
    }

    fn new(provider: Provider, auth: Auth, url: &str, max_tokens: Option<u32>) -> Self {
        Self {
            provider,
            auth,
            url: url.trim_end_matches('/').to_owned(),
            max_tokens,
        }
    }

    pub fn provider(&self) -> Provider {
        self.provider
    }

    pub async fn send(&self, run: &Run, transcript: &[Value]) -> laravel::Result<Step> {
        let response = super::send(self.provider, self.request(run, transcript, false)).await?;

        step(self.provider, &response)
    }

    pub async fn stream(&self, run: &Run, transcript: &[Value], events: &Events) -> laravel::Result<Step> {
        let mut stream = super::stream(self.provider, self.request(run, transcript, true)).await?;

        while let Some(event) = stream.try_next().await? {
            let Some(event) = event_json(self.provider, &event)? else {
                continue;
            };

            match event["type"].as_str().unwrap_or_default() {
                "response.output_text.delta" => {
                    let text = event["delta"].as_str().unwrap_or_default().to_owned();
                    let _ = events.send(Ok(StreamEvent::TextDelta(text)));
                }
                "response.completed" | "response.incomplete" | "response.failed" => {
                    return step(self.provider, &event["response"]);
                }
                "error" => {
                    // The event's own `type` is "error", so its code and message are read apart from it.
                    let error = match &event["error"] {
                        Value::Object(_) => event["error"].clone(),
                        _ => json!({ "code": event["code"], "message": event["message"] }),
                    };
                    return Err(super::error_from(self.provider, None, &error, "stream error"));
                }
                _ => {}
            }
        }

        Err(unexpected(
            self.provider,
            "the stream ended before the response completed",
        ))
    }

    fn request(&self, run: &Run, transcript: &[Value], stream: bool) -> PendingRequest {
        let mut body = json!({ "model": run.model, "input": transcript });

        if !run.instructions.is_empty() {
            body["instructions"] = json!(run.instructions);
        }

        if let Some(max_tokens) = run.max_tokens.or(self.max_tokens) {
            body["max_output_tokens"] = json!(max_tokens);
        }

        if !run.tools.is_empty() {
            let tools: Vec<Value> = run
                .tools
                .definitions()
                .map(|tool| {
                    json!({
                        "type": "function",
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.schema,
                        "strict": false,
                    })
                })
                .chain(run.tools.provider_tools().iter().map(provider_tool))
                .collect();
            body["tools"] = json!(tools);
        }

        if let Some(schema) = &run.schema {
            body["text"] = json!({
                "format": { "type": "json_schema", "name": "response", "schema": schema, "strict": false },
            });
        }

        super::sampling(&mut body, run, "top_p");
        super::provider_options(&mut body, run);

        if stream {
            body["stream"] = json!(true);
        }

        self.post("responses").timeout(run.timeout).json(body)
    }

    pub async fn embed(&self, run: &EmbeddingsRun) -> laravel::Result<EmbeddingsResponse> {
        super::openai_embeddings(self.provider, self.post("embeddings"), run).await
    }

    fn post(&self, path: &str) -> PendingRequest {
        let request = client::post(format!("{}/{path}", self.url));

        match &self.auth {
            Auth::Bearer(key) => request.token(key),
            Auth::ApiKey(key) => request.header("api-key", key),
        }
    }
}

pub(super) fn transcript(provider: Provider, turns: &[Turn]) -> laravel::Result<Vec<Value>> {
    turns
        .iter()
        .map(|turn| {
            Ok(match turn.role {
                Role::User if !turn.files.is_empty() => {
                    if !provider.reads_documents() && turn.files.iter().any(|file| !file.is_image()) {
                        return Err(Error::UnsupportedAttachment {
                            provider,
                            attachment: "documents",
                        }
                        .into());
                    }

                    let text = (!turn.text.is_empty()).then(|| json!({ "type": "input_text", "text": turn.text }));
                    let content: Vec<Value> = text.into_iter().chain(turn.files.iter().map(attachment)).collect();

                    json!({ "role": "user", "content": content })
                }
                Role::User => json!({ "role": "user", "content": turn.text }),
                Role::Assistant => json!({ "role": "assistant", "content": turn.text }),
            })
        })
        .collect()
}

fn attachment(file: &File) -> Value {
    match (&file.data, file.is_image()) {
        (Data::Id(id), true) => json!({ "type": "input_image", "file_id": id }),
        (Data::Url(url), true) => json!({ "type": "input_image", "image_url": url }),
        (Data::Inline(bytes), true) => json!({ "type": "input_image", "image_url": file.data_url(bytes) }),
        (Data::Id(id), false) => json!({ "type": "input_file", "file_id": id }),
        (Data::Url(url), false) => {
            let mut part = json!({ "type": "input_file", "file_url": url });

            if let Some(name) = &file.name {
                part["filename"] = json!(name);
            }

            part
        }
        (Data::Inline(bytes), false) => {
            json!({ "type": "input_file", "file_data": file.data_url(bytes), "filename": file.filename() })
        }
    }
}

pub(super) fn tool_result(result: &ToolResult) -> Value {
    json!({ "type": "function_call_output", "call_id": result.id, "output": result.output })
}

fn step(provider: Provider, response: &Value) -> laravel::Result<Step> {
    if response["status"] == "failed" || response["error"].is_object() {
        return Err(super::error_from(
            provider,
            None,
            &response["error"],
            "the response failed",
        ));
    }

    let Some(output) = response["output"].as_array() else {
        return Err(unexpected(provider, "the response has no output"));
    };

    let mut text = String::new();
    let mut citations = Vec::new();
    let mut refused = false;
    let mut tool_calls = Vec::new();

    for item in output {
        match item["type"].as_str().unwrap_or_default() {
            "message" => {
                for part in item["content"].as_array().into_iter().flatten() {
                    match part["type"].as_str().unwrap_or_default() {
                        "output_text" => {
                            text.push_str(part["text"].as_str().unwrap_or_default());
                            citations.extend(
                                part["annotations"]
                                    .as_array()
                                    .into_iter()
                                    .flatten()
                                    .filter(|annotation| annotation["type"] == "url_citation")
                                    .filter_map(Citation::from_json),
                            );
                        }
                        "refusal" => {
                            refused = true;
                            text.push_str(part["refusal"].as_str().unwrap_or_default());
                        }
                        _ => {}
                    }
                }
            }
            "function_call" => {
                let arguments = item["arguments"].as_str().unwrap_or("{}");

                tool_calls.push(ToolCall {
                    id: item["call_id"].as_str().unwrap_or_default().to_owned(),
                    name: item["name"].as_str().unwrap_or_default().to_owned(),
                    // Malformed arguments stay a string, which fails the tool's schema and tells the model.
                    input: serde_json::from_str(arguments).unwrap_or_else(|_| json!(arguments)),
                });
            }
            _ => {}
        }
    }

    let finish_reason = if !tool_calls.is_empty() {
        FinishReason::ToolCalls
    } else if refused {
        FinishReason::Refusal
    } else if response["status"] == "incomplete" {
        match response["incomplete_details"]["reason"].as_str().unwrap_or_default() {
            "max_output_tokens" => FinishReason::Length,
            "content_filter" => FinishReason::Refusal,
            other => FinishReason::Other(other.to_owned()),
        }
    } else {
        FinishReason::Stop
    };

    Ok(Step {
        text,
        tool_calls,
        finish_reason,
        usage: Usage {
            input_tokens: tokens(&response["usage"]["input_tokens"]),
            output_tokens: tokens(&response["usage"]["output_tokens"]),
        },
        model: response["model"].as_str().unwrap_or_default().to_owned(),
        replay: output.clone(),
        citations,
        paused: false,
    })
}

fn provider_tool(tool: &ProviderTool) -> Value {
    match tool {
        ProviderTool::WebSearch(search) => {
            let mut definition = json!({ "type": "web_search" });
            if !search.domains.is_empty() {
                definition["filters"] = json!({ "allowed_domains": search.domains });
            }
            if let Some(location) = &search.location {
                definition["user_location"] = json!(location);
            }
            definition
        }
        ProviderTool::FileSearch(search) => {
            let mut definition = json!({ "type": "file_search", "vector_store_ids": search.stores });
            if let Some(filters) = search.openai_filters() {
                definition["filters"] = filters;
            }
            definition
        }
        ProviderTool::WebFetch(_) => unreachable!("Gateway::new rejects web fetch for OpenAI"),
    }
}
