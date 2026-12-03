//! Anthropic's Messages API: <https://docs.claude.com/en/api/messages>.

use laravel::http::client::{self, PendingRequest};
use laravel::stream::TryStreamExt;
use serde_json::{Value, json};

use super::{Step, Turn, event_json, tokens, unexpected};
use crate::agent::Run;
use crate::config::AnthropicConfig;
use crate::files::{Data, File};
use crate::stream::Events;
use crate::{Citation, Error, FinishReason, Provider, ProviderTool, Role, StreamEvent, ToolCall, ToolResult, Usage};

const PROVIDER: Provider = Provider::Anthropic;

pub(crate) struct Anthropic {
    key: String,
    url: String,
    version: String,
    max_tokens: u32,
}

impl Anthropic {
    pub fn new(config: &AnthropicConfig) -> laravel::Result<Self> {
        let key = config
            .key
            .clone()
            .filter(|key| !key.is_empty())
            .ok_or(Error::MissingKey {
                provider: PROVIDER,
                variable: "ANTHROPIC_API_KEY",
            })?;

        Ok(Self {
            key,
            url: config.url.trim_end_matches('/').to_owned(),
            version: config.version.clone(),
            max_tokens: config.max_tokens,
        })
    }

    pub async fn send(&self, run: &Run, transcript: &[Value]) -> laravel::Result<Step> {
        let message = super::send(PROVIDER, self.request(run, transcript, false)).await?;

        step(&message)
    }

    pub async fn stream(&self, run: &Run, transcript: &[Value], events: &Events) -> laravel::Result<Step> {
        let mut stream = super::stream(PROVIDER, self.request(run, transcript, true)).await?;
        let mut message = json!({ "content": [], "usage": {} });
        let mut partial_inputs: Vec<String> = Vec::new();

        while let Some(event) = stream.try_next().await? {
            let Some(event) = event_json(PROVIDER, &event)? else {
                continue;
            };
            let index = event["index"].as_u64().unwrap_or_default() as usize;

            match event["type"].as_str().unwrap_or_default() {
                "message_start" => message = event["message"].clone(),
                "content_block_start" => {
                    let blocks = content(&mut message);
                    blocks.resize(index + 1, Value::Null);
                    blocks[index] = event["content_block"].clone();
                    partial_inputs.resize(index + 1, String::new());
                }
                "content_block_delta" => {
                    let block = &mut content(&mut message)[index];
                    let delta = &event["delta"];

                    match delta["type"].as_str().unwrap_or_default() {
                        "text_delta" => {
                            let text = delta["text"].as_str().unwrap_or_default();
                            append(block, "text", text);
                            let _ = events.send(Ok(StreamEvent::TextDelta(text.to_owned())));
                        }
                        "thinking_delta" => append(block, "thinking", delta["thinking"].as_str().unwrap_or_default()),
                        "signature_delta" => block["signature"] = delta["signature"].clone(),
                        "citations_delta" => {
                            if !block["citations"].is_array() {
                                block["citations"] = json!([]);
                            }
                            if let Some(citations) = block["citations"].as_array_mut() {
                                citations.push(delta["citation"].clone());
                            }
                        }
                        "input_json_delta" => {
                            partial_inputs[index].push_str(delta["partial_json"].as_str().unwrap_or_default())
                        }
                        _ => {}
                    }
                }
                "content_block_stop" => {
                    if let Some(partial) = partial_inputs.get(index).filter(|partial| !partial.is_empty()) {
                        content(&mut message)[index]["input"] =
                            serde_json::from_str(partial).map_err(|error| unexpected(PROVIDER, error))?;
                    }
                }
                "message_delta" => {
                    message["stop_reason"] = event["delta"]["stop_reason"].clone();
                    message["usage"]["output_tokens"] = event["usage"]["output_tokens"].clone();
                }
                "error" => return Err(super::error_from(PROVIDER, None, &event["error"], "stream error")),
                "message_stop" => break,
                _ => {}
            }
        }

        step(&message)
    }

    fn request(&self, run: &Run, transcript: &[Value], stream: bool) -> PendingRequest {
        let mut body = json!({
            "model": run.model,
            "max_tokens": run.max_tokens.unwrap_or(self.max_tokens),
            "messages": transcript,
        });

        if !run.instructions.is_empty() {
            body["system"] = json!(run.instructions);
        }

        if !run.tools.is_empty() {
            let tools = run
                .tools
                .definitions()
                .map(|tool| json!({ "name": tool.name, "description": tool.description, "input_schema": tool.schema }));
            body["tools"] = tools
                .chain(run.tools.provider_tools().iter().map(provider_tool))
                .collect();
        }

        if let Some(schema) = &run.schema {
            body["output_config"] = json!({ "format": { "type": "json_schema", "schema": schema } });
        }

        super::sampling(&mut body, run, "top_p");
        super::provider_options(&mut body, run);

        if stream {
            body["stream"] = json!(true);
        }

        client::post(format!("{}/messages", self.url))
            .header("x-api-key", &self.key)
            .header("anthropic-version", &self.version)
            .timeout(run.timeout)
            .json(body)
    }
}

/// The `20260209` versions filter results with code before Claude reads them. Older models, such
/// as Claude Haiku 4.5, don't have them.
fn provider_tool(tool: &ProviderTool) -> Value {
    let (mut definition, max, domains) = match tool {
        ProviderTool::WebSearch(search) => {
            let mut definition = json!({ "type": "web_search_20260209", "name": "web_search" });
            if let Some(location) = &search.location {
                definition["user_location"] = json!(location);
            }
            (definition, search.max, &search.domains)
        }
        ProviderTool::WebFetch(fetch) => (
            json!({ "type": "web_fetch_20260209", "name": "web_fetch" }),
            fetch.max,
            &fetch.domains,
        ),
        ProviderTool::FileSearch(_) => unreachable!("Gateway::new rejects file search for Anthropic"),
    };

    if let Some(max) = max {
        definition["max_uses"] = json!(max);
    }
    if !domains.is_empty() {
        definition["allowed_domains"] = json!(domains);
    }

    definition
}

pub(super) fn transcript(turns: &[Turn]) -> Vec<Value> {
    turns
        .iter()
        .map(|turn| match turn.role {
            Role::User if !turn.files.is_empty() => {
                let mut content: Vec<Value> = turn.files.iter().map(attachment).collect();

                if !turn.text.is_empty() {
                    content.push(json!({ "type": "text", "text": turn.text }));
                }

                json!({ "role": "user", "content": content })
            }
            Role::User => json!({ "role": "user", "content": turn.text }),
            Role::Assistant => json!({ "role": "assistant", "content": turn.text }),
        })
        .collect()
}

/// An image or document block. Text documents go as text, which the model reads in full.
fn attachment(file: &File) -> Value {
    let source = match &file.data {
        Data::Id(id) => json!({ "type": "file", "file_id": id }),
        Data::Url(url) => json!({ "type": "url", "url": url }),
        Data::Inline(bytes) if !file.is_image() && file.is_text() => {
            json!({ "type": "text", "media_type": "text/plain", "data": String::from_utf8_lossy(bytes) })
        }
        Data::Inline(bytes) => {
            json!({ "type": "base64", "media_type": file.mime_or_default(), "data": File::base64(bytes) })
        }
    };

    if file.is_image() {
        return json!({ "type": "image", "source": source });
    }

    let mut block = json!({ "type": "document", "source": source });

    if let Some(name) = &file.name {
        block["title"] = json!(name);
    }

    block
}

/// Every result goes back in a single user message, as the API expects for parallel tool calls.
pub(super) fn tool_results(results: &[ToolResult]) -> Value {
    let content: Vec<Value> = results
        .iter()
        .map(|result| {
            let mut block = json!({ "type": "tool_result", "tool_use_id": result.id, "content": result.output });

            if result.is_error {
                block["is_error"] = json!(true);
            }

            block
        })
        .collect();

    json!({ "role": "user", "content": content })
}

fn step(message: &Value) -> laravel::Result<Step> {
    let Some(blocks) = message["content"].as_array() else {
        return Err(unexpected(PROVIDER, "the message has no content"));
    };

    let text = blocks
        .iter()
        .filter(|block| block["type"] == "text")
        .filter_map(|block| block["text"].as_str())
        .collect();

    let tool_calls = blocks
        .iter()
        .filter(|block| block["type"] == "tool_use")
        .map(|block| ToolCall {
            id: block["id"].as_str().unwrap_or_default().to_owned(),
            name: block["name"].as_str().unwrap_or_default().to_owned(),
            input: block["input"].clone(),
        })
        .collect();

    Ok(Step {
        text,
        tool_calls,
        finish_reason: finish_reason(message["stop_reason"].as_str().unwrap_or_default()),
        usage: Usage {
            input_tokens: tokens(&message["usage"]["input_tokens"]),
            output_tokens: tokens(&message["usage"]["output_tokens"]),
        },
        model: message["model"].as_str().unwrap_or_default().to_owned(),
        replay: vec![json!({ "role": "assistant", "content": blocks })],
        citations: blocks
            .iter()
            .flat_map(|block| block["citations"].as_array().into_iter().flatten())
            .filter_map(Citation::from_json)
            .collect(),
        paused: message["stop_reason"] == "pause_turn",
    })
}

fn finish_reason(stop_reason: &str) -> FinishReason {
    match stop_reason {
        "end_turn" | "stop_sequence" => FinishReason::Stop,
        "max_tokens" | "model_context_window_exceeded" => FinishReason::Length,
        "tool_use" => FinishReason::ToolCalls,
        "refusal" => FinishReason::Refusal,
        other => FinishReason::Other(other.to_owned()),
    }
}

fn content(message: &mut Value) -> &mut Vec<Value> {
    if !message["content"].is_array() {
        message["content"] = json!([]);
    }

    message["content"].as_array_mut().expect("content is an array")
}

fn append(block: &mut Value, key: &str, text: &str) {
    let existing = block[key].as_str().unwrap_or_default();
    block[key] = json!(format!("{existing}{text}"));
}
