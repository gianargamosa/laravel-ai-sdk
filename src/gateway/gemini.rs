//! Google's Gemini Interactions API: <https://ai.google.dev/api/interactions-api>.
//!
//! An interaction is a list of steps: the user's input, the model's thoughts, its output, and its
//! function calls and their results. The model's own steps go back exactly as Gemini returned
//! them, so their thought signatures survive the tool loop.

use laravel::http::client::{self, PendingRequest};
use laravel::stream::TryStreamExt;
use serde_json::{Value, json};

use super::{Step, Turn, event_json, tokens, unexpected};
use crate::agent::Run;
use crate::config::GeminiConfig;
use crate::embeddings::EmbeddingsRun;
use crate::files::{Data, File};
use crate::stream::Events;
use crate::{
    Citation, EmbeddingsResponse, Error, FinishReason, Provider, ProviderTool, Role, StreamEvent, ToolCall, ToolResult,
    Usage,
};

const PROVIDER: Provider = Provider::Gemini;

/// Steps that are part of the request, which Gemini echoes back but mustn't be sent twice.
const REQUEST_STEPS: [&str; 2] = ["user_input", "function_result"];

pub(crate) struct Gemini {
    key: String,
    url: String,
    max_tokens: Option<u32>,
}

impl Gemini {
    pub fn new(config: &GeminiConfig) -> laravel::Result<Self> {
        let key = config
            .key
            .clone()
            .filter(|key| !key.is_empty())
            .ok_or(Error::MissingKey {
                provider: PROVIDER,
                variable: "GEMINI_API_KEY",
            })?;

        Ok(Self {
            key,
            url: config.url.trim_end_matches('/').to_owned(),
            max_tokens: config.max_tokens,
        })
    }

    /// One request embeds every input, through `batchEmbedContents`.
    pub async fn embed(&self, run: &EmbeddingsRun) -> laravel::Result<EmbeddingsResponse> {
        let model = run.model.trim_start_matches("models/");
        let requests: Vec<Value> = run
            .inputs
            .iter()
            .map(|input| {
                let mut request =
                    json!({ "model": format!("models/{model}"), "content": { "parts": [{ "text": input }] } });
                if let Some(dimensions) = run.dimensions {
                    request["output_dimensionality"] = json!(dimensions);
                }
                request
            })
            .collect();
        let request = client::post(format!("{}/models/{model}:batchEmbedContents", self.url))
            .header("x-goog-api-key", &self.key)
            .timeout(run.timeout)
            .json(json!({ "requests": requests }));
        let response = super::send(PROVIDER, request).await?;

        super::complete(
            EmbeddingsResponse {
                embeddings: response["embeddings"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|embedding| super::vector(PROVIDER, &embedding["values"]))
                    .collect::<laravel::Result<_>>()?,
                tokens: tokens(&response["usageMetadata"]["promptTokenCount"]),
                provider: PROVIDER,
                model: model.to_owned(),
            },
            run,
        )
    }

    pub async fn send(&self, run: &Run, transcript: &[Value]) -> laravel::Result<Step> {
        let interaction = super::send(PROVIDER, self.request(run, transcript, false)).await?;

        step(&interaction, &run.model)
    }

    /// Events carry a step's index, the step itself when it starts, and deltas of its text,
    /// thoughts, or function call arguments. `interaction.completed` carries the status and usage.
    pub async fn stream(&self, run: &Run, transcript: &[Value], events: &Events) -> laravel::Result<Step> {
        let mut stream = super::stream(PROVIDER, self.request(run, transcript, true)).await?;
        let mut steps: Vec<Value> = Vec::new();
        let mut arguments: Vec<String> = Vec::new();
        let mut interaction = None;

        while let Some(event) = stream.try_next().await? {
            let Some(event) = event_json(PROVIDER, &event)? else {
                continue;
            };

            if event["event_type"] == "error" || event["error"].is_object() {
                return Err(super::error_from(PROVIDER, None, &event["error"], "stream error"));
            }

            if event["event_type"] == "interaction.completed" {
                interaction = Some(if event["interaction"].is_object() {
                    event["interaction"].clone()
                } else {
                    event
                });
                continue;
            }

            let index = event["index"].as_u64().unwrap_or_default() as usize;

            if steps.len() <= index {
                steps.resize(index + 1, json!({}));
                arguments.resize(index + 1, String::new());
            }

            if let Some(started) = event["step"].as_object() {
                for (key, value) in started {
                    steps[index][key] = value.clone();
                }
            }

            let Some(delta) = event["delta"].as_object() else {
                continue;
            };

            for (key, value) in delta
                .iter()
                .filter(|(key, _)| !["type", "text", "content", "arguments"].contains(&key.as_str()))
            {
                steps[index][key] = value.clone();
            }

            match delta.get("type").and_then(Value::as_str).unwrap_or_default() {
                "text" => {
                    let text = delta.get("text").and_then(Value::as_str).unwrap_or_default();
                    append_text(&mut steps[index], "model_output", "content", text);
                    let _ = events.send(Ok(StreamEvent::TextDelta(text.to_owned())));
                }
                "thought" | "thought_summary" => {
                    let text = delta["content"]["text"]
                        .as_str()
                        .or(delta.get("text").and_then(Value::as_str));
                    append_text(&mut steps[index], "thought", "summary", text.unwrap_or_default());
                }
                "arguments_delta" => {
                    arguments[index].push_str(delta.get("arguments").and_then(Value::as_str).unwrap_or_default());
                    if steps[index]["type"].is_null() {
                        steps[index]["type"] = json!("function_call");
                    }
                }
                _ => {}
            }
        }

        for (step, arguments) in steps
            .iter_mut()
            .zip(&arguments)
            .filter(|(_, arguments)| !arguments.is_empty())
        {
            step["arguments"] = serde_json::from_str(arguments).map_err(|error| unexpected(PROVIDER, error))?;
        }

        let mut interaction =
            interaction.ok_or_else(|| unexpected(PROVIDER, "the stream ended before the interaction completed"))?;
        interaction["steps"] = json!(steps);

        step(&interaction, &run.model)
    }

    fn request(&self, run: &Run, transcript: &[Value], stream: bool) -> PendingRequest {
        // The transcript holds the whole conversation, so Gemini needn't keep a copy.
        let mut body = json!({ "model": run.model, "input": transcript, "store": false });

        if !run.instructions.is_empty() {
            body["system_instruction"] = json!(run.instructions);
        }

        if !run.tools.is_empty() {
            let tools: Vec<Value> = run
                .tools
                .definitions()
                .map(|tool| {
                    json!({ "type": "function", "name": tool.name, "description": tool.description, "parameters": tool.schema })
                })
                .chain(run.tools.provider_tools().iter().map(provider_tool))
                .collect();
            body["tools"] = json!(tools);
        }

        let mut generation = json!({});
        if let Some(max_tokens) = run.max_tokens.or(self.max_tokens) {
            generation["max_output_tokens"] = json!(max_tokens);
        }
        super::sampling(&mut generation, run, "top_p");
        if generation != json!({}) {
            body["generation_config"] = generation;
        }

        if let Some(schema) = &run.schema {
            body["response_format"] = json!({ "type": "text", "mime_type": "application/json", "schema": schema });
        }

        super::provider_options(&mut body, run);

        let url = if stream {
            body["stream"] = json!(true);
            format!("{}/interactions?alt=sse", self.url)
        } else {
            format!("{}/interactions", self.url)
        };

        client::post(url)
            .header("x-goog-api-key", &self.key)
            .timeout(run.timeout)
            .json(body)
    }
}

pub(super) fn transcript(turns: &[Turn]) -> Vec<Value> {
    turns
        .iter()
        .map(|turn| {
            let mut content = super::text_part(&turn.text);
            content.extend(turn.files.iter().map(attachment));
            let kind = match turn.role {
                Role::User => "user_input",
                Role::Assistant => "model_output",
            };

            json!({ "type": kind, "content": content })
        })
        .collect()
}

pub(super) fn attachment(file: &File) -> Value {
    let kind = if file.is_image() { "image" } else { "document" };

    match &file.data {
        Data::Inline(bytes) => {
            json!({ "type": kind, "data": File::base64(bytes), "mime_type": file.mime_or_default() })
        }
        Data::Url(uri) | Data::Id(uri) => {
            let mut part = json!({ "type": kind, "uri": uri });

            if let Some(mime) = file.mime() {
                part["mime_type"] = json!(mime);
            }

            part
        }
    }
}

pub(super) fn tool_result(result: &ToolResult) -> Value {
    let mut step = json!({
        "type": "function_result",
        "name": result.name,
        "call_id": result.id,
        "result": [{ "type": "text", "text": result.output }],
    });

    if result.is_error {
        step["is_error"] = json!(true);
    }

    step
}

fn step(interaction: &Value, requested_model: &str) -> laravel::Result<Step> {
    if interaction["error"].is_object() {
        return Err(super::error_from(
            PROVIDER,
            None,
            &interaction["error"],
            "the interaction failed",
        ));
    }

    let status = interaction["status"].as_str().unwrap_or_default();
    let errors = interaction["errors"].as_array().map(Vec::as_slice).unwrap_or_default();
    let blocked = errors.iter().any(was_blocked);

    if matches!(status, "failed" | "cancelled") && !blocked {
        let error = errors.first().cloned().unwrap_or_else(|| json!({ "code": status }));
        return Err(super::error_from(
            PROVIDER,
            None,
            &error,
            "the interaction did not complete",
        ));
    }

    let Some(steps) = interaction["steps"].as_array() else {
        return Err(unexpected(PROVIDER, "the interaction has no steps"));
    };

    let text = steps
        .iter()
        .filter(|step| step["type"] == "model_output")
        .flat_map(|step| step["content"].as_array().into_iter().flatten())
        .filter_map(|block| block["text"].as_str())
        .collect();

    let tool_calls: Vec<ToolCall> = steps
        .iter()
        .filter(|step| step["type"] == "function_call")
        .map(|step| ToolCall {
            id: step["id"].as_str().unwrap_or_default().to_owned(),
            name: step["name"].as_str().unwrap_or_default().to_owned(),
            input: if step["arguments"].is_null() {
                json!({})
            } else {
                step["arguments"].clone()
            },
        })
        .collect();

    let finish_reason = if !tool_calls.is_empty() {
        FinishReason::ToolCalls
    } else if blocked {
        FinishReason::Refusal
    } else {
        match status {
            "completed" => FinishReason::Stop,
            "incomplete" => FinishReason::Length,
            other => FinishReason::Other(other.to_owned()),
        }
    };

    let usage = &interaction["usage"];

    Ok(Step {
        text,
        tool_calls,
        finish_reason,
        usage: Usage {
            input_tokens: tokens(&usage["total_input_tokens"]),
            // Gemini counts thinking apart from output, though both are billed as output.
            output_tokens: tokens(&usage["total_output_tokens"]) + tokens(&usage["total_thought_tokens"]),
        },
        model: interaction["model"].as_str().unwrap_or(requested_model).to_owned(),
        citations: steps
            .iter()
            .filter(|step| step["type"] == "model_output")
            .flat_map(|step| step["content"].as_array().into_iter().flatten())
            .flat_map(|block| block["annotations"].as_array().into_iter().flatten())
            .filter_map(Citation::from_json)
            .collect(),
        paused: false,
        replay: steps
            .iter()
            .filter(|step| !REQUEST_STEPS.contains(&step["type"].as_str().unwrap_or_default()))
            .cloned()
            .collect(),
    })
}

fn was_blocked(error: &Value) -> bool {
    let description = format!("{} {}", error["code"], error["message"]).to_lowercase();

    ["safety", "blocked", "blocklist", "prohibited", "recitation"]
        .iter()
        .any(|word| description.contains(word))
}

fn append_text(step: &mut Value, kind: &str, key: &str, text: &str) {
    if step["type"].is_null() {
        step["type"] = json!(kind);
    }

    if !step[key].is_array() {
        step[key] = json!([{ "type": "text", "text": "" }]);
    }

    let existing = step[key][0]["text"].as_str().unwrap_or_default();
    step[key][0]["text"] = json!(format!("{existing}{text}"));
}

fn provider_tool(tool: &ProviderTool) -> Value {
    match tool {
        ProviderTool::WebSearch(_) => json!({ "type": "google_search" }),
        ProviderTool::WebFetch(_) => json!({ "type": "url_context" }),
        ProviderTool::FileSearch(search) => {
            let mut definition = json!({ "type": "file_search", "file_search_store_names": search.stores });
            if let Some(filter) = search.gemini_filter() {
                definition["metadata_filter"] = json!(filter);
            }
            definition
        }
    }
}
