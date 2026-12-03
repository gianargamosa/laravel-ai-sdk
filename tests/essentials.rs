//! Structured output, generation options, failover, and events.

mod support;

use std::time::Duration;

use ai::events::{AgentFailedOver, AgentPrompted, InvokingTool, PromptingAgent, ToolInvoked};
use ai::{Agent, Ai, Provider};
use laravel::event;
use laravel::http::client;
use laravel::testing::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use support::{WeatherAgent, ai_error};

const ANTHROPIC: &str = "api.anthropic.com/v1/messages";
const OPENAI: &str = "api.openai.com/v1/responses";
const GEMINI: &str = "generativelanguage.googleapis.com/v1beta/interactions*";
const DEEPSEEK: &str = "api.deepseek.com/v1/chat/completions";

/// A product review, classified.
#[derive(Debug, Deserialize, JsonSchema, PartialEq)]
struct Review {
    /// From 1 to 5.
    rating: u8,
    pros: Vec<String>,
}

fn review_schema() -> Value {
    json!({
        "description": "A product review, classified.",
        "type": "object",
        "properties": {
            "rating": { "description": "From 1 to 5.", "type": "integer", "format": "uint8", "minimum": 0, "maximum": 255 },
            "pros": { "type": "array", "items": { "type": "string" } },
        },
        "required": ["rating", "pros"],
        "additionalProperties": false,
    })
}

fn claude(text: &str) -> Value {
    json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{ "type": "text", "text": text }], "stop_reason": "end_turn",
        "usage": { "input_tokens": 3, "output_tokens": 2 },
    })
}

fn gpt(text: &str) -> Value {
    json!({
        "id": "resp_1", "object": "response", "model": "gpt-6.2-sol", "status": "completed", "error": null,
        "output": [{ "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{ "type": "output_text", "text": text, "annotations": [] }] }],
        "usage": { "input_tokens": 1, "output_tokens": 1 },
    })
}

fn overloaded(status: u16) -> client::FakeResponse {
    client::response()
        .status(status)
        .json(json!({ "type": "error", "error": { "type": "overloaded_error", "message": "Overloaded" } }))
}

// Structured output

#[laravel::test(app = support::anthropic)]
async fn anthropic_replies_match_the_requested_type() {
    let http = client::fake().with(ANTHROPIC, claude(r#"{"rating": 4, "pros": ["fast shipping"]}"#));

    let review = ai::agent("You classify reviews.")
        .prompt("Arrived in a day!")
        .structured::<Review>()
        .await
        .unwrap();

    assert_eq!(review.rating, 4);
    assert_eq!(
        review.data,
        Review {
            rating: 4,
            pros: vec!["fast shipping".into()]
        }
    );
    assert_eq!(review.response.usage.total_tokens(), 5);
    http.assert_sent(|request| {
        request.data()["output_config"] == json!({ "format": { "type": "json_schema", "schema": review_schema() } })
    });
}

#[laravel::test(app = support::openai)]
async fn openai_replies_match_the_requested_type() {
    let http = client::fake().with(OPENAI, gpt("```json\n{\"rating\": 2, \"pros\": []}\n```"));

    let review = ai::agent("")
        .prompt("Meh.")
        .structured::<Review>()
        .await
        .unwrap()
        .into_inner();

    assert_eq!(
        review,
        Review {
            rating: 2,
            pros: vec![]
        }
    );
    http.assert_sent(|request| {
        request.data()["text"]
            == json!({ "format": { "type": "json_schema", "name": "response", "schema": review_schema(), "strict": false } })
    });
}

#[laravel::test(app = support::gemini)]
async fn gemini_replies_match_the_requested_type() {
    let reply = json!({
        "id": "int_1", "model": "gemini-4-hydrogen", "status": "completed",
        "steps": [{ "type": "model_output", "content": [{ "type": "text", "text": "{\"rating\": 5, \"pros\": []}" }] }],
        "usage": { "total_input_tokens": 1, "total_output_tokens": 1 },
    });
    let http = client::fake().with(GEMINI, reply);

    let review = ai::agent("").prompt("Great").structured::<Review>().await.unwrap();

    assert_eq!(review.rating, 5);
    http.assert_sent(|request| {
        request.data()["response_format"]
            == json!({ "type": "text", "mime_type": "application/json", "schema": review_schema() })
    });
}

#[laravel::test(app = support::deepseek)]
async fn deepseek_is_told_the_schema_in_json_mode() {
    let reply = json!({
        "id": "c_1", "model": "deepseek-chat",
        "choices": [{ "message": { "role": "assistant", "content": "{\"rating\": 3, \"pros\": []}" }, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1 },
    });
    let http = client::fake().with(DEEPSEEK, reply);

    let review = ai::agent("You classify reviews.")
        .prompt("Fine")
        .structured::<Review>()
        .await
        .unwrap();

    assert_eq!(review.rating, 3);
    http.assert_sent(|request| {
        let system = request.data()["messages"][0]["content"]
            .as_str()
            .unwrap_or_default()
            .to_owned();

        request.data()["response_format"] == json!({ "type": "json_object" })
            && system.starts_with("You classify reviews.\n\nReply with only a JSON object")
            && system.contains(r#""rating""#)
    });
}

#[laravel::test(app = support::anthropic)]
async fn a_reply_that_doesnt_match_fails() {
    let _http = client::fake().with(ANTHROPIC, claude(r#"{"rating": "great"}"#));

    let error = ai::agent("").prompt("Hi").structured::<Review>().await.unwrap_err();

    assert!(matches!(
        ai_error(&error),
        ai::Error::InvalidStructuredOutput {
            provider: Provider::Anthropic,
            ..
        }
    ));
}

#[laravel::test(app = support::anthropic)]
async fn the_fake_answers_structured_prompts(app: Application) {
    let ai = app.swap(Ai::fake().respond(json!({ "rating": 1, "pros": [] }).to_string()));

    let review = ai::agent("").prompt("Broken").structured::<Review>().await.unwrap();

    assert_eq!(review.rating, 1);
    ai.assert_prompted(|prompt| prompt.schema == Some(review_schema()));
}

// Generation options

struct Careful;

impl Agent for Careful {
    fn instructions(&self) -> String {
        String::new()
    }

    fn temperature(&self) -> Option<f32> {
        Some(0.25)
    }

    fn top_p(&self) -> Option<f32> {
        Some(0.5)
    }

    fn timeout(&self) -> Option<Duration> {
        Some(Duration::from_secs(5))
    }

    fn provider_options(&self, provider: Provider) -> serde_json::Map<String, Value> {
        match provider {
            Provider::Anthropic => json!({ "thinking": { "type": "adaptive" }, "max_tokens": 32 }),
            _ => json!({ "ignored": true }),
        }
        .as_object()
        .cloned()
        .unwrap_or_default()
    }
}

#[laravel::test(app = support::anthropic)]
async fn options_are_sent_to_anthropic() {
    let http = client::fake().with(ANTHROPIC, claude("Hi"));

    Careful.prompt("Hi").await.unwrap();

    http.assert_sent(|request| {
        let body = request.data();

        body["temperature"] == json!(0.25)
            && body["top_p"] == json!(0.5)
            && body["thinking"] == json!({ "type": "adaptive" })
            && body["max_tokens"] == json!(32)
            && body.get("ignored").is_none()
    });
}

#[laravel::test(app = support::gemini)]
async fn gemini_takes_sampling_options_in_its_generation_config() {
    let reply = json!({
        "id": "int_1", "model": "gemini-4-hydrogen", "status": "completed",
        "steps": [{ "type": "model_output", "content": [{ "type": "text", "text": "Hi" }] }],
        "usage": { "total_input_tokens": 1, "total_output_tokens": 1 },
    });
    let http = client::fake().with(GEMINI, reply);

    ai::agent("")
        .temperature(0.5)
        .max_tokens(100)
        .prompt("Hi")
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.data()["generation_config"] == json!({ "max_output_tokens": 100, "temperature": 0.5 })
    });
}

// Failover

#[laravel::test(app = support::anthropic)]
async fn an_overloaded_provider_fails_over_to_the_next() {
    let http = client::fake()
        .with(ANTHROPIC, overloaded(529))
        .with(
            GEMINI,
            client::response()
                .status(503)
                .json(json!({ "error": { "code": 503, "status": "UNAVAILABLE", "message": "Overloaded" } })),
        )
        .with(OPENAI, gpt("From OpenAI."))
        .prevent_stray_requests();
    let events = event::fake();

    let response = ai::agent("")
        .failover([Provider::Gemini, Provider::OpenAi])
        .prompt("Hi")
        .await
        .unwrap();

    assert_eq!(
        (response.provider, response.text.as_str()),
        (Provider::OpenAi, "From OpenAI.")
    );
    http.assert_sent(|request| request.url().contains("anthropic"));
    events.assert_dispatched_where::<AgentFailedOver>(|event| event.provider == Provider::Anthropic);
    events.assert_dispatched_where::<AgentFailedOver>(|event| event.provider == Provider::Gemini);
    events.assert_dispatched_times::<AgentFailedOver>(2);
    events.assert_dispatched_where::<AgentPrompted>(|event| event.response.provider == Provider::OpenAi);
}

#[laravel::test(app = support::anthropic)]
async fn failover_is_only_for_unavailable_providers() {
    let _http = client::fake()
        .with(
            ANTHROPIC,
            client::response().status(400).json(json!({
                "type": "error", "error": { "type": "invalid_request_error", "message": "Bad" },
            })),
        )
        .with(OPENAI, gpt("Never sent."));

    let error = ai::agent("")
        .failover([Provider::OpenAi])
        .prompt("Hi")
        .await
        .unwrap_err();

    assert!(matches!(ai_error(&error), ai::Error::Api { status: Some(400), .. }));
}

#[laravel::test(app = support::anthropic)]
async fn a_prompt_whose_tools_ran_doesnt_start_over_elsewhere() {
    let call = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{ "type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": { "city": "Paris" } }],
        "stop_reason": "tool_use", "usage": { "input_tokens": 1, "output_tokens": 1 },
    });
    let _http = client::fake()
        .with(ANTHROPIC, client::sequence().push(call).push(overloaded(529)))
        .with(OPENAI, gpt("Never sent."));

    struct Failing;
    impl Agent for Failing {
        fn instructions(&self) -> String {
            WeatherAgent.instructions()
        }
        fn tools(&self) -> ai::Tools {
            WeatherAgent.tools()
        }
        fn failover(&self) -> Vec<Provider> {
            vec![Provider::OpenAi]
        }
    }

    let error = Failing.prompt("Weather?").await.unwrap_err();

    assert!(matches!(ai_error(&error), ai::Error::Api { status: Some(529), .. }));
}

// Events

#[laravel::test(app = support::anthropic)]
async fn prompts_and_tool_calls_fire_events() {
    let call = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{ "type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": { "city": "Paris" } }],
        "stop_reason": "tool_use", "usage": { "input_tokens": 1, "output_tokens": 1 },
    });
    let _http = client::fake().with(ANTHROPIC, client::sequence().push(call).push(claude("Sunny.")));
    let events = event::fake();

    WeatherAgent.prompt("Weather in Paris?").await.unwrap();

    let prompting = events.dispatched::<PromptingAgent>();
    let invocation = prompting[0].invocation;
    assert_eq!(prompting[0].agent, std::any::type_name::<WeatherAgent>());
    assert_eq!(prompting[0].prompt, "Weather in Paris?");
    events.assert_dispatched_where::<InvokingTool>(|event| {
        event.invocation == invocation && event.call.name == "get_weather"
    });
    events.assert_dispatched_where::<ToolInvoked>(|event| {
        event.invocation == invocation && event.result.output.contains("Paris")
    });
    events.assert_dispatched_where::<AgentPrompted>(|event| {
        event.invocation == invocation && event.response.text == "Sunny."
    });
    events.assert_not_dispatched::<AgentFailedOver>();
}

#[laravel::test(app = support::anthropic)]
async fn the_fake_fires_prompt_events_too(app: Application) {
    app.swap(Ai::fake().respond("Hi"));
    let events = event::fake();

    ai::agent("").prompt("Hello").await.unwrap();

    events.assert_dispatched_times::<PromptingAgent>(1);
    events.assert_dispatched_where::<AgentPrompted>(|event| event.response.text == "Hi");
}
