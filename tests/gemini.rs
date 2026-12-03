mod support;

use ai::{Agent, FinishReason, Message, Provider, StreamEvent, Usage};
use laravel::http::client;
use laravel::stream::TryStreamExt;
use serde_json::{Value, json};
use support::{WeatherAgent, ai_error, city_schema, sse};

const URL: &str = "generativelanguage.googleapis.com/v1beta/interactions*";

fn interaction(status: &str, steps: Value, usage: Value) -> Value {
    json!({ "id": "int_1", "model": "gemini-4-hydrogen", "status": status, "steps": steps, "usage": usage })
}

fn output(text: &str) -> Value {
    json!({ "type": "model_output", "content": [{ "type": "text", "text": text }] })
}

fn user_input(text: &str) -> Value {
    json!({ "type": "user_input", "content": [{ "type": "text", "text": text }] })
}

#[laravel::test(app = support::gemini)]
async fn prompts_through_the_interactions_api() {
    let steps = json!([user_input("Hi"), { "type": "thought", "signature": "sig-1" }, output("Hello")]);
    let usage = json!({ "total_input_tokens": 8, "total_output_tokens": 2, "total_thought_tokens": 4 });
    let http = client::fake()
        .with(URL, interaction("completed", steps, usage))
        .prevent_stray_requests();

    let response = ai::agent("Be brief.")
        .messages([Message::user("I'm Ada."), Message::assistant("Hi, Ada!")])
        .prompt("Hi")
        .await
        .unwrap();

    assert_eq!(response.text, "Hello");
    assert_eq!(response.provider, Provider::Gemini);
    assert_eq!(response.model, "gemini-4-hydrogen");
    assert_eq!(response.finish_reason, FinishReason::Stop);
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 8,
            output_tokens: 6
        }
    );

    http.assert_sent(|request| {
        request.url() == "https://generativelanguage.googleapis.com/v1beta/interactions"
            && request.has_header("x-goog-api-key", "gemini-key")
            && request.data()
                == json!({
                    "model": "gemini-4-hydrogen",
                    "store": false,
                    "system_instruction": "Be brief.",
                    "input": [user_input("I'm Ada."), output("Hi, Ada!"), user_input("Hi")],
                })
    });
}

#[laravel::test(app = support::gemini)]
async fn runs_tools_and_replays_thoughts() {
    let thought =
        json!({ "type": "thought", "signature": "sig-1", "summary": [{ "type": "text", "text": "Weather." }] });
    let call =
        json!({ "type": "function_call", "id": "call_1", "name": "get_weather", "arguments": { "city": "Paris" } });
    let http = client::fake().with(
        URL,
        client::sequence()
            .push(interaction(
                "requires_action",
                json!([user_input("Weather?"), thought, call]),
                json!({ "total_input_tokens": 5, "total_output_tokens": 5 }),
            ))
            .push(interaction(
                "completed",
                json!([output("Sunny.")]),
                json!({ "total_input_tokens": 9, "total_output_tokens": 2 }),
            )),
    );

    let response = WeatherAgent.prompt("Weather?").await.unwrap();
    assert_eq!(response.text, "Sunny.");
    assert_eq!(response.tool_calls[0].input, json!({ "city": "Paris" }));
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 14,
            output_tokens: 7
        }
    );

    let sent = http.sent();
    assert_eq!(
        sent[0].data()["tools"],
        json!([{ "type": "function", "name": "get_weather", "description": "Get the weather in a city.", "parameters": city_schema() }])
    );
    assert_eq!(
        sent[1].data()["input"],
        json!([
            user_input("Weather?"),
            thought,
            call,
            {
                "type": "function_result",
                "name": "get_weather",
                "call_id": "call_1",
                "result": [{ "type": "text", "text": "Sunny in Paris" }],
            },
        ])
    );
}

#[laravel::test(app = support::gemini)]
async fn agents_set_the_output_token_limit() {
    let http = client::fake().with(URL, interaction("completed", json!([output("Ok")]), json!({})));

    ai::agent("").max_tokens(256).prompt("Hi").await.unwrap();

    http.assert_sent(|request| request.data()["generation_config"] == json!({ "max_output_tokens": 256 }));
}

#[laravel::test(app = support::gemini)]
async fn reports_why_the_model_stopped() {
    let blocked = json!({
        "model": "gemini-4-hydrogen",
        "status": "failed",
        "errors": [{ "code": "SAFETY", "message": "The response was blocked." }],
        "steps": [],
    });
    let _http = client::fake().with(
        URL,
        client::sequence()
            .push(interaction("incomplete", json!([output("Once upon")]), json!({})))
            .push(blocked),
    );

    assert_eq!(
        ai::agent("").prompt("Story").await.unwrap().finish_reason,
        FinishReason::Length
    );
    assert_eq!(
        ai::agent("").prompt("Bad").await.unwrap().finish_reason,
        FinishReason::Refusal
    );
}

#[laravel::test(app = support::gemini)]
async fn returns_api_errors() {
    let _http = client::fake().with(
        URL,
        client::sequence()
            .push(client::response().status(400).json(json!({
                "error": { "code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT" },
            })))
            .push(json!({
                "status": "failed",
                "errors": [{ "code": "INTERNAL", "message": "The model crashed." }],
                "steps": [],
            })),
    );

    let error = ai::agent("").prompt("Hi").await.unwrap_err();
    assert!(matches!(
        ai_error(&error),
        ai::Error::Api { provider: Provider::Gemini, status: Some(400), kind, message }
            if kind == "INVALID_ARGUMENT" && message == "API key not valid."
    ));

    let error = ai::agent("").prompt("Hi").await.unwrap_err();
    assert!(matches!(ai_error(&error), ai::Error::Api { kind, .. } if kind == "INTERNAL"));
}

#[laravel::test(app = support::gemini)]
async fn streams_text_thoughts_and_tool_calls() {
    let completed = |usage: Value| json!({ "event_type": "interaction.completed", "interaction": { "status": "completed", "model": "gemini-4-hydrogen", "usage": usage } });
    let tool_step = [
        json!({ "event_type": "step.start", "index": 0, "step": { "type": "thought" } }),
        json!({ "event_type": "step.delta", "index": 0, "delta": { "type": "thought_summary", "content": { "text": "Look it " } } }),
        json!({ "event_type": "step.delta", "index": 0, "delta": { "type": "thought_summary", "content": { "text": "up." }, "signature": "sig-1" } }),
        json!({ "event_type": "step.start", "index": 1, "step": { "type": "function_call", "id": "call_1", "name": "get_weather" } }),
        json!({ "event_type": "step.delta", "index": 1, "delta": { "type": "arguments_delta", "arguments": "{\"city\": " } }),
        json!({ "event_type": "step.delta", "index": 1, "delta": { "type": "arguments_delta", "arguments": "\"Rome\"}" } }),
        completed(json!({ "total_input_tokens": 5, "total_output_tokens": 3 })),
    ];
    let text_step = [
        json!({ "event_type": "step.start", "index": 0, "step": { "type": "model_output" } }),
        json!({ "event_type": "step.delta", "index": 0, "delta": { "type": "text", "text": "Sun" } }),
        json!({ "event_type": "step.delta", "index": 0, "delta": { "type": "text", "text": "ny." } }),
        completed(json!({ "total_input_tokens": 7, "total_output_tokens": 2 })),
    ];
    let http = client::fake().with(URL, client::sequence().push(sse(&tool_step)).push(sse(&text_step)));

    let events: Vec<StreamEvent> = WeatherAgent
        .prompt("Weather?")
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let [
        StreamEvent::ToolCall(call),
        StreamEvent::ToolResult(result),
        StreamEvent::TextDelta(sun),
        StreamEvent::TextDelta(ny),
        StreamEvent::Finished(response),
    ] = &events[..]
    else {
        panic!("unexpected events: {events:#?}");
    };
    assert_eq!(call.input, json!({ "city": "Rome" }));
    assert_eq!(result.output, "Sunny in Rome");
    assert_eq!(format!("{sun}{ny}"), "Sunny.");
    assert_eq!(response.text, "Sunny.");
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 12,
            output_tokens: 5
        }
    );

    let sent = http.sent();
    assert_eq!(
        sent[0].url(),
        "https://generativelanguage.googleapis.com/v1beta/interactions?alt=sse"
    );
    assert_eq!(sent[0].data()["stream"], true);
    assert_eq!(
        sent[1].data()["input"][1],
        json!({ "type": "thought", "signature": "sig-1", "summary": [{ "type": "text", "text": "Look it up." }] })
    );
    assert_eq!(
        sent[1].data()["input"][2],
        json!({ "type": "function_call", "id": "call_1", "name": "get_weather", "arguments": { "city": "Rome" } })
    );
}

#[laravel::test(app = support::gemini)]
async fn stream_failures_are_errors() {
    let _http = client::fake().with(
        URL,
        client::sequence()
            .push(sse(&[json!({ "event_type": "error", "error": { "code": "RESOURCE_EXHAUSTED", "message": "Quota exceeded." } })]))
            .push(sse(&[json!({ "event_type": "step.delta", "index": 0, "delta": { "type": "text", "text": "Hel" } })])),
    );

    let error = ai::agent("")
        .prompt("Hi")
        .stream()
        .await
        .unwrap()
        .response()
        .await
        .unwrap_err();
    assert!(matches!(ai_error(&error), ai::Error::Api { kind, .. } if kind == "RESOURCE_EXHAUSTED"));

    let error = ai::agent("")
        .prompt("Hi")
        .stream()
        .await
        .unwrap()
        .response()
        .await
        .unwrap_err();
    assert!(matches!(
        ai_error(&error),
        ai::Error::UnexpectedResponse {
            provider: Provider::Gemini,
            ..
        }
    ));
}
