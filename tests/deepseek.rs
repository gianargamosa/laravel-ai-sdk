mod support;

use ai::{Agent, FinishReason, Provider, StreamEvent, Usage};
use laravel::http::client;
use laravel::stream::TryStreamExt;
use serde_json::{Value, json};
use support::{WeatherAgent, ai_error, city_schema, sse};

const URL: &str = "api.deepseek.com/v1/chat/completions";

fn completion(message: Value, finish_reason: &str, prompt_tokens: u64, completion_tokens: u64) -> Value {
    json!({
        "id": "chat_1",
        "object": "chat.completion",
        "model": "deepseek-flash",
        "choices": [{ "index": 0, "message": message, "finish_reason": finish_reason }],
        "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens },
    })
}

fn reply(text: &str) -> Value {
    json!({ "role": "assistant", "content": text })
}

#[laravel::test(app = support::deepseek)]
async fn prompts_through_chat_completions() {
    let http = client::fake()
        .with(URL, completion(reply("Hello"), "stop", 7, 2))
        .prevent_stray_requests();

    let response = ai::agent("Be brief.").prompt("Hi").await.unwrap();

    assert_eq!(response.text, "Hello");
    assert_eq!(response.provider, Provider::DeepSeek);
    assert_eq!(response.model, "deepseek-flash");
    assert_eq!(response.finish_reason, FinishReason::Stop);
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 7,
            output_tokens: 2
        }
    );

    http.assert_sent(|request| {
        request.url() == "https://api.deepseek.com/v1/chat/completions"
            && request.has_header("authorization", "Bearer deepseek-key")
            && request.data()
                == json!({
                    "model": "deepseek-flash",
                    "messages": [
                        { "role": "system", "content": "Be brief." },
                        { "role": "user", "content": "Hi" },
                    ],
                })
    });
}

#[laravel::test(app = support::deepseek)]
async fn runs_tools_and_replays_reasoning() {
    let calling = json!({
        "role": "assistant",
        "content": "",
        "reasoning_content": "I should look up the weather.",
        "tool_calls": [{ "id": "call_1", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Lima\"}" } }],
    });
    let http = client::fake().with(
        URL,
        client::sequence()
            .push(completion(calling.clone(), "tool_calls", 10, 20))
            .push(completion(reply("Sunny in Lima."), "stop", 30, 5)),
    );

    let response = WeatherAgent.prompt("Weather in Lima?").await.unwrap();

    assert_eq!(response.text, "Sunny in Lima.");
    assert_eq!(response.tool_results[0].output, "Sunny in Lima");
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 40,
            output_tokens: 25
        }
    );

    let sent = http.sent();
    assert_eq!(
        sent[0].data()["tools"],
        json!([{
            "type": "function",
            "function": { "name": "get_weather", "description": "Get the weather in a city.", "parameters": city_schema() },
        }])
    );
    assert_eq!(sent[0].data()["tool_choice"], "auto");
    assert_eq!(
        sent[1].data()["messages"],
        json!([
            { "role": "system", "content": "You report the weather." },
            { "role": "user", "content": "Weather in Lima?" },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": calling["tool_calls"],
                "reasoning_content": "I should look up the weather.",
            },
            { "role": "tool", "tool_call_id": "call_1", "content": "Sunny in Lima" },
        ])
    );
}

#[laravel::test(app = support::deepseek)]
async fn sends_empty_reasoning_with_tool_calls_that_had_none() {
    let calling = json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{ "id": "call_1", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Lima\"}" } }],
    });
    let http = client::fake().with(
        URL,
        client::sequence()
            .push(completion(calling, "tool_calls", 1, 1))
            .push(completion(reply("Sunny."), "stop", 1, 1)),
    );

    WeatherAgent.prompt("Weather?").await.unwrap();

    let assistant = &http.sent()[1].data()["messages"][2];
    assert_eq!(assistant["content"], Value::Null);
    assert_eq!(assistant["reasoning_content"], "");
}

#[laravel::test(app = support::deepseek)]
async fn reports_why_the_model_stopped_and_errors() {
    let _http = client::fake().with(
        URL,
        client::sequence()
            .push(completion(reply("Once"), "length", 1, 1))
            .push(completion(reply(""), "content_filter", 1, 1))
            .push(completion(reply(""), "insufficient_system_resource", 1, 1))
            .push(client::response().status(402).json(json!({
                "error": { "message": "Insufficient Balance", "type": "unknown_error", "param": null, "code": "invalid_request_error" },
            }))),
    );

    let agent = ai::agent("").max_tokens(64);

    assert_eq!(agent.prompt("Story").await.unwrap().finish_reason, FinishReason::Length);
    assert_eq!(agent.prompt("Bad").await.unwrap().finish_reason, FinishReason::Refusal);
    assert_eq!(
        agent.prompt("Busy").await.unwrap().finish_reason,
        FinishReason::Other("insufficient_system_resource".into())
    );

    let error = agent.prompt("Hi").await.unwrap_err();
    assert!(matches!(
        ai_error(&error),
        ai::Error::Api { provider: Provider::DeepSeek, status: Some(402), message, .. } if message == "Insufficient Balance"
    ));
}

#[laravel::test(app = support::deepseek)]
async fn sets_the_completion_token_limit() {
    let http = client::fake().with(URL, completion(reply("Ok"), "stop", 1, 1));

    ai::agent("").max_tokens(64).prompt("Hi").await.unwrap();

    http.assert_sent(|request| {
        request.data()["max_completion_tokens"] == 64 && request.data().get("messages").is_some()
    });
}

#[laravel::test(app = support::deepseek)]
async fn streams_text_reasoning_and_tool_calls() {
    let chunk = |delta: Value, finish_reason: Value| json!({ "model": "deepseek-flash", "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }] });
    let usage = |prompt: u64, completion: u64| json!({ "model": "deepseek-flash", "choices": [], "usage": { "prompt_tokens": prompt, "completion_tokens": completion } });
    let tool_step = [
        chunk(
            json!({ "role": "assistant", "reasoning_content": "Weather " }),
            Value::Null,
        ),
        chunk(json!({ "reasoning_content": "lookup." }), Value::Null),
        chunk(
            json!({ "tool_calls": [{ "index": 0, "id": "call_1", "type": "function", "function": { "name": "get_weather", "arguments": "" } }] }),
            Value::Null,
        ),
        chunk(
            json!({ "tool_calls": [{ "index": 0, "function": { "arguments": "{\"city\":" } }] }),
            Value::Null,
        ),
        chunk(
            json!({ "tool_calls": [{ "index": 0, "function": { "arguments": "\"Kyiv\"}" } }] }),
            json!("tool_calls"),
        ),
        usage(4, 6),
    ];
    let text_step = [
        chunk(json!({ "role": "assistant", "content": "" }), Value::Null),
        chunk(json!({ "content": "Sun" }), Value::Null),
        chunk(json!({ "content": "ny." }), json!("stop")),
        usage(9, 2),
    ];
    let text_body = client::response().header("content-type", "text/event-stream").body(
        text_step
            .iter()
            .map(|event| format!("data: {event}\n\n"))
            .collect::<String>()
            + "data: [DONE]\n\n",
    );
    let http = client::fake().with(URL, client::sequence().push(sse(&tool_step)).push(text_body));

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
    assert_eq!(call.input, json!({ "city": "Kyiv" }));
    assert_eq!(result.output, "Sunny in Kyiv");
    assert_eq!(format!("{sun}{ny}"), "Sunny.");
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 13,
            output_tokens: 8
        }
    );

    let sent = http.sent();
    assert_eq!(sent[0].data()["stream"], true);
    assert_eq!(sent[0].data()["stream_options"], json!({ "include_usage": true }));
    assert_eq!(
        sent[1].data()["messages"][2],
        json!({
            "role": "assistant",
            "content": "",
            "reasoning_content": "Weather lookup.",
            "tool_calls": [{ "id": "call_1", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Kyiv\"}" } }],
        })
    );
}

#[laravel::test(app = support::deepseek)]
async fn streams_errors() {
    let _http = client::fake().with(
        URL,
        sse(&[json!({ "error": { "message": "Server busy", "type": "server_error" } })]),
    );

    let error = ai::agent("")
        .prompt("Hi")
        .stream()
        .await
        .unwrap()
        .response()
        .await
        .unwrap_err();

    assert!(matches!(ai_error(&error), ai::Error::Api { kind, .. } if kind == "server_error"));
}
