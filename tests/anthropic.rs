mod support;

use ai::{Agent, FinishReason, Message, Provider, StreamEvent, ToolCall, ToolResult, Tools, Usage};
use laravel::http::client;
use laravel::stream::TryStreamExt;
use serde_json::{Value, json};
use support::{BrokenWeather, WeatherAgent, ai_error, city_schema, sse};

const URL: &str = "api.anthropic.com/v1/messages";

fn message(content: Value, stop_reason: &str, input_tokens: u64, output_tokens: u64) -> Value {
    json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "usage": { "input_tokens": input_tokens, "output_tokens": output_tokens },
    })
}

fn weather_call(id: &str, input: Value) -> Value {
    json!({ "type": "tool_use", "id": id, "name": "get_weather", "input": input })
}

#[laravel::test(app = support::anthropic)]
async fn prompts_through_the_messages_api() {
    let content = json!([
        { "type": "thinking", "thinking": "", "signature": "sig" },
        { "type": "text", "text": "Hello" },
        { "type": "text", "text": " there" },
    ]);
    let http = client::fake()
        .with(URL, message(content, "end_turn", 12, 5))
        .prevent_stray_requests();

    let response = ai::agent("Be brief.").prompt("Hi").await.unwrap();

    assert_eq!(response.text, "Hello there");
    assert_eq!(response.to_string(), "Hello there");
    assert_eq!(response.provider, Provider::Anthropic);
    assert_eq!(response.model, "claude-opus-5-5");
    assert_eq!(response.finish_reason, FinishReason::Stop);
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 12,
            output_tokens: 5
        }
    );
    assert!(response.tool_calls.is_empty());

    http.assert_sent(|request| {
        request.url() == "https://api.anthropic.com/v1/messages"
            && request.has_header("x-api-key", "anthropic-key")
            && request.has_header("anthropic-version", "2026-10-21")
            && request.data()
                == json!({
                    "model": "claude-opus-5-5",
                    "max_tokens": 16000,
                    "system": "Be brief.",
                    "messages": [{ "role": "user", "content": "Hi" }],
                })
    });
}

#[laravel::test(app = support::anthropic)]
async fn continues_a_conversation() {
    let http = client::fake().with(
        URL,
        message(json!([{ "type": "text", "text": "Ada." }]), "end_turn", 1, 1),
    );

    ai::agent("")
        .messages([
            Message::user("My name is Ada."),
            Message::assistant("Hello, Ada!"),
            Message::user("  "),
        ])
        .prompt("What's my name?")
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.data()
            == json!({
                "model": "claude-opus-5-5",
                "max_tokens": 16000,
                "messages": [
                    { "role": "user", "content": "My name is Ada." },
                    { "role": "assistant", "content": "Hello, Ada!" },
                    { "role": "user", "content": "What's my name?" },
                ],
            })
    });
}

#[laravel::test(app = support::anthropic)]
async fn agents_and_prompts_choose_the_model_and_token_limit() {
    struct Haiku;

    impl Agent for Haiku {
        fn instructions(&self) -> String {
            "Write haiku.".into()
        }

        fn model(&self) -> Option<String> {
            Some("claude-haiku-5-5".into())
        }

        fn max_tokens(&self) -> Option<u32> {
            Some(1024)
        }
    }

    let http = client::fake().with(
        URL,
        message(json!([{ "type": "text", "text": "Ok" }]), "end_turn", 1, 1),
    );

    Haiku.prompt("One").await.unwrap();
    Haiku.prompt("Two").model("claude-sonnet-5-5").await.unwrap();

    http.assert_sent(|request| request.data()["model"] == "claude-haiku-5-5" && request.data()["max_tokens"] == 1024);
    http.assert_sent(|request| request.data()["model"] == "claude-sonnet-5-5");
}

#[laravel::test(app = support::anthropic)]
async fn runs_tools_until_the_model_answers() {
    let first = json!([
        { "type": "thinking", "thinking": "The user wants weather.", "signature": "sig-1" },
        { "type": "text", "text": "Let me check." },
        weather_call("toolu_1", json!({ "city": "Paris" })),
    ]);
    let http = client::fake().with(
        URL,
        client::sequence()
            .push(message(first.clone(), "tool_use", 10, 20))
            .push(message(
                json!([{ "type": "text", "text": "It's sunny in Paris." }]),
                "end_turn",
                30,
                5,
            )),
    );

    let response = WeatherAgent.prompt("Weather in Paris?").await.unwrap();

    assert_eq!(response.text, "It's sunny in Paris.");
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 40,
            output_tokens: 25
        }
    );
    assert_eq!(
        response.tool_calls,
        [ToolCall {
            id: "toolu_1".into(),
            name: "get_weather".into(),
            input: json!({ "city": "Paris" }),
        }]
    );
    assert_eq!(
        response.tool_results,
        [ToolResult {
            id: "toolu_1".into(),
            name: "get_weather".into(),
            output: "Sunny in Paris".into(),
            is_error: false,
        }]
    );

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    assert_eq!(
        sent[0].data()["tools"],
        json!([{ "name": "get_weather", "description": "Get the weather in a city.", "input_schema": city_schema() }])
    );
    assert_eq!(
        sent[1].data()["messages"],
        json!([
            { "role": "user", "content": "Weather in Paris?" },
            { "role": "assistant", "content": first },
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny in Paris" },
            ] },
        ])
    );
}

#[laravel::test(app = support::anthropic)]
async fn tells_the_model_about_invalid_input_and_unknown_tools() {
    let calls = json!([
        weather_call("toolu_1", json!({ "town": "Paris" })),
        { "type": "tool_use", "id": "toolu_2", "name": "launch_rockets", "input": {} },
    ]);
    let http = client::fake().with(
        URL,
        client::sequence().push(message(calls, "tool_use", 1, 1)).push(message(
            json!([{ "type": "text", "text": "Sorry." }]),
            "end_turn",
            1,
            1,
        )),
    );

    let response = WeatherAgent.prompt("Weather?").await.unwrap();

    assert!(response.tool_results.iter().all(|result| result.is_error));
    assert!(response.tool_results[0].output.contains("missing field `city`"));
    assert_eq!(
        response.tool_results[1].output,
        "There is no tool named `launch_rockets`."
    );

    let results = &http.sent()[1].data()["messages"][2]["content"];
    assert_eq!(results.as_array().unwrap().len(), 2);
    assert_eq!(results[0]["tool_use_id"], "toolu_1");
    assert_eq!(results[0]["is_error"], true);
    assert_eq!(results[1]["tool_use_id"], "toolu_2");
    assert_eq!(results[1]["is_error"], true);
}

#[laravel::test(app = support::anthropic)]
async fn a_failing_tool_ends_the_prompt() {
    let http = client::fake().with(
        URL,
        message(
            json!([{ "type": "tool_use", "id": "toolu_1", "name": "broken_weather", "input": { "city": "Oslo" } }]),
            "tool_use",
            1,
            1,
        ),
    );

    let error = ai::agent("")
        .tools(Tools::new().tool(BrokenWeather))
        .prompt("Weather?")
        .await
        .unwrap_err();

    assert!(error.to_string().contains("the weather service is down"));
    http.assert_sent_count(1);
}

#[laravel::test(app = support::anthropic)]
async fn stops_after_the_step_limit() {
    let http = client::fake().with(
        URL,
        message(
            json!([weather_call("toolu_1", json!({ "city": "Rome" }))]),
            "tool_use",
            1,
            1,
        ),
    );

    let error = ai::agent("")
        .tools(Tools::new().tool(support::GetWeather))
        .max_steps(2)
        .prompt("Weather?")
        .await
        .unwrap_err();

    assert!(matches!(ai_error(&error), ai::Error::TooManySteps(2)));
    http.assert_sent_count(2);
}

#[laravel::test(app = support::anthropic)]
async fn reports_why_the_model_stopped() {
    let _http = client::fake().with(
        URL,
        client::sequence()
            .push(message(
                json!([{ "type": "text", "text": "Once upon" }]),
                "max_tokens",
                1,
                1,
            ))
            .push(message(json!([]), "refusal", 1, 0)),
    );

    let agent = ai::agent("");

    assert_eq!(agent.prompt("Story").await.unwrap().finish_reason, FinishReason::Length);
    assert_eq!(
        agent.prompt("Something bad").await.unwrap().finish_reason,
        FinishReason::Refusal
    );
}

#[laravel::test(app = support::anthropic)]
async fn returns_api_errors() {
    let _http = client::fake().with(
        URL,
        client::response().status(400).json(json!({
            "type": "error",
            "error": { "type": "invalid_request_error", "message": "max_tokens: too large" },
        })),
    );

    let error = ai::agent("").prompt("Hi").await.unwrap_err();

    match ai_error(&error) {
        ai::Error::Api {
            provider,
            status,
            kind,
            message,
        } => {
            assert_eq!(*provider, Provider::Anthropic);
            assert_eq!(*status, Some(400));
            assert_eq!(kind, "invalid_request_error");
            assert_eq!(message, "max_tokens: too large");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(
        error.to_string(),
        "anthropic returned an error (400): max_tokens: too large"
    );
}

#[laravel::test(app = support::anthropic)]
async fn returns_unreadable_responses_as_errors() {
    let _http = client::fake().with(URL, "<html>Bad gateway</html>");

    let error = ai::agent("").prompt("Hi").await.unwrap_err();

    assert!(matches!(
        ai_error(&error),
        ai::Error::UnexpectedResponse {
            provider: Provider::Anthropic,
            ..
        }
    ));
}

#[laravel::test(app = support::without_keys)]
async fn requires_an_api_key() {
    let http = client::fake();

    let error = ai::agent("").prompt("Hi").await.unwrap_err();

    assert!(matches!(
        ai_error(&error),
        ai::Error::MissingKey {
            provider: Provider::Anthropic,
            variable: "ANTHROPIC_API_KEY",
        }
    ));
    http.assert_nothing_sent();
}

fn text_stream(text: &[&str], stop_reason: &str) -> Vec<Value> {
    let mut events = vec![
        json!({ "type": "message_start", "message": message(json!([]), "", 12, 1) }),
        json!({ "type": "ping" }),
        json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } }),
    ];
    events.extend(text.iter().map(
        |text| json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": text } }),
    ));
    events.extend([
        json!({ "type": "content_block_stop", "index": 0 }),
        json!({ "type": "message_delta", "delta": { "stop_reason": stop_reason }, "usage": { "output_tokens": 7 } }),
        json!({ "type": "message_stop" }),
    ]);
    events
}

#[laravel::test(app = support::anthropic)]
async fn streams_the_reply() {
    let http = client::fake().with(URL, sse(&text_stream(&["Hel", "lo"], "end_turn")));

    let events: Vec<StreamEvent> = ai::agent("Be brief.")
        .prompt("Hi")
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let [
        StreamEvent::TextDelta(first),
        StreamEvent::TextDelta(second),
        StreamEvent::Finished(response),
    ] = &events[..]
    else {
        panic!("unexpected events: {events:#?}");
    };
    assert_eq!((first.as_str(), second.as_str()), ("Hel", "lo"));
    assert_eq!(response.text, "Hello");
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 12,
            output_tokens: 7
        }
    );
    assert_eq!(response.finish_reason, FinishReason::Stop);

    http.assert_sent(|request| request.data()["stream"] == true && request.data()["max_tokens"] == 16000);
}

#[laravel::test(app = support::anthropic)]
async fn streams_tool_calls_and_replays_thinking() {
    let tool_step = [
        json!({ "type": "message_start", "message": message(json!([]), "", 10, 1) }),
        json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "thinking", "thinking": "" } }),
        json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "thinking_delta", "thinking": "Weather " } }),
        json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "thinking_delta", "thinking": "lookup." } }),
        json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "signature_delta", "signature": "sig-1" } }),
        json!({ "type": "content_block_stop", "index": 0 }),
        json!({ "type": "content_block_start", "index": 1, "content_block": weather_call("toolu_1", json!({})) }),
        json!({ "type": "content_block_delta", "index": 1, "delta": { "type": "input_json_delta", "partial_json": "{\"city\": " } }),
        json!({ "type": "content_block_delta", "index": 1, "delta": { "type": "input_json_delta", "partial_json": "\"Paris\"}" } }),
        json!({ "type": "content_block_stop", "index": 1 }),
        json!({ "type": "message_delta", "delta": { "stop_reason": "tool_use" }, "usage": { "output_tokens": 15 } }),
        json!({ "type": "message_stop" }),
    ];
    let http = client::fake().with(
        URL,
        client::sequence()
            .push(sse(&tool_step))
            .push(sse(&text_stream(&["Sunny!"], "end_turn"))),
    );

    let stream = WeatherAgent.prompt("Weather in Paris?").stream().await.unwrap();
    let events: Vec<StreamEvent> = stream.try_collect().await.unwrap();

    let [
        StreamEvent::ToolCall(call),
        StreamEvent::ToolResult(result),
        StreamEvent::TextDelta(text),
        StreamEvent::Finished(response),
    ] = &events[..]
    else {
        panic!("unexpected events: {events:#?}");
    };
    assert_eq!(call.input, json!({ "city": "Paris" }));
    assert_eq!(result.output, "Sunny in Paris");
    assert_eq!(text, "Sunny!");
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 22,
            output_tokens: 22
        }
    );
    assert_eq!(response.tool_calls, std::slice::from_ref(call));

    assert_eq!(
        http.sent()[1].data()["messages"][1],
        json!({ "role": "assistant", "content": [
            { "type": "thinking", "thinking": "Weather lookup.", "signature": "sig-1" },
            weather_call("toolu_1", json!({ "city": "Paris" })),
        ] })
    );
}

#[laravel::test(app = support::anthropic)]
async fn streams_errors() {
    let _http = client::fake().with(
        URL,
        client::sequence()
            .push(sse(&[
                json!({ "type": "message_start", "message": message(json!([]), "", 1, 1) }),
                json!({ "type": "error", "error": { "type": "overloaded_error", "message": "Overloaded" } }),
            ]))
            .push(client::response().status(529).json(json!({
                "type": "error",
                "error": { "type": "overloaded_error", "message": "Overloaded" },
            }))),
    );

    let agent = ai::agent("");

    let mut stream = agent.prompt("Hi").stream().await.unwrap();
    let error = stream.try_next().await.unwrap_err();
    assert!(matches!(ai_error(&error), ai::Error::Api { status: None, kind, .. } if kind == "overloaded_error"));

    let error = agent.prompt("Hi").stream().await.unwrap().response().await.unwrap_err();
    assert!(matches!(ai_error(&error), ai::Error::Api { status: Some(529), .. }));
}
