mod support;

use ai::{Agent, FinishReason, Provider, StreamEvent, Usage};
use laravel::http::client;
use laravel::stream::TryStreamExt;
use serde_json::{Value, json};
use support::{WeatherAgent, ai_error, city_schema, sse};

const URL: &str = "api.openai.com/v1/responses";

fn response(output: Value, input_tokens: u64, output_tokens: u64) -> Value {
    json!({
        "id": "resp_1",
        "object": "response",
        "model": "gpt-6.2-sol",
        "status": "completed",
        "error": null,
        "output": output,
        "usage": { "input_tokens": input_tokens, "output_tokens": output_tokens },
    })
}

fn text(text: &str) -> Value {
    json!({
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{ "type": "output_text", "text": text, "annotations": [] }],
    })
}

fn weather_call(arguments: &str) -> Value {
    json!({ "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "get_weather", "arguments": arguments })
}

#[laravel::test(app = support::openai)]
async fn prompts_through_the_responses_api() {
    let output = json!([{ "type": "reasoning", "id": "rs_1", "summary": [] }, text("Hello")]);
    let http = client::fake()
        .with(URL, response(output, 9, 3))
        .prevent_stray_requests();

    let response = ai::agent("Be brief.").prompt("Hi").await.unwrap();

    assert_eq!(response.text, "Hello");
    assert_eq!(response.provider, Provider::OpenAi);
    assert_eq!(response.model, "gpt-6.2-sol");
    assert_eq!(response.finish_reason, FinishReason::Stop);
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 9,
            output_tokens: 3
        }
    );

    http.assert_sent(|request| {
        request.url() == "https://api.openai.com/v1/responses"
            && request.has_header("authorization", "Bearer openai-key")
            && request.data()
                == json!({
                    "model": "gpt-6.2-sol",
                    "instructions": "Be brief.",
                    "input": [{ "role": "user", "content": "Hi" }],
                })
    });
}

#[laravel::test(app = support::openai)]
async fn runs_tools_and_replays_the_output() {
    let first = json!([{ "type": "reasoning", "id": "rs_1", "summary": [] }, weather_call("{\"city\":\"Paris\"}")]);
    let http = client::fake().with(
        URL,
        client::sequence().push(response(first.clone(), 10, 20)).push(response(
            json!([text("Sunny in Paris.")]),
            30,
            5,
        )),
    );

    let response = WeatherAgent.prompt("Weather in Paris?").await.unwrap();

    assert_eq!(response.text, "Sunny in Paris.");
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 40,
            output_tokens: 25
        }
    );
    assert_eq!(response.tool_calls[0].id, "call_1");
    assert_eq!(response.tool_calls[0].input, json!({ "city": "Paris" }));
    assert_eq!(response.tool_results[0].output, "Sunny in Paris");

    let sent = http.sent();
    assert_eq!(
        sent[0].data()["tools"],
        json!([{
            "type": "function",
            "name": "get_weather",
            "description": "Get the weather in a city.",
            "parameters": city_schema(),
            "strict": false,
        }])
    );
    assert_eq!(
        sent[1].data()["input"],
        json!([
            { "role": "user", "content": "Weather in Paris?" },
            first[0],
            first[1],
            { "type": "function_call_output", "call_id": "call_1", "output": "Sunny in Paris" },
        ])
    );
}

#[laravel::test(app = support::openai)]
async fn malformed_arguments_go_back_as_an_error() {
    let _http = client::fake().with(
        URL,
        client::sequence()
            .push(response(json!([weather_call("{\"city\":")]), 1, 1))
            .push(response(json!([text("Sorry.")]), 1, 1)),
    );

    let response = WeatherAgent.prompt("Weather?").await.unwrap();

    assert_eq!(response.tool_calls[0].input, json!("{\"city\":"));
    assert!(response.tool_results[0].is_error);
}

#[laravel::test(app = support::openai)]
async fn agents_set_the_output_token_limit() {
    let http = client::fake().with(URL, response(json!([text("Ok")]), 1, 1));

    ai::agent("")
        .max_tokens(500)
        .model("gpt-6-luna")
        .prompt("Hi")
        .await
        .unwrap();

    http.assert_sent(|request| request.data()["max_output_tokens"] == 500 && request.data()["model"] == "gpt-6-luna");
}

#[laravel::test(app = support::openai)]
async fn reports_why_the_model_stopped() {
    let incomplete = |reason: &str| {
        json!({
            "model": "gpt-6.2-sol",
            "status": "incomplete",
            "incomplete_details": { "reason": reason },
            "output": [text("Once upon")],
            "usage": {},
        })
    };
    let refusal = json!([{
        "type": "message",
        "role": "assistant",
        "content": [{ "type": "refusal", "refusal": "I can't help with that." }],
    }]);
    let _http = client::fake().with(
        URL,
        client::sequence()
            .push(incomplete("max_output_tokens"))
            .push(incomplete("content_filter"))
            .push(response(refusal, 1, 1)),
    );

    let agent = ai::agent("");

    assert_eq!(agent.prompt("Story").await.unwrap().finish_reason, FinishReason::Length);
    assert_eq!(
        agent.prompt("Story").await.unwrap().finish_reason,
        FinishReason::Refusal
    );

    let refused = agent.prompt("Something bad").await.unwrap();
    assert_eq!(refused.finish_reason, FinishReason::Refusal);
    assert_eq!(refused.text, "I can't help with that.");
}

#[laravel::test(app = support::openai)]
async fn returns_api_errors() {
    let _http = client::fake().with(
        URL,
        client::sequence()
            .push(client::response().status(401).json(json!({
                "error": { "message": "Incorrect API key provided.", "type": null, "code": "invalid_api_key" },
            })))
            .push(json!({
                "model": "gpt-6.2-sol",
                "status": "failed",
                "error": { "code": "server_error", "message": "Something went wrong." },
                "output": [],
            })),
    );

    let error = ai::agent("").prompt("Hi").await.unwrap_err();
    assert!(matches!(
        ai_error(&error),
        ai::Error::Api { provider: Provider::OpenAi, status: Some(401), kind, message }
            if kind == "invalid_api_key" && message == "Incorrect API key provided."
    ));

    let error = ai::agent("").prompt("Hi").await.unwrap_err();
    assert!(matches!(ai_error(&error), ai::Error::Api { status: None, kind, .. } if kind == "server_error"));
}

#[laravel::test(app = support::openai)]
async fn streams_the_reply() {
    let http = client::fake().with(
        URL,
        sse(&[
            json!({ "type": "response.created", "response": { "id": "resp_1", "status": "in_progress" } }),
            json!({ "type": "response.output_text.delta", "delta": "Hel" }),
            json!({ "type": "response.output_text.delta", "delta": "lo" }),
            json!({ "type": "response.completed", "response": response(json!([text("Hello")]), 9, 3) }),
        ]),
    );

    let events: Vec<StreamEvent> = ai::agent("")
        .prompt("Hi")
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    assert_eq!(events[0], StreamEvent::TextDelta("Hel".into()));
    assert_eq!(events[1], StreamEvent::TextDelta("lo".into()));
    let StreamEvent::Finished(response) = &events[2] else {
        panic!("unexpected events: {events:#?}");
    };
    assert_eq!(response.text, "Hello");
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 9,
            output_tokens: 3
        }
    );

    http.assert_sent(|request| request.data()["stream"] == true);
}

#[laravel::test(app = support::openai)]
async fn streams_tool_calls() {
    let _http = client::fake().with(
        URL,
        client::sequence()
            .push(sse(&[json!({
                "type": "response.completed",
                "response": response(json!([weather_call("{\"city\":\"Oslo\"}")]), 5, 5),
            })]))
            .push(sse(&[
                json!({ "type": "response.output_text.delta", "delta": "Sunny." }),
                json!({ "type": "response.completed", "response": response(json!([text("Sunny.")]), 5, 5) }),
            ])),
    );

    let response = WeatherAgent
        .prompt("Weather?")
        .stream()
        .await
        .unwrap()
        .response()
        .await
        .unwrap();

    assert_eq!(response.text, "Sunny.");
    assert_eq!(response.tool_results[0].output, "Sunny in Oslo");
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 10,
            output_tokens: 10
        }
    );
}

#[laravel::test(app = support::openai)]
async fn stream_failures_are_errors() {
    let _http = client::fake().with(
        URL,
        client::sequence()
            .push(sse(&[
                json!({ "type": "error", "code": "rate_limit_exceeded", "message": "Slow down." }),
            ]))
            .push(sse(&[json!({ "type": "response.output_text.delta", "delta": "Hel" })])),
    );

    let error = ai::agent("")
        .prompt("Hi")
        .stream()
        .await
        .unwrap()
        .response()
        .await
        .unwrap_err();
    assert!(
        matches!(ai_error(&error), ai::Error::Api { kind, message, .. } if kind == "rate_limit_exceeded" && message == "Slow down.")
    );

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
            provider: Provider::OpenAi,
            ..
        }
    ));
}
