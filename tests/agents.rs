mod support;

use ai::{AgentResponse, FinishReason, Message, Provider, Role, Tool, Tools, Usage};
use laravel::http::client;
use laravel::testing::prelude::*;
use serde_json::json;
use support::{GetWeather, ai_error};

#[laravel::test(app = support::unknown_provider)]
async fn rejects_an_unknown_default_provider() {
    let http = client::fake();

    let error = ai::agent("").prompt("Hi").await.unwrap_err();

    assert!(matches!(ai_error(&error), ai::Error::UnknownProvider(name) if name == "skynet"));
    http.assert_nothing_sent();
}

#[laravel::test(app = support::anthropic)]
async fn a_prompt_or_agent_may_choose_another_provider() {
    let http = client::fake()
        .with(
            "api.openai.com/*",
            json!({ "model": "gpt-6.2-sol", "status": "completed", "output": [], "usage": {} }),
        )
        .with(
            "generativelanguage.googleapis.com/*",
            json!({ "model": "gemini-4-hydrogen", "status": "completed", "steps": [], "usage": {} }),
        )
        .prevent_stray_requests();

    let openai = ai::agent("").provider(Provider::OpenAi).prompt("Hi").await.unwrap();
    let gemini = ai::agent("")
        .provider(Provider::OpenAi)
        .prompt("Hi")
        .provider(Provider::Gemini)
        .await
        .unwrap();

    assert_eq!(openai.provider, Provider::OpenAi);
    assert_eq!(gemini.provider, Provider::Gemini);
    http.assert_sent_count(2);
}

#[laravel::test(app = support::chat)]
async fn streams_a_reply_from_a_handler(app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        support::sse(&[
            json!({ "type": "message_start", "message": { "model": "claude-opus-5-5", "content": [], "usage": { "input_tokens": 1 } } }),
            json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } }),
            json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": "Hel" } }),
            json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": "lo!" } }),
            json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" }, "usage": { "output_tokens": 2 } }),
        ]),
    );

    app.get("/chat")
        .await
        .assert_ok()
        .assert_see("data: Hel")
        .assert_see("data: lo!");
}

#[test]
fn providers_parse_and_display_their_names() {
    for (name, provider) in [
        ("anthropic", Provider::Anthropic),
        ("openai", Provider::OpenAi),
        ("gemini", Provider::Gemini),
        ("deepseek", Provider::DeepSeek),
    ] {
        assert_eq!(name.parse::<Provider>().unwrap(), provider);
        assert_eq!(provider.to_string(), name);
        assert_eq!(serde_json::to_value(provider).unwrap(), json!(name));
        assert_eq!(serde_json::from_value::<Provider>(json!(name)).unwrap(), provider);
    }

    assert_eq!(" OpenAI ".parse::<Provider>().unwrap(), Provider::OpenAi);
    assert!(matches!(
        "skynet".parse::<Provider>(),
        Err(ai::Error::UnknownProvider(_))
    ));
}

#[test]
fn messages_serialize_for_storage() {
    let history = vec![Message::user("Hi"), Message::assistant("Hello!")];
    let stored = serde_json::to_value(&history).unwrap();

    assert_eq!(
        stored,
        json!([{ "role": "user", "content": "Hi" }, { "role": "assistant", "content": "Hello!" }])
    );
    assert_eq!(serde_json::from_value::<Vec<Message>>(stored).unwrap(), history);
    assert_eq!(history[1].role, Role::Assistant);
}

#[test]
fn usage_adds_up() {
    let mut usage = Usage {
        input_tokens: 3,
        output_tokens: 4,
    };
    usage += Usage {
        input_tokens: 1,
        output_tokens: 2,
    };

    assert_eq!(
        usage,
        Usage {
            input_tokens: 4,
            output_tokens: 6
        }
    );
    assert_eq!(usage.total_tokens(), 10);
    assert_eq!(usage + Usage::default(), usage);
}

#[test]
fn responses_display_as_their_text() {
    let response = AgentResponse {
        text: "Hello!".into(),
        usage: Usage::default(),
        provider: Provider::Anthropic,
        model: "claude-opus-5-5".into(),
        finish_reason: FinishReason::Stop,
        tool_calls: Vec::new(),
        tool_results: Vec::new(),
        citations: Vec::new(),
        conversation: None,
    };

    assert_eq!(response.to_string(), "Hello!");
    assert_eq!(response.message(), Message::assistant("Hello!"));
}

#[test]
fn tools_are_named_after_their_type() {
    struct LookUpOrder;

    impl Tool for LookUpOrder {
        type Input = support::City;

        fn description(&self) -> &str {
            "Look up an order."
        }

        async fn handle(&self, _: support::City) -> laravel::Result<String> {
            Ok(String::new())
        }
    }

    let tools = Tools::new().tool(GetWeather).tool(LookUpOrder);

    assert_eq!(tools.len(), 2);
    assert!(!tools.is_empty());
    assert!(Tools::new().is_empty());
    assert_eq!(tools.names(), ["get_weather", "look_up_order"]);
    assert_eq!(
        format!("{tools:?}"),
        r#"Tools { tools: ["get_weather", "look_up_order"], provider_tools: [] }"#
    );
}
