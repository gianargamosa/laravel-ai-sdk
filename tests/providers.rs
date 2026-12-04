//! Azure OpenAI, Groq, Mistral, Ollama, OpenRouter, and xAI, which share the Responses and Chat
//! Completions gateways with OpenAI and DeepSeek.

mod support;

use ai::{Agent, AiServiceProvider, Document, Image, Provider, Tools, WebFetch, WebSearch};
use laravel::http::client;
use laravel::testing::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use support::{WeatherAgent, ai_error};

fn app(provider: &'static str) -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([
            ("AI_PROVIDER", provider),
            ("AZURE_OPENAI_API_KEY", "azure-key"),
            ("AZURE_OPENAI_URL", "https://acme.openai.azure.com/"),
            ("AZURE_OPENAI_DEPLOYMENT", "acme-gpt"),
            ("GROQ_API_KEY", "groq-key"),
            ("MISTRAL_API_KEY", "mistral-key"),
            ("OPENROUTER_API_KEY", "openrouter-key"),
            ("XAI_API_KEY", "xai-key"),
        ])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create()
}

fn azure() -> Application {
    app("azure")
}

fn groq() -> Application {
    app("groq")
}

fn mistral() -> Application {
    app("mistral")
}

fn ollama() -> Application {
    app("ollama")
}

fn openrouter() -> Application {
    app("openrouter")
}

fn xai() -> Application {
    app("xai")
}

fn completion(message: Value, finish_reason: &str) -> Value {
    json!({
        "id": "c_1", "model": "some-model",
        "choices": [{ "message": message, "finish_reason": finish_reason }],
        "usage": { "prompt_tokens": 3, "completion_tokens": 2 },
    })
}

fn response(text: &str) -> Value {
    json!({
        "id": "resp_1", "object": "response", "model": "some-model", "status": "completed", "error": null,
        "output": [{ "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{ "type": "output_text", "text": text, "annotations": [] }] }],
        "usage": { "input_tokens": 3, "output_tokens": 2 },
    })
}

#[derive(Deserialize, JsonSchema)]
struct Answer {
    answer: String,
}

#[test]
fn providers_parse_from_their_names() {
    for provider in Provider::ALL {
        assert_eq!(provider.as_str().parse::<Provider>().unwrap(), provider);
        assert_eq!(serde_json::to_value(provider).unwrap(), json!(provider.as_str()));
    }

    assert_eq!(" OpenRouter ".parse::<Provider>().unwrap(), Provider::OpenRouter);
    assert!(
        "bedrock"
            .parse::<Provider>()
            .unwrap_err()
            .to_string()
            .contains("openrouter, xai, cohere, or jina")
    );
    assert!(Provider::OpenRouter.reads_documents());
    assert!(!Provider::Groq.reads_documents());
}

#[laravel::test(app = groq)]
async fn groq_takes_chat_completions_with_its_token_limit_and_schemas() {
    let http = client::fake().with(
        "api.groq.com/openai/v1/chat/completions",
        completion(
            json!({ "role": "assistant", "content": "{\"answer\": \"42\"}" }),
            "stop",
        ),
    );

    let answer = ai::agent("Answer.")
        .max_tokens(50)
        .prompt("Meaning?")
        .structured::<Answer>()
        .await
        .unwrap();

    assert_eq!(answer.answer, "42");
    assert_eq!(answer.response.provider, Provider::Groq);
    http.assert_sent(|request| {
        let body = request.data();

        request.has_header("authorization", "Bearer groq-key")
            && body["model"] == "openai/gpt-oss-120b"
            && body["max_completion_tokens"] == 50
            && body["response_format"]["type"] == "json_schema"
            && body["response_format"]["json_schema"]["schema"]["required"] == json!(["answer"])
            // The schema goes in `response_format`, not the instructions.
            && body["messages"][0] == json!({ "role": "system", "content": "Answer." })
    });
}

#[laravel::test(app = mistral)]
async fn mistral_reads_text_chunks_and_never_gets_reasoning_back() {
    let call = completion(
        json!({
            "role": "assistant", "content": "",
            "tool_calls": [{ "id": "abc123xyz", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Paris\"}" } }],
        }),
        "tool_calls",
    );
    let answer = completion(
        json!({ "role": "assistant", "content": [
            { "type": "thinking", "thinking": [{ "type": "text", "text": "Hmm." }] },
            { "type": "text", "text": "Sunny in Paris." },
        ] }),
        "stop",
    );
    let http = client::fake().with(
        "api.mistral.ai/v1/chat/completions",
        client::sequence().push(call).push(answer),
    );

    let agent = ai::agent("").tools(WeatherAgent.tools()).max_tokens(64);
    let response = agent.prompt("Weather?").await.unwrap();

    assert_eq!(response.text, "Sunny in Paris.");
    http.assert_sent(|request| {
        let body = request.data();
        let messages = body["messages"].as_array().cloned().unwrap_or_default();

        messages.len() == 3
            && messages[1]["tool_calls"][0]["id"] == "abc123xyz"
            && messages[1].get("reasoning_content").is_none()
            && body["max_tokens"] == 64
            && body.get("max_completion_tokens").is_none()
    });
}

#[laravel::test(app = openrouter)]
async fn openrouter_reads_documents() {
    let http = client::fake().with(
        "openrouter.ai/api/v1/chat/completions",
        completion(json!({ "role": "assistant", "content": "A receipt." }), "stop"),
    );

    ai::agent("")
        .prompt("What is it?")
        .attachments([Document::from_bytes("%PDF-1.7", "application/pdf").named("receipt.pdf")])
        .await
        .unwrap();

    http.assert_sent(|request| {
        let body = request.data();

        request.has_header("authorization", "Bearer openrouter-key")
            && body["model"] == "openrouter/auto"
            && body["messages"][0]["content"][1]
                == json!({ "type": "file", "file": { "filename": "receipt.pdf", "file_data": "data:application/pdf;base64,JVBERi0xLjc=" } })
    });
}

#[laravel::test(app = ollama)]
async fn ollama_needs_no_key() {
    let http = client::fake().with(
        "localhost:11434/v1/chat/completions",
        completion(json!({ "role": "assistant", "content": "Hi" }), "stop"),
    );

    let response = ai::agent("").prompt("Hi").await.unwrap();

    assert_eq!((response.provider, response.text.as_str()), (Provider::Ollama, "Hi"));
    http.assert_sent(|request| {
        request.url() == "http://localhost:11434/v1/chat/completions"
            && request.headers().get("authorization").is_none()
            && request.data()["model"] == "llama3.1:8b"
    });
}

#[laravel::test(app = groq)]
async fn chat_completions_providers_refuse_documents_and_provider_tools() {
    let _http = client::fake();
    let document = Document::from_string("Hello", "text/plain");

    let error = ai::agent("").prompt("Read").attachments([document]).await.unwrap_err();
    assert!(matches!(
        ai_error(&error),
        ai::Error::UnsupportedAttachment {
            provider: Provider::Groq,
            attachment: "documents"
        }
    ));

    let error = ai::agent("")
        .tools(Tools::new().provider_tool(WebSearch::new()))
        .prompt("Hi")
        .await
        .unwrap_err();
    assert!(matches!(
        ai_error(&error),
        ai::Error::UnsupportedTool {
            provider: Provider::Groq,
            ..
        }
    ));
}

#[laravel::test(app = xai)]
async fn xai_takes_the_responses_api() {
    let http = client::fake().with("api.x.ai/v1/responses", response("Hi from Grok."));
    let agent = ai::agent("").tools(Tools::new().provider_tool(WebSearch::new()));

    let response = agent
        .prompt("Hi")
        .attachments([Image::from_url("https://example.com/cat.png")])
        .await
        .unwrap();

    assert_eq!(
        (response.provider, response.text.as_str()),
        (Provider::Xai, "Hi from Grok.")
    );
    http.assert_sent(|request| {
        request.has_header("authorization", "Bearer xai-key")
            && request.data()["model"] == "grok-4-1-fast-reasoning"
            && request.data()["tools"] == json!([{ "type": "web_search" }])
    });

    let error = ai::agent("")
        .prompt("Read")
        .attachments([Document::from_string("Hello", "text/plain")])
        .await
        .unwrap_err();
    assert!(matches!(
        ai_error(&error),
        ai::Error::UnsupportedAttachment {
            provider: Provider::Xai,
            ..
        }
    ));

    let error = ai::agent("")
        .tools(Tools::new().provider_tool(WebFetch::new()))
        .prompt("Hi")
        .await
        .unwrap_err();
    assert!(matches!(
        ai_error(&error),
        ai::Error::UnsupportedTool {
            provider: Provider::Xai,
            ..
        }
    ));
}

#[laravel::test(app = azure)]
async fn azure_takes_its_key_as_a_header_and_the_deployment_as_the_model() {
    let http = client::fake().with("acme.openai.azure.com/openai/v1/responses", response("Hi from Azure."));

    let response = ai::agent("").prompt("Hi").await.unwrap();

    assert_eq!(response.text, "Hi from Azure.");
    http.assert_sent(|request| {
        request.url() == "https://acme.openai.azure.com/openai/v1/responses"
            && request.has_header("api-key", "azure-key")
            && request.headers().get("authorization").is_none()
            && request.data()["model"] == "acme-gpt"
    });
}

fn azure_without_endpoint() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([("AI_PROVIDER", "azure"), ("AZURE_OPENAI_API_KEY", "azure-key")])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create()
}

#[laravel::test(app = azure_without_endpoint)]
async fn azure_needs_its_endpoint() {
    let _http = client::fake();

    let error = ai::agent("").prompt("Hi").await.unwrap_err();

    assert!(matches!(
        ai_error(&error),
        ai::Error::MissingKey {
            provider: Provider::AzureOpenAi,
            variable: "AZURE_OPENAI_URL"
        }
    ));
}
