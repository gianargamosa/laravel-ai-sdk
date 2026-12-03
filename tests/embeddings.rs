mod support;

use ai::{Ai, AiServiceProvider, Provider};
use laravel::http::client;
use laravel::testing::prelude::*;
use serde_json::json;
use support::ai_error;

fn app() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([
            ("OPENAI_API_KEY", "openai-key"),
            ("GEMINI_API_KEY", "gemini-key"),
            ("MISTRAL_API_KEY", "mistral-key"),
            ("AZURE_OPENAI_API_KEY", "azure-key"),
            ("AZURE_OPENAI_URL", "https://acme.openai.azure.com"),
        ])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create()
}

fn configured() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([
            ("AI_EMBEDDINGS_PROVIDER", "gemini"),
            ("AI_EMBEDDINGS_MODEL", "gemini-embedding-002"),
            ("AI_EMBEDDINGS_DIMENSIONS", "768"),
            ("GEMINI_API_KEY", "gemini-key"),
            ("OPENAI_API_KEY", "openai-key"),
        ])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create()
}

#[laravel::test(app = app)]
async fn openai_embeds_every_input_in_order() {
    let http = client::fake().with(
        "api.openai.com/v1/embeddings",
        json!({
            "object": "list", "model": "text-embedding-3-small",
            // Out of order, as the API allows.
            "data": [
                { "object": "embedding", "index": 1, "embedding": [0.0, 1.0] },
                { "object": "embedding", "index": 0, "embedding": [1.0, 0.0] },
            ],
            "usage": { "prompt_tokens": 7, "total_tokens": 7 },
        }),
    );

    let response = ai::embeddings(["Refunds", "Shipping"]).dimensions(2).await.unwrap();

    assert_eq!(response.embeddings, [vec![1.0, 0.0], vec![0.0, 1.0]]);
    assert_eq!((response.tokens, response.provider), (7, Provider::OpenAi));
    assert_eq!(response.first(), [1.0, 0.0]);
    http.assert_sent(|request| {
        request.has_header("authorization", "Bearer openai-key")
            && request.data()
                == json!({ "model": "text-embedding-3-small", "input": ["Refunds", "Shipping"], "dimensions": 2 })
    });
}

#[laravel::test(app = app)]
async fn gemini_embeds_in_a_batch() {
    let http = client::fake().with(
        "generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents",
        json!({ "embeddings": [{ "values": [0.5, 0.5] }] }),
    );

    let response = ai::embeddings(["Refunds"])
        .provider(Provider::Gemini)
        .dimensions(2)
        .await
        .unwrap();

    assert_eq!(response.embeddings, [vec![0.5, 0.5]]);
    assert_eq!(response.model, "gemini-embedding-001");
    http.assert_sent(|request| {
        request.has_header("x-goog-api-key", "gemini-key")
            && request.data()["requests"][0]
                == json!({ "model": "models/gemini-embedding-001", "content": { "parts": [{ "text": "Refunds" }] }, "output_dimensionality": 2 })
    });
}

#[laravel::test(app = app)]
async fn mistral_and_azure_take_their_own_shapes() {
    let body = json!({ "data": [{ "index": 0, "embedding": [1.0] }], "usage": { "total_tokens": 2 } });
    let http = client::fake()
        .with("api.mistral.ai/v1/embeddings", body.clone())
        .with("acme.openai.azure.com/openai/v1/embeddings", body);

    let mistral = ai::embeddings(["Hi"])
        .provider(Provider::Mistral)
        .dimensions(8)
        .await
        .unwrap();
    ai::embeddings(["Hi"])
        .provider(Provider::AzureOpenAi)
        .model("acme-embed")
        .await
        .unwrap();

    assert_eq!((mistral.model.as_str(), mistral.tokens), ("mistral-embed", 2));
    // Mistral's models have a fixed size.
    http.assert_sent(|request| request.url().contains("mistral") && request.data().get("dimensions").is_none());
    http.assert_sent(|request| request.has_header("api-key", "azure-key") && request.data()["model"] == "acme-embed");
}

#[laravel::test(app = configured)]
async fn the_provider_model_and_dimensions_come_from_the_environment(app: Application) {
    let ai = app.swap(Ai::fake());

    let response = ai::embeddings(["Refunds"]).await.unwrap();
    let openai = ai::embeddings(["Refunds"]).provider(Provider::OpenAi).await.unwrap();

    assert_eq!(response.first().len(), 768);
    assert_eq!(
        (response.provider, response.model.as_str()),
        (Provider::Gemini, "gemini-embedding-002")
    );
    // The configured model is Gemini's, so OpenAI keeps its own.
    assert_eq!(openai.model, "text-embedding-3-small");
    ai.assert_embedded(|embedded| embedded.provider == Provider::Gemini && embedded.dimensions == Some(768));
}

#[laravel::test(app = app)]
async fn the_fake_embeds_equal_texts_equally(app: Application) {
    let ai = app.swap(Ai::fake());

    let response = ai::embeddings(["Refunds", "Refunds", "Shipping"])
        .dimensions(64)
        .await
        .unwrap();
    let [refunds, again, shipping] = &response.embeddings[..] else {
        panic!("three embeddings")
    };
    let length: f32 = refunds.iter().map(|value| value * value).sum::<f32>().sqrt();

    assert_eq!(refunds.len(), 64);
    assert!((length - 1.0).abs() < 1e-4);
    assert_eq!(refunds, again);
    assert_ne!(refunds, shipping);
    ai.assert_embedded(|embedded| embedded.inputs.len() == 3 && embedded.dimensions == Some(64));

    let ai = app.swap(Ai::fake().embed_using(|text| vec![text.len() as f32]));
    assert_eq!(ai::embeddings(["abc"]).await.unwrap().embeddings, [vec![3.0]]);
    ai.assert_embedded(|embedded| embedded.inputs == ["abc"]);
}

#[laravel::test(app = app)]
async fn rejects_blank_inputs_and_providers_without_embeddings() {
    let http = client::fake();

    let blank = ai::embeddings(["Hi", " "]).await.unwrap_err();
    let empty = ai::embeddings(Vec::<String>::new()).await.unwrap_err();
    let anthropic = ai::embeddings(["Hi"]).provider(Provider::Anthropic).await.unwrap_err();

    assert_eq!(blank.to_string(), "invalid embeddings input: input 1 is blank");
    assert!(matches!(ai_error(&empty), ai::Error::InvalidEmbeddingsInput(_)));
    assert!(matches!(
        ai_error(&anthropic),
        ai::Error::UnsupportedEmbeddings(Provider::Anthropic)
    ));
    http.assert_nothing_sent();
}

#[laravel::test(app = app)]
async fn a_short_response_is_an_error() {
    let _http = client::fake().with("api.openai.com/v1/embeddings", json!({ "data": [], "usage": {} }));

    let error = ai::embeddings(["Hi"]).await.unwrap_err();

    assert!(matches!(
        ai_error(&error),
        ai::Error::UnexpectedResponse {
            provider: Provider::OpenAi,
            ..
        }
    ));
}
