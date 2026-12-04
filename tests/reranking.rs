mod support;

use std::time::Duration;

use ai::events::{Reranked, Reranking};
use ai::{Ai, AiServiceProvider, Provider, RankedDocument};
use laravel::event;
use laravel::http::client;
use laravel::testing::prelude::*;
use serde_json::json;
use support::ai_error;

const COHERE: &str = "api.cohere.com/v2/rerank";
const JINA: &str = "api.jina.ai/v1/rerank";
const DOCUMENTS: [&str; 3] = ["Laravel is a PHP framework", "React is a JS library", "Rust is fast"];

fn app() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([("COHERE_API_KEY", "cohere-key"), ("JINA_API_KEY", "jina-key")])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create()
}

fn configured() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([
            ("AI_RERANKING_PROVIDER", "jina"),
            ("JINA_API_KEY", "jina-key"),
            ("JINA_URL", "https://jina.acme.test/v1/"),
            ("JINA_MODEL", "jina-reranker-v3"),
            ("COHERE_API_KEY", "cohere-key"),
            ("COHERE_MODEL", "rerank-v3.5"),
        ])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create()
}

fn without_keys() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([("COHERE_API_KEY", ""), ("AI_PROVIDER", "cohere")])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create()
}

#[laravel::test(app = app)]
async fn cohere_reranks_by_default() {
    let http = client::fake().with(
        COHERE,
        json!({
            "id": "abc",
            "results": [
                { "index": 0, "relevance_score": 0.95 },
                { "index": 2, "relevance_score": 0.2 },
                { "index": 1, "relevance_score": 0.1 },
            ],
            "meta": { "billed_units": { "input_tokens": 320, "search_units": 1.0 } },
        }),
    );

    let response = ai::reranking(DOCUMENTS).rerank("What is Laravel?").await.unwrap();

    assert_eq!(
        response.first(),
        Some(&RankedDocument {
            index: 0,
            document: "Laravel is a PHP framework".into(),
            score: 0.95
        })
    );
    assert_eq!(response.documents(), [DOCUMENTS[0], DOCUMENTS[2], DOCUMENTS[1]]);
    assert_eq!(
        (response.provider, response.model.as_str()),
        (Provider::Cohere, "rerank-v4.0-pro")
    );
    assert_eq!((response.tokens, response.search_units), (320, Some(1.0)));
    http.assert_sent(|request| {
        request.url() == "https://api.cohere.com/v2/rerank"
            && request.has_header("authorization", "Bearer cohere-key")
            && request.data()
                == json!({ "model": "rerank-v4.0-pro", "query": "What is Laravel?", "documents": DOCUMENTS })
    });
}

#[laravel::test(app = app)]
async fn jina_reranks_with_a_limit() {
    let http = client::fake().with(
        JINA,
        json!({
            "model": "jina-reranker-v3.5",
            "object": "list",
            "usage": { "total_tokens": 42 },
            "results": [
                { "index": 1, "relevance_score": 0.8, "document": { "text": "React is a JS library" } },
            ],
        }),
    );

    let response = ai::reranking(DOCUMENTS)
        .provider(Provider::Jina)
        .limit(1)
        .timeout(Duration::from_secs(5))
        .rerank("JavaScript")
        .await
        .unwrap();

    assert_eq!(response.len(), 1);
    assert_eq!(response.first().unwrap().to_string(), "React is a JS library");
    assert_eq!((response.tokens, response.search_units), (42, None));
    http.assert_sent(|request| {
        request.url() == "https://api.jina.ai/v1/rerank"
            && request.has_header("authorization", "Bearer jina-key")
            && request.data()
                == json!({ "model": "jina-reranker-v3.5", "query": "JavaScript", "documents": DOCUMENTS, "top_n": 1 })
    });
}

#[laravel::test(app = app)]
async fn results_are_ordered_by_score_and_kept_to_the_limit() {
    let _http = client::fake().with(
        COHERE,
        json!({ "results": [
            { "index": 2, "relevance_score": 0.3 },
            { "index": 1, "relevance_score": 0.9 },
            { "index": 0, "relevance_score": 0.5 },
        ] }),
    );

    let response = ai::reranking(DOCUMENTS)
        .model("rerank-v3.5")
        .limit(2)
        .rerank("query")
        .await
        .unwrap();
    let ranked: Vec<(usize, f64)> = response.iter().map(|result| (result.index, result.score)).collect();

    assert_eq!(ranked, [(1, 0.9), (0, 0.5)]);
    assert_eq!(response.model, "rerank-v3.5");
    assert_eq!(response.tokens, 0);
}

#[laravel::test(app = configured)]
async fn the_provider_url_and_models_come_from_the_environment() {
    let body = json!({ "results": [{ "index": 0, "relevance_score": 1.0 }] });
    let http = client::fake()
        .with("jina.acme.test/v1/rerank", body.clone())
        .with(COHERE, body);

    let jina = ai::reranking(["Hi"]).rerank("Hello").await.unwrap();
    let cohere = ai::reranking(["Hi"])
        .provider(Provider::Cohere)
        .rerank("Hello")
        .await
        .unwrap();

    assert_eq!(
        (jina.provider, jina.model.as_str()),
        (Provider::Jina, "jina-reranker-v3")
    );
    assert_eq!(cohere.model, "rerank-v3.5");
    http.assert_sent(|request| request.url() == "https://jina.acme.test/v1/rerank");
    http.assert_sent(|request| request.url().contains("cohere") && request.data()["model"] == "rerank-v3.5");
}

#[laravel::test(app = app)]
async fn api_errors_name_the_provider() {
    let _http = client::fake()
        .with(
            COHERE,
            client::response()
                .status(429)
                .json(json!({ "id": "abc", "message": "rate limit exceeded" })),
        )
        .with(
            JINA,
            client::response()
                .status(401)
                .json(json!({ "detail": "Authentication required.", "code": "AUTH_MISSING_API_KEY" })),
        );

    let cohere = ai::reranking(["Hi"]).rerank("Hello").await.unwrap_err();
    let jina = ai::reranking(["Hi"])
        .provider(Provider::Jina)
        .rerank("Hello")
        .await
        .unwrap_err();

    assert_eq!(
        cohere.to_string(),
        "cohere returned an error (429): rate limit exceeded"
    );
    assert!(matches!(
        ai_error(&jina),
        ai::Error::Api { provider: Provider::Jina, status: Some(401), kind, message }
            if kind == "AUTH_MISSING_API_KEY" && message == "Authentication required."
    ));
}

#[laravel::test(app = app)]
async fn a_result_for_an_unknown_document_is_an_error() {
    let _http = client::fake().with(COHERE, json!({ "results": [{ "index": 7, "relevance_score": 0.5 }] }));

    let error = ai::reranking(["Hi"]).rerank("Hello").await.unwrap_err();

    assert!(matches!(
        ai_error(&error),
        ai::Error::UnexpectedResponse {
            provider: Provider::Cohere,
            ..
        }
    ));
}

#[laravel::test(app = app)]
async fn rejects_bad_input_and_providers_that_dont_rerank() {
    let http = client::fake();

    let blank = ai::reranking(["Hi", " "]).rerank("Hello").await.unwrap_err();
    let empty = ai::reranking(Vec::<String>::new()).rerank("Hello").await.unwrap_err();
    let query = ai::reranking(["Hi"]).rerank("  ").await.unwrap_err();
    let limit = ai::reranking(["Hi"]).limit(0).rerank("Hello").await.unwrap_err();
    let openai = ai::reranking(["Hi"])
        .provider(Provider::OpenAi)
        .rerank("Hello")
        .await
        .unwrap_err();

    assert_eq!(blank.to_string(), "invalid reranking input: document 1 is blank");
    for error in [&empty, &query, &limit] {
        assert!(matches!(ai_error(error), ai::Error::InvalidRerankingInput(_)));
    }
    assert!(matches!(
        ai_error(&openai),
        ai::Error::UnsupportedReranking(Provider::OpenAi)
    ));
    http.assert_nothing_sent();
}

#[laravel::test(app = without_keys)]
async fn a_missing_key_names_its_variable() {
    let http = client::fake();

    let error = ai::reranking(["Hi"]).rerank("Hello").await.unwrap_err();

    assert_eq!(error.to_string(), "set COHERE_API_KEY to use the cohere provider");
    http.assert_nothing_sent();
}

#[laravel::test(app = without_keys)]
async fn agents_cant_be_prompted_through_a_reranking_provider(app: Application) {
    let http = client::fake();

    let default = ai::agent("Answer.").prompt("Hi").await.unwrap_err();
    let jina = ai::agent("Answer.")
        .prompt("Hi")
        .provider(Provider::Jina)
        .await
        .unwrap_err();

    assert!(matches!(
        ai_error(&default),
        ai::Error::UnsupportedText(Provider::Cohere)
    ));
    assert_eq!(jina.to_string(), "jina can't answer prompts, only rerank documents");
    http.assert_nothing_sent();

    let ai = app.swap(Ai::fake().respond("Hello"));
    let faked = ai::agent("Answer.").prompt("Hi").await.unwrap_err();

    assert!(matches!(ai_error(&faked), ai::Error::UnsupportedText(Provider::Cohere)));
    ai.assert_nothing_prompted();
}

#[laravel::test(app = app)]
async fn the_fake_records_rerankings_and_ranks_as_told(app: Application) {
    let http = client::fake();
    let ai = app.swap(Ai::fake().rank([2, 0]));

    ai.assert_nothing_reranked();

    let queued = ai::reranking(DOCUMENTS).rerank("speed").await.unwrap();
    let unchanged = ai::reranking(DOCUMENTS).limit(2).rerank("anything").await.unwrap();

    assert_eq!(queued.documents(), [DOCUMENTS[2], DOCUMENTS[0]]);
    assert_eq!(queued.iter().map(|result| result.score).collect::<Vec<_>>(), [1.0, 0.5]);
    assert_eq!(unchanged.documents(), [DOCUMENTS[0], DOCUMENTS[1]]);
    assert_eq!(
        (queued.provider, queued.model.as_str()),
        (Provider::Cohere, "rerank-v4.0-pro")
    );
    ai.assert_reranked(|prompt| prompt.contains("speed") && prompt.documents_contain("Rust"));
    ai.assert_reranked(|prompt| prompt.limit == Some(2));
    ai.assert_not_reranked(|prompt| prompt.contains("Laravel"));
    assert_eq!(ai.reranked().len(), 2);
    http.assert_nothing_sent();

    let ai = app.swap(Ai::fake().rerank_using(|prompt| (0..prompt.documents.len()).rev().collect()));
    let reversed = ai::reranking(DOCUMENTS)
        .provider(Provider::Jina)
        .rerank("query")
        .await
        .unwrap();

    assert_eq!(
        reversed.into_iter().map(|result| result.index).collect::<Vec<_>>(),
        [2, 1, 0]
    );
    ai.assert_reranked(|prompt| prompt.provider == Provider::Jina && prompt.model == "jina-reranker-v3.5");
}

#[laravel::test(app = app)]
#[should_panic(expected = "expected no rerankings")]
async fn assert_nothing_reranked_fails_after_a_reranking(app: Application) {
    let ai = app.swap(Ai::fake());

    ai::reranking(["Hi"]).rerank("Hello").await.unwrap();

    ai.assert_nothing_reranked();
}

#[laravel::test(app = app)]
async fn reranking_fires_events(app: Application) {
    let events = event::fake();
    app.swap(Ai::fake().rank([1, 0]));

    ai::reranking(["Hi", "Hello"]).rerank("Greeting").await.unwrap();

    events.assert_dispatched_where::<Reranking>(|event| {
        event.prompt.query == "Greeting" && event.prompt.provider == Provider::Cohere
    });
    events.assert_dispatched_where::<Reranked>(|event| {
        event.response.first().is_some_and(|best| best.document == "Hello")
    });
    events.assert_dispatched_times::<Reranked>(1);
}
