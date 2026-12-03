mod support;

use ai::{Agent, Citation, FileSearch, Provider, StreamEvent, Tools, WebFetch, WebSearch};
use laravel::http::client;
use laravel::stream::TryStreamExt;
use serde_json::{Value, json};
use support::{ai_error, sse};

const ANTHROPIC: &str = "api.anthropic.com/v1/messages";
const OPENAI: &str = "api.openai.com/v1/responses";
const GEMINI: &str = "generativelanguage.googleapis.com/v1beta/interactions*";

struct Researcher(Tools);

impl Agent for Researcher {
    fn instructions(&self) -> String {
        "You research.".into()
    }

    fn tools(&self) -> Tools {
        self.0.clone()
    }
}

fn web() -> Researcher {
    Researcher(
        Tools::new()
            .provider_tool(
                WebSearch::new()
                    .max(3)
                    .allow(["laravel.com"])
                    .location(Some("Manila"), None, Some("PH")),
            )
            .provider_tool(WebFetch::new()),
    )
}

fn searched(stop_reason: &str, text: &str) -> Value {
    json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [
            { "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": { "query": "laravel" } },
            { "type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [
                { "type": "web_search_result", "url": "https://laravel.com", "title": "Laravel", "encrypted_content": "x" },
            ] },
            { "type": "text", "text": text, "citations": [
                { "type": "web_search_result_location", "url": "https://laravel.com", "title": "Laravel", "cited_text": "..." },
                { "type": "web_search_result_location", "url": "https://laravel.com", "title": "Laravel", "cited_text": "..." },
            ] },
        ],
        "stop_reason": stop_reason,
        "usage": { "input_tokens": 1, "output_tokens": 1 },
    })
}

#[laravel::test(app = support::anthropic)]
async fn anthropic_runs_web_search_and_fetch() {
    let http = client::fake().with(ANTHROPIC, searched("end_turn", "Laravel is a framework."));

    let response = web().prompt("What is Laravel?").await.unwrap();

    assert_eq!(response.text, "Laravel is a framework.");
    assert_eq!(
        response.citations,
        [Citation {
            url: "https://laravel.com".into(),
            title: Some("Laravel".into())
        }]
    );
    http.assert_sent(|request| {
        request.data()["tools"]
            == json!([
                {
                    "type": "web_search_20260209", "name": "web_search", "max_uses": 3,
                    "allowed_domains": ["laravel.com"],
                    "user_location": { "type": "approximate", "city": "Manila", "country": "PH" },
                },
                { "type": "web_fetch_20260209", "name": "web_fetch" },
            ])
    });
}

#[laravel::test(app = support::anthropic)]
async fn a_paused_turn_resumes_with_the_same_transcript() {
    let http = client::fake().with(
        ANTHROPIC,
        client::sequence()
            .push(searched("pause_turn", "Laravel is "))
            .push(json!({
                "id": "msg_2", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
                "content": [{ "type": "text", "text": "a framework." }],
                "stop_reason": "end_turn", "usage": { "input_tokens": 1, "output_tokens": 1 },
            })),
    );

    let response = web().prompt("What is Laravel?").await.unwrap();

    assert_eq!(response.text, "Laravel is a framework.");
    assert_eq!(response.usage.total_tokens(), 4);
    http.assert_sent(|request| {
        let messages = request.data()["messages"].as_array().cloned().unwrap_or_default();

        // The paused turn goes back as is, with no user message after it.
        messages.len() == 2
            && messages[1]["role"] == "assistant"
            && messages[1]["content"][0]["type"] == "server_tool_use"
    });
}

#[laravel::test(app = support::anthropic)]
async fn streamed_citations_arrive_once_per_source() {
    let block = json!({ "type": "text", "text": "" });
    let citation = json!({ "type": "web_search_result_location", "url": "https://laravel.com", "title": "Laravel" });
    let _http = client::fake().with(
        ANTHROPIC,
        sse(&[
            json!({ "type": "message_start", "message": { "model": "claude-opus-5-5", "content": [], "usage": { "input_tokens": 1 } } }),
            json!({ "type": "content_block_start", "index": 0, "content_block": block }),
            json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "citations_delta", "citation": citation } }),
            json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "citations_delta", "citation": citation } }),
            json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": "A framework." } }),
            json!({ "type": "content_block_stop", "index": 0 }),
            json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" }, "usage": { "output_tokens": 1 } }),
            json!({ "type": "message_stop" }),
        ]),
    );

    let events: Vec<StreamEvent> = web()
        .prompt("Laravel?")
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    let citations: Vec<&StreamEvent> = events
        .iter()
        .filter(|event| matches!(event, StreamEvent::Citation(_)))
        .collect();
    assert_eq!(citations.len(), 1);
    let Some(StreamEvent::Finished(response)) = events.last() else {
        panic!("the stream didn't finish: {events:?}");
    };
    assert_eq!(response.citations.len(), 1);
}

#[laravel::test(app = support::openai)]
async fn openai_runs_web_and_file_search() {
    let reply = json!({
        "id": "resp_1", "object": "response", "model": "gpt-6.2-sol", "status": "completed", "error": null,
        "output": [
            { "type": "web_search_call", "id": "ws_1", "status": "completed" },
            { "type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{
                "type": "output_text", "text": "A framework.",
                "annotations": [{ "type": "url_citation", "url": "https://laravel.com", "title": "Laravel", "start_index": 0, "end_index": 3 }],
            }] },
        ],
        "usage": { "input_tokens": 1, "output_tokens": 1 },
    });
    let http = client::fake().with(OPENAI, reply);
    let agent = Researcher(
        Tools::new()
            .provider_tool(WebSearch::new().allow(["laravel.com"]))
            .provider_tool(
                FileSearch::new(["vs_1"])
                    .filter("author", "Taylor")
                    .filter("year", 2026),
            ),
    );

    let response = agent.prompt("Laravel?").await.unwrap();

    assert_eq!(response.citations[0].url, "https://laravel.com");
    http.assert_sent(|request| {
        request.data()["tools"]
            == json!([
                { "type": "web_search", "filters": { "allowed_domains": ["laravel.com"] } },
                {
                    "type": "file_search", "vector_store_ids": ["vs_1"],
                    "filters": { "type": "and", "filters": [
                        { "type": "eq", "key": "author", "value": "Taylor" },
                        { "type": "eq", "key": "year", "value": 2026 },
                    ] },
                },
            ])
    });
}

#[laravel::test(app = support::gemini)]
async fn gemini_runs_google_search_url_context_and_file_search() {
    let reply = json!({
        "id": "int_1", "model": "gemini-4-hydrogen", "status": "completed",
        "steps": [{ "type": "model_output", "content": [{ "type": "text", "text": "Hi",
            "annotations": [{ "type": "url_citation", "url": "https://laravel.com", "title": "Laravel" }] }] }],
        "usage": { "total_input_tokens": 1, "total_output_tokens": 1 },
    });
    let http = client::fake().with(GEMINI, reply);
    let agent = Researcher(
        Tools::new()
            .provider_tool(WebSearch::new())
            .provider_tool(WebFetch::new())
            .provider_tool(
                FileSearch::new(["fileSearchStores/docs"])
                    .filter("author", "Taylor")
                    .filter("year", 2026),
            ),
    );

    let response = agent.prompt("Hi").await.unwrap();

    assert_eq!(response.citations[0].title.as_deref(), Some("Laravel"));
    http.assert_sent(|request| {
        request.data()["tools"]
            == json!([
                { "type": "google_search" },
                { "type": "url_context" },
                {
                    "type": "file_search", "file_search_store_names": ["fileSearchStores/docs"],
                    "metadata_filter": r#"author = "Taylor" AND year = 2026"#,
                },
            ])
    });
}

#[laravel::test(app = support::deepseek)]
async fn providers_without_the_tool_refuse_it() {
    let http = client::fake();

    let error = web().prompt("Hi").await.unwrap_err();

    assert!(matches!(
        ai_error(&error),
        ai::Error::UnsupportedTool {
            provider: Provider::DeepSeek,
            tool: "web search"
        }
    ));
    http.assert_nothing_sent();
}
