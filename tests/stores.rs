mod support;

use std::time::Duration;

use ai::events::{
    AddingFileToStore, CreatingStore, FileAddedToStore, FileRemovedFromStore, RemovingFileFromStore, StoreCreated,
    StoreDeleted,
};
use ai::stores::{FileCounts, StoreDocument};
use ai::{Agent, Ai, Document, FileSearch, Provider, Tools};
use laravel::event;
use laravel::http::{Method, client};
use laravel::testing::prelude::*;
use serde_json::{Value, json};
use support::ai_error;

const GEMINI: &str = "https://generativelanguage.googleapis.com/v1beta";

fn openai_store(status: &str) -> Value {
    json!({
        "id": "vs_123", "object": "vector_store", "name": "Knowledge Base", "status": status,
        "file_counts": { "in_progress": 1, "completed": 2, "failed": 0, "cancelled": 0, "total": 3 },
    })
}

fn gemini_store() -> Value {
    json!({
        "name": "fileSearchStores/kb-123", "displayName": "Knowledge Base",
        // Gemini sends 64-bit counts as strings.
        "activeDocumentsCount": "2", "pendingDocumentsCount": "1",
    })
}

struct Researcher(String);

impl Agent for Researcher {
    fn instructions(&self) -> String {
        "You research.".into()
    }

    fn tools(&self) -> Tools {
        Tools::new().provider_tool(FileSearch::new([&self.0]))
    }
}

#[laravel::test(app = support::openai)]
async fn openai_creates_a_store() {
    let http = client::fake()
        .with("api.openai.com/v1/vector_stores", openai_store("in_progress"))
        .prevent_stray_requests();

    let store = ai::stores::create("Knowledge Base")
        .description("Product manuals.")
        .expires_when_idle_for(Duration::from_secs(30 * 86_400 + 1))
        .file_ids(["file-1"])
        .await
        .unwrap();

    assert_eq!(
        (store.id.as_str(), store.name.as_deref()),
        ("vs_123", Some("Knowledge Base"))
    );
    assert_eq!(
        store.file_counts,
        FileCounts {
            completed: 2,
            pending: 1,
            failed: 0
        }
    );
    assert!(!store.ready);
    http.assert_sent(|request| {
        request.method() == Method::POST
            && request.has_header("authorization", "Bearer openai-key")
            && request.data()
                == json!({
                    "name": "Knowledge Base",
                    "description": "Product manuals.",
                    "expires_after": { "anchor": "last_active_at", "days": 31 },
                    "file_ids": ["file-1"],
                })
    });
}

#[laravel::test(app = support::openai)]
async fn openai_gets_refreshes_and_deletes_a_store() {
    let http = client::fake()
        .with(
            "api.openai.com/v1/vector_stores/vs_123",
            client::sequence()
                .push(openai_store("in_progress"))
                .push(openai_store("completed"))
                .push(json!({ "id": "vs_123", "object": "vector_store.deleted", "deleted": true })),
        )
        .prevent_stray_requests();

    let store = ai::stores::get("vs_123").await.unwrap();
    let refreshed = store.refresh().await.unwrap();
    refreshed.delete().await.unwrap();

    assert!(!store.ready && refreshed.ready);
    http.assert_sent_count(3);
    http.assert_sent(|request| request.method() == Method::DELETE);
}

#[laravel::test(app = support::openai)]
async fn openai_adds_and_removes_files() {
    let http = client::fake()
        // Patterns match anywhere in the URL, so the longer ones come first.
        .with(
            "api.openai.com/v1/vector_stores/vs_123/files/file-2",
            json!({ "deleted": true }),
        )
        .with(
            "api.openai.com/v1/vector_stores/vs_123/files",
            client::sequence()
                .push(json!({ "id": "file-1", "object": "vector_store.file", "status": "in_progress" }))
                .push(json!({ "id": "file-2", "object": "vector_store.file", "status": "in_progress" })),
        )
        .with("api.openai.com/v1/vector_stores/vs_123", openai_store("completed"))
        .with("api.openai.com/v1/files/file-2", json!({ "deleted": true }))
        .with("api.openai.com/v1/files", json!({ "id": "file-2" }))
        .prevent_stray_requests();
    let store = ai::stores::get("vs_123").await.unwrap();

    let existing = store
        .add(Document::from_id("file-1"))
        .metadata("author", "Taylor")
        .metadata("year", 2026)
        .await
        .unwrap();
    let uploaded = store
        .add(Document::from_string("Refunds take 5 days.", "text/plain").named("refunds.txt"))
        .await
        .unwrap();
    store.remove(&uploaded).delete_file().await.unwrap();

    assert_eq!(
        existing,
        StoreDocument {
            id: "file-1".into(),
            file_id: Some("file-1".into())
        }
    );
    assert_eq!(uploaded.file_id.as_deref(), Some("file-2"));
    http.assert_sent(|request| {
        request.url().ends_with("/vector_stores/vs_123/files")
            && request.data() == json!({ "file_id": "file-1", "attributes": { "author": "Taylor", "year": 2026 } })
    });
    http.assert_sent(|request| request.has_file("file", "refunds.txt"));
    http.assert_sent(|request| {
        request.url().ends_with("/vector_stores/vs_123/files") && request.data() == json!({ "file_id": "file-2" })
    });
    http.assert_sent(|request| {
        request.method() == Method::DELETE && request.url().ends_with("/vector_stores/vs_123/files/file-2")
    });
    http.assert_sent(|request| {
        request.method() == Method::DELETE && request.url() == "https://api.openai.com/v1/files/file-2"
    });
}

#[laravel::test(app = support::gemini)]
async fn gemini_creates_gets_and_deletes_file_search_stores() {
    let http = client::fake()
        .with(
            "generativelanguage.googleapis.com/v1beta/fileSearchStores",
            gemini_store(),
        )
        .with(
            "generativelanguage.googleapis.com/v1beta/fileSearchStores/kb-123*",
            gemini_store(),
        )
        .prevent_stray_requests();

    let store = ai::stores::create("Knowledge Base").await.unwrap();
    let fetched = ai::stores::get("kb-123").await.unwrap();
    ai::stores::delete(&store.id).await.unwrap();

    assert_eq!(store.id, "fileSearchStores/kb-123");
    assert_eq!((store.file_counts.completed, store.file_counts.pending), (2, 1));
    assert!(store.ready);
    assert_eq!(fetched, store);
    http.assert_sent(|request| {
        request.method() == Method::POST
            && request.url() == format!("{GEMINI}/fileSearchStores")
            && request.has_header("x-goog-api-key", "gemini-key")
            && request.data() == json!({ "displayName": "Knowledge Base" })
    });
    http.assert_sent(|request| {
        request.method() == Method::GET && request.url() == format!("{GEMINI}/fileSearchStores/kb-123")
    });
    http.assert_sent(|request| {
        request.method() == Method::DELETE && request.url() == format!("{GEMINI}/fileSearchStores/kb-123?force=true")
    });
}

#[laravel::test(app = support::gemini)]
async fn gemini_imports_files_and_removes_documents() {
    let http = client::fake()
        .with(
            "fileSearchStores/kb-123:importFile",
            json!({
                "name": "fileSearchStores/kb-123/operations/op-1", "done": true,
                "response": { "parent": "fileSearchStores/kb-123", "documentName": "fileSearchStores/kb-123/documents/doc-9" },
            }),
        )
        .with("fileSearchStores/kb-123/documents/doc-9*", json!({}))
        .with("fileSearchStores/kb-123", gemini_store())
        .with("v1beta/files/abc", json!({}))
        .prevent_stray_requests();
    let store = ai::stores::get("fileSearchStores/kb-123").await.unwrap();

    let document = store
        .add(Document::from_id("files/abc"))
        .metadata("author", "Taylor")
        .metadata("year", 2026)
        .metadata("tags", json!(["a", "b"]))
        .await
        .unwrap();
    store.remove(&document).delete_file().await.unwrap();

    assert_eq!(
        document,
        StoreDocument {
            id: "doc-9".into(),
            file_id: Some("files/abc".into())
        }
    );
    http.assert_sent(|request| {
        request.url() == format!("{GEMINI}/fileSearchStores/kb-123:importFile")
            && request.data()
                == json!({
                    "fileName": "files/abc",
                    "customMetadata": [
                        { "key": "author", "stringValue": "Taylor" },
                        { "key": "year", "numericValue": 2026 },
                        { "key": "tags", "stringListValue": { "values": ["a", "b"] } },
                    ],
                })
    });
    http.assert_sent(|request| {
        request.method() == Method::DELETE
            && request.url() == format!("{GEMINI}/fileSearchStores/kb-123/documents/doc-9?force=true")
    });
    // The document's id isn't the file's, so the file's own id is deleted.
    http.assert_sent(|request| request.method() == Method::DELETE && request.url() == format!("{GEMINI}/files/abc"));
}

#[laravel::test(app = support::gemini)]
async fn a_failed_gemini_import_is_an_error() {
    let _http = client::fake()
        .with(
            "fileSearchStores/kb-123:importFile",
            json!({ "name": "op-1", "done": true, "error": { "code": 3, "message": "Unsupported file type" } }),
        )
        .with("fileSearchStores/kb-123", gemini_store());
    let store = ai::stores::get("kb-123").await.unwrap();

    let error = store.add(Document::from_id("files/abc")).await.unwrap_err();

    assert!(matches!(
        ai_error(&error),
        ai::Error::Api { provider: Provider::Gemini, message, .. } if message == "Unsupported file type"
    ));
}

#[laravel::test(app = support::gemini)]
async fn a_gemini_store_id_is_what_file_search_takes() {
    let http = client::fake().with("v1beta/fileSearchStores", gemini_store()).with(
        "v1beta/interactions*",
        json!({
            "id": "int_1", "model": "gemini-4-hydrogen", "status": "completed",
            "steps": [{ "type": "model_output", "content": [{ "type": "text", "text": "Hi" }] }],
            "usage": { "total_input_tokens": 1, "total_output_tokens": 1 },
        }),
    );

    let store = ai::stores::create("Knowledge Base").await.unwrap();
    Researcher(store.id).prompt("Refunds?").await.unwrap();

    http.assert_sent(|request| {
        request.data()["tools"]
            == json!([{ "type": "file_search", "file_search_store_names": ["fileSearchStores/kb-123"] }])
    });
}

#[laravel::test(app = support::openai)]
async fn an_openai_store_id_is_what_file_search_takes() {
    let http = client::fake()
        .with("api.openai.com/v1/vector_stores", openai_store("completed"))
        .with(
            "api.openai.com/v1/responses",
            json!({
                "id": "resp_1", "object": "response", "model": "gpt-6.2-sol", "status": "completed", "error": null,
                "output": [{ "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                    "content": [{ "type": "output_text", "text": "Hi", "annotations": [] }] }],
                "usage": { "input_tokens": 1, "output_tokens": 1 },
            }),
        );

    let store = ai::stores::create("Knowledge Base").await.unwrap();
    Researcher(store.id).prompt("Refunds?").await.unwrap();

    http.assert_sent(|request| {
        request.data()["tools"] == json!([{ "type": "file_search", "vector_store_ids": ["vs_123"] }])
    });
}

#[laravel::test(app = support::anthropic)]
async fn providers_without_stores_refuse() {
    let http = client::fake();

    let anthropic = ai::stores::create("Knowledge Base").await.unwrap_err();
    let deepseek = ai::stores::get("vs_1").provider(Provider::DeepSeek).await.unwrap_err();

    assert!(matches!(
        ai_error(&anthropic),
        ai::Error::UnsupportedStores(Provider::Anthropic)
    ));
    assert_eq!(deepseek.to_string(), "deepseek doesn't have vector stores");
    http.assert_nothing_sent();
}

#[laravel::test(app = support::openai)]
async fn provider_errors_come_back_as_api_errors() {
    let _http = client::fake().with(
        "api.openai.com/v1/vector_stores/*",
        client::response()
            .status(404)
            .json(json!({ "error": { "type": "invalid_request_error", "message": "No vector store found" } })),
    );

    let error = ai::stores::delete("vs_missing").await.unwrap_err();

    assert!(matches!(ai_error(&error), ai::Error::Api { status: Some(404), .. }));
}

#[laravel::test(app = support::openai)]
async fn the_fake_records_stores_and_their_files(app: Application) {
    let ai = app.swap(Ai::fake());
    let http = client::fake();

    ai.assert_no_stores_created();
    ai.assert_no_stores_deleted();

    let created = ai::stores::create("Knowledge Base")
        .description("Manuals.")
        .await
        .unwrap();
    let store = ai::stores::get("store_id").await.unwrap();
    store.add(Document::from_id("added_id")).await.unwrap();
    let uploaded = store
        .add(Document::from_string("Hello, World!", "text/plain").named("hello.txt"))
        .await
        .unwrap();
    store.remove("removed_id").await.unwrap();
    store.remove(&uploaded).delete_file().await.unwrap();
    ai::stores::delete("store_id").await.unwrap();

    assert_eq!(created.id, ai::stores::fake_id("Knowledge Base"));
    ai.assert_store_created("Knowledge Base");
    ai.assert_store_not_created("Other Store");
    assert_eq!(ai.created_stores()[0].description.as_deref(), Some("Manuals."));
    ai.assert_added("store_id", "added_id");
    ai.assert_added("store_id", &ai::files::fake_id("hello.txt"));
    ai.assert_not_added("store_id", "other_file_id");
    ai.assert_not_added("other_store", "added_id");
    assert!(
        ai.added_files()
            .iter()
            .any(|added| added.file.name() == Some("hello.txt"))
    );
    ai.assert_file_stored(|file| file.text() == "Hello, World!");
    ai.assert_removed("store_id", "removed_id");
    ai.assert_not_removed("store_id", "other_file_id");
    ai.assert_file_deleted(&ai::files::fake_id("hello.txt"));
    ai.assert_file_not_deleted("removed_id");
    ai.assert_store_deleted("store_id");
    ai.assert_store_not_deleted("other_store_id");
    http.assert_nothing_sent();
}

#[laravel::test(app = support::openai)]
async fn store_operations_fire_events(app: Application) {
    let _ai = app.swap(Ai::fake());
    let events = event::fake();

    let store = ai::stores::create("Knowledge Base").await.unwrap();
    store.add(Document::from_id("file-1")).await.unwrap();
    store.remove("file-1").await.unwrap();
    store.delete().await.unwrap();

    events.assert_dispatched_where::<CreatingStore>(|event| event.name == "Knowledge Base");
    events.assert_dispatched_where::<StoreCreated>(|event| event.store == store);
    events
        .assert_dispatched_where::<AddingFileToStore>(|event| event.store_id == store.id && event.file_id == "file-1");
    events.assert_dispatched_where::<FileAddedToStore>(|event| event.document_id == "file-1");
    events.assert_dispatched_where::<RemovingFileFromStore>(|event| event.document_id == "file-1");
    events.assert_dispatched_where::<FileRemovedFromStore>(|event| event.store_id == store.id);
    events.assert_dispatched_where::<StoreDeleted>(|event| event.id == store.id && event.provider == Provider::OpenAi);
}
