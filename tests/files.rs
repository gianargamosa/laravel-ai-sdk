mod support;

use ai::events::{FileDeleted, FileStored, StoringFile};
use ai::{Ai, Document, Image, Provider};
use laravel::event;
use laravel::http::{Method, client};
use laravel::storage;
use laravel::testing::prelude::*;
use serde_json::json;
use support::ai_error;

const GEMINI_UPLOAD: &str = "generativelanguage.googleapis.com/upload/v1beta/files";
const GEMINI_SESSION: &str = "https://uploads.example.test/session-1";

#[laravel::test(app = support::openai)]
async fn openai_uploads_a_file_for_models_to_read() {
    let http = client::fake()
        .with(
            "api.openai.com/v1/files",
            json!({ "id": "file-abc", "object": "file", "filename": "hello.txt", "purpose": "user_data" }),
        )
        .prevent_stray_requests();

    let stored = ai::files::put(Document::from_string("Hello!", "text/plain").named("hello.txt"))
        .await
        .unwrap();

    assert_eq!(stored.id, "file-abc");
    assert_eq!(
        (stored.provider, stored.mime_type.as_deref()),
        (Provider::OpenAi, Some("text/plain"))
    );
    assert_eq!(stored.document(), Document::from_id("file-abc"));
    http.assert_sent(|request| {
        let [file] = request.files() else { return false };

        request.method() == Method::POST
            && request.url() == "https://api.openai.com/v1/files"
            && request.has_header("authorization", "Bearer openai-key")
            && request.data()["purpose"] == "user_data"
            && request.has_file("file", "hello.txt")
            && file.content_type() == "text/plain"
            && file.contents() == b"Hello!"
    });
}

#[laravel::test(app = support::openai)]
async fn openai_gets_and_deletes_files_by_id() {
    let http = client::fake()
        .with(
            "api.openai.com/v1/files/*",
            client::sequence()
                .push(json!({ "id": "file-abc", "object": "file", "filename": "report.pdf" }))
                .push(json!({ "id": "file-abc", "object": "file", "deleted": true })),
        )
        .prevent_stray_requests();

    let file = ai::files::get("file-abc").await.unwrap();
    ai::files::delete("file-abc").await.unwrap();

    // OpenAI keeps no type, so it comes from the file's name.
    assert_eq!(file.mime_type.as_deref(), Some("application/pdf"));
    http.assert_sent(|request| {
        request.method() == Method::GET && request.url() == "https://api.openai.com/v1/files/file-abc"
    });
    http.assert_sent(|request| {
        request.method() == Method::DELETE && request.url() == "https://api.openai.com/v1/files/file-abc"
    });
}

#[laravel::test(app = support::anthropic)]
async fn anthropic_uploads_gets_and_deletes_files() {
    let http = client::fake()
        .with(
            "api.anthropic.com/v1/files",
            json!({ "id": "file_011", "type": "file", "filename": "photo.png", "mime_type": "image/png" }),
        )
        .with(
            "api.anthropic.com/v1/files/file_011",
            client::sequence()
                .push(json!({ "id": "file_011", "type": "file", "filename": "photo.png", "mime_type": "image/png" }))
                .push(json!({ "id": "file_011", "type": "file_deleted" })),
        )
        .prevent_stray_requests();

    let stored = Image::from_bytes("png", "image/png").put().await.unwrap();
    let file = ai::files::get(&stored.id).await.unwrap();
    ai::files::delete(&stored.id).await.unwrap();

    assert_eq!((stored.id.as_str(), stored.provider), ("file_011", Provider::Anthropic));
    assert_eq!(file.mime_type.as_deref(), Some("image/png"));
    http.assert_sent(|request| {
        request.url() == "https://api.anthropic.com/v1/files"
            && request.has_header("x-api-key", "anthropic-key")
            && request.has_header("anthropic-version", "2026-10-21")
            // A nameless image is named after its type.
            && request.has_file("file", "image.png")
    });
    http.assert_sent(|request| request.method() == Method::DELETE && request.url().ends_with("/files/file_011"));
}

#[laravel::test(app = support::gemini)]
async fn gemini_uploads_with_the_resumable_protocol() {
    let http = client::fake()
        .with(GEMINI_UPLOAD, client::response().header("x-goog-upload-url", GEMINI_SESSION))
        .with(
            GEMINI_SESSION,
            json!({ "file": { "name": "files/abc-123", "mimeType": "application/pdf", "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc-123" } }),
        )
        .prevent_stray_requests();

    let stored = ai::files::put(Document::from_bytes("%PDF", "application/pdf").named("report.pdf"))
        .await
        .unwrap();

    assert_eq!(stored.id, "files/abc-123");
    http.assert_sent(|request| {
        request.url() == format!("https://{GEMINI_UPLOAD}")
            && request.has_header("x-goog-api-key", "gemini-key")
            && request.has_header("x-goog-upload-protocol", "resumable")
            && request.has_header("x-goog-upload-command", "start")
            && request.has_header("x-goog-upload-header-content-length", "4")
            && request.has_header("x-goog-upload-header-content-type", "application/pdf")
            && request.data() == json!({ "file": { "display_name": "report.pdf" } })
    });
    http.assert_sent(|request| {
        request.url() == GEMINI_SESSION
            && request.has_header("x-goog-upload-offset", "0")
            && request.has_header("x-goog-upload-command", "upload, finalize")
            && request.body() == b"%PDF"
    });
}

#[laravel::test(app = support::gemini)]
async fn gemini_gets_and_deletes_files_by_name_or_id() {
    let http = client::fake()
        .with(
            "generativelanguage.googleapis.com/v1beta/files/abc-123",
            client::sequence()
                .push(json!({ "name": "files/abc-123", "mimeType": "text/plain", "state": "ACTIVE" }))
                .push(json!({})),
        )
        .prevent_stray_requests();

    let file = ai::files::get("files/abc-123").await.unwrap();
    ai::files::delete("abc-123").await.unwrap();

    assert_eq!(
        (file.id.as_str(), file.mime_type.as_deref()),
        ("files/abc-123", Some("text/plain"))
    );
    http.assert_sent(|request| {
        request.method() == Method::DELETE && request.has_header("x-goog-api-key", "gemini-key")
    });
}

#[laravel::test(app = support::openai)]
async fn files_are_read_from_storage_and_urls_before_uploading() -> laravel::Result<()> {
    let disk = storage::fake("local")?;
    disk.put("manuals/router.pdf", "%PDF").await?;
    let http = client::fake()
        .with(
            "example.com/*",
            client::response()
                .header("content-type", "text/csv; charset=utf-8")
                .body("a,b"),
        )
        .with("api.openai.com/v1/files", json!({ "id": "file-abc" }));

    ai::files::put(Document::from_storage("manuals/router.pdf")).await?;
    ai::files::put(Document::from_url("https://example.com/exports/sales.csv?day=1")).await?;

    http.assert_sent(|request| {
        request.files().first().is_some_and(|file| {
            file.file_name() == "router.pdf" && file.content_type() == "application/pdf" && file.contents() == b"%PDF"
        })
    });
    http.assert_sent(|request| {
        request.files().first().is_some_and(|file| {
            file.file_name() == "sales.csv" && file.content_type() == "text/csv" && file.contents() == b"a,b"
        })
    });

    Ok(())
}

#[laravel::test(app = support::anthropic)]
async fn a_file_given_by_id_is_already_stored() {
    let http = client::fake();

    let stored = ai::files::put(Document::from_id("file_1")).await.unwrap();

    assert_eq!(stored.id, "file_1");
    http.assert_nothing_sent();
}

#[laravel::test(app = support::openai)]
async fn ids_stay_in_their_path_segment() {
    let http = client::fake().with("api.openai.com/*", json!({ "id": "x" }));

    ai::files::get("../vector_stores").await.unwrap();
    let error = ai::files::delete("..").await.unwrap_err();

    http.assert_sent(|request| request.url() == "https://api.openai.com/v1/files/..%2Fvector_stores");
    assert!(matches!(ai_error(&error), ai::Error::UnexpectedResponse { .. }));
}

#[laravel::test(app = support::openai)]
async fn provider_errors_and_unsupported_providers_fail() {
    let http = client::fake().with(
        "api.openai.com/v1/files/*",
        client::response()
            .status(404)
            .json(json!({ "error": { "type": "invalid_request_error", "message": "No such File object: file-x" } })),
    );

    let missing = ai::files::get("file-x").await.unwrap_err();
    let deepseek = ai::files::put(Document::from_string("Hi", "text/plain"))
        .provider(Provider::DeepSeek)
        .await
        .unwrap_err();

    assert_eq!(
        missing.to_string(),
        "openai returned an error (404): No such File object: file-x"
    );
    assert!(matches!(
        ai_error(&deepseek),
        ai::Error::UnsupportedFiles(Provider::DeepSeek)
    ));
    http.assert_sent_count(1);
}

#[laravel::test(app = support::anthropic)]
async fn the_fake_records_stored_and_deleted_files(app: Application) {
    let ai = app.swap(Ai::fake());
    let http = client::fake();

    ai.assert_nothing_stored();
    ai.assert_no_files_deleted();

    let named = Document::from_string("Hello, Laravel!", "text/plain")
        .named("hello.txt")
        .put()
        .await
        .unwrap();
    let nameless = ai::files::put(Document::from_string("Hi", "text/plain")).await.unwrap();
    ai::files::delete("file-id").await.unwrap();

    assert_eq!(named.id, ai::files::fake_id("hello.txt"));
    assert_eq!(nameless.id, ai::files::fake_id("Hi"));
    ai.assert_file_stored(|file| file.text() == "Hello, Laravel!" && file.mime_type == "text/plain");
    ai.assert_file_stored(|file| file.name == "document.txt" && file.provider == Provider::Anthropic);
    ai.assert_file_not_stored(|file| file.text() == "Hello, World!");
    ai.assert_file_deleted("file-id");
    ai.assert_file_not_deleted("other-id");
    assert_eq!(ai::files::get("file-id").await.unwrap().id, "file-id");
    http.assert_nothing_sent();
}

#[laravel::test(app = support::anthropic)]
async fn storing_and_deleting_fire_events(app: Application) {
    let _ai = app.swap(Ai::fake());
    let events = event::fake();

    let stored = ai::files::put(Document::from_string("Hi", "text/plain").named("hi.txt"))
        .await
        .unwrap();
    ai::files::delete(&stored.id).await.unwrap();

    events.assert_dispatched_where::<StoringFile>(|event| event.file.name() == Some("hi.txt"));
    events.assert_dispatched_where::<FileStored>(|event| event.stored == stored);
    events
        .assert_dispatched_where::<FileDeleted>(|event| event.id == stored.id && event.provider == Provider::Anthropic);
}

#[laravel::test(app = support::anthropic)]
async fn a_stored_file_is_attached_to_prompts_by_id() {
    let http = client::fake()
        .with("api.anthropic.com/v1/files", json!({ "id": "file_011" }))
        .with(
            "api.anthropic.com/v1/messages",
            json!({
                "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
                "content": [{ "type": "text", "text": "Done." }], "stop_reason": "end_turn",
                "usage": { "input_tokens": 1, "output_tokens": 1 },
            }),
        );

    let stored = ai::files::put(Document::from_bytes("%PDF", "application/pdf"))
        .await
        .unwrap();
    ai::agent("")
        .prompt("Summarize")
        .attachments([stored.document()])
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.data()["messages"][0]["content"][0]
            == json!({ "type": "document", "source": { "type": "file", "file_id": "file_011" } })
    });
}
