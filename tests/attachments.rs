mod support;

use ai::{Ai, Attachment, Document, Image, Message};
use laravel::http::client;
use laravel::storage;
use laravel::testing::prelude::*;
use serde_json::{Value, json};

/// `hello`, base64-encoded.
const HELLO: &str = "aGVsbG8=";

fn anthropic_reply() -> Value {
    json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{ "type": "text", "text": "Done." }], "stop_reason": "end_turn",
        "usage": { "input_tokens": 1, "output_tokens": 1 },
    })
}

#[laravel::test(app = support::anthropic)]
async fn anthropic_reads_images_and_documents_before_the_text() {
    let http = client::fake()
        .with("api.anthropic.com/v1/messages", anthropic_reply())
        .prevent_stray_requests();

    ai::agent("")
        .prompt("What are these?")
        .attachments([
            Image::from_base64(HELLO, "image/png"),
            Image::from_url("https://example.com/cat.jpg"),
            Document::from_id("file_1"),
            Document::from_bytes("%PDF", "application/pdf").named("Invoice"),
            Document::from_string("a,b\n1,2", "text/csv"),
        ])
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.data()["messages"]
            == json!([{
                "role": "user",
                "content": [
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": HELLO } },
                    { "type": "image", "source": { "type": "url", "url": "https://example.com/cat.jpg" } },
                    { "type": "document", "source": { "type": "file", "file_id": "file_1" } },
                    {
                        "type": "document",
                        "source": { "type": "base64", "media_type": "application/pdf", "data": "JVBERg==" },
                        "title": "Invoice",
                    },
                    { "type": "document", "source": { "type": "text", "media_type": "text/plain", "data": "a,b\n1,2" } },
                    { "type": "text", "text": "What are these?" },
                ],
            }])
    });
}

#[laravel::test(app = support::anthropic)]
async fn earlier_messages_keep_their_attachments() {
    let http = client::fake().with("api.anthropic.com/v1/messages", anthropic_reply());

    ai::agent("")
        .messages([
            Message::user("").with_attachments([Image::from_base64(HELLO, "image/webp")]),
            Message::assistant("A cat."),
        ])
        .prompt("What colour?")
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.data()["messages"][0]
            == json!({
                "role": "user",
                "content": [{ "type": "image", "source": { "type": "base64", "media_type": "image/webp", "data": HELLO } }],
            })
    });
}

#[laravel::test(app = support::anthropic)]
async fn files_are_read_from_disk_and_storage_when_sent() -> laravel::Result<()> {
    let path = std::env::temp_dir().join(format!("laravel-ai-sdk-{}.png", std::process::id()));
    std::fs::write(&path, "hello")?;
    let disk = storage::fake("local")?;
    disk.put("reports/march.pdf", "%PDF").await?;
    let http = client::fake().with("api.anthropic.com/v1/messages", anthropic_reply());

    ai::agent("")
        .prompt("Compare")
        .attachments([Image::from_path(&path), Document::from_storage("reports/march.pdf")])
        .await?;

    std::fs::remove_file(&path)?;
    http.assert_sent(|request| {
        let content = &request.data()["messages"][0]["content"];

        content[0]
            == json!({ "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": HELLO } })
            && content[1]
                == json!({
                    "type": "document",
                    "source": { "type": "base64", "media_type": "application/pdf", "data": "JVBERg==" },
                    "title": "march.pdf",
                })
    });

    Ok(())
}

#[laravel::test(app = support::anthropic)]
async fn a_missing_file_fails_the_prompt() {
    let _http = client::fake().prevent_stray_requests();

    let result = ai::agent("")
        .prompt("Read it")
        .attachments([Document::from_path("/nonexistent/receipt.pdf")])
        .await;

    assert!(result.is_err());
}

#[laravel::test(app = support::openai)]
async fn openai_sends_input_images_and_files_after_the_text() {
    let reply = json!({
        "id": "resp_1", "object": "response", "model": "gpt-6.2-sol", "status": "completed", "error": null,
        "output": [{ "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{ "type": "output_text", "text": "Done.", "annotations": [] }] }],
        "usage": { "input_tokens": 1, "output_tokens": 1 },
    });
    let http = client::fake().with("api.openai.com/v1/responses", reply);

    ai::agent("")
        .prompt("What are these?")
        .attachments([
            Image::from_base64(HELLO, "image/png"),
            Image::from_id("file_1"),
            Document::from_url("https://example.com/terms.pdf"),
            Document::from_string("# Notes", "text/markdown"),
        ])
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.data()["input"]
            == json!([{
                "role": "user",
                "content": [
                    { "type": "input_text", "text": "What are these?" },
                    { "type": "input_image", "image_url": format!("data:image/png;base64,{HELLO}") },
                    { "type": "input_image", "file_id": "file_1" },
                    { "type": "input_file", "file_url": "https://example.com/terms.pdf" },
                    { "type": "input_file", "file_data": "data:text/markdown;base64,IyBOb3Rlcw==", "filename": "document.md" },
                ],
            }])
    });
}

#[laravel::test(app = support::gemini)]
async fn gemini_sends_inline_data_and_uris() {
    let reply = json!({
        "id": "int_1", "model": "gemini-4-hydrogen", "status": "completed",
        "steps": [{ "type": "model_output", "content": [{ "type": "text", "text": "Done." }] }],
        "usage": { "total_input_tokens": 1, "total_output_tokens": 1 },
    });
    let http = client::fake().with("generativelanguage.googleapis.com/v1beta/interactions*", reply);

    ai::agent("")
        .prompt("What are these?")
        .attachments([
            Image::from_base64(HELLO, "image/jpeg"),
            Document::from_id("https://generativelanguage.googleapis.com/v1beta/files/abc")
                .with_mime_type("application/pdf"),
        ])
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.data()["input"]
            == json!([{
                "type": "user_input",
                "content": [
                    { "type": "text", "text": "What are these?" },
                    { "type": "image", "data": HELLO, "mime_type": "image/jpeg" },
                    {
                        "type": "document",
                        "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc",
                        "mime_type": "application/pdf",
                    },
                ],
            }])
    });
}

#[laravel::test(app = support::deepseek)]
async fn deepseek_takes_images_but_not_documents() {
    let reply = json!({
        "id": "c_1", "model": "deepseek-chat",
        "choices": [{ "message": { "role": "assistant", "content": "Done." }, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1 },
    });
    let http = client::fake().with("api.deepseek.com/v1/chat/completions", reply);

    ai::agent("")
        .prompt("What is this?")
        .attachments([Image::from_url("https://example.com/cat.jpg")])
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.data()["messages"].as_array().unwrap().last()
            == Some(&json!({
                "role": "user",
                "content": [
                    { "type": "text", "text": "What is this?" },
                    { "type": "image_url", "image_url": { "url": "https://example.com/cat.jpg" } },
                ],
            }))
    });

    let error = ai::agent("")
        .prompt("Summarize")
        .attachments([Document::from_string("Notes", "text/plain")])
        .await
        .unwrap_err();

    assert!(matches!(
        error.downcast_ref::<ai::Error>(),
        Some(ai::Error::UnsupportedAttachment {
            attachment: "documents",
            ..
        })
    ));
}

#[laravel::test(app = support::anthropic)]
async fn the_fake_records_attachments(app: Application) {
    let ai = app.swap(Ai::fake().respond("A receipt."));

    ai::agent("")
        .prompt("What is it?")
        .attachments([Image::from_storage("receipts/1.jpg")])
        .await
        .unwrap();

    ai.assert_prompted(|prompt| prompt.attachments == [Image::from_storage("receipts/1.jpg")]);
}

#[test]
fn attachments_serialize_as_laravel_ai_stores_them() {
    let attachments = [
        Image::from_base64(HELLO, "image/png"),
        Image::from_path("/tmp/cat.jpg"),
        Document::from_disk("s3", "reports/march.pdf").named("March"),
        Document::from_url("https://example.com/terms.pdf"),
        Image::from_id("file_1"),
    ];

    let stored = serde_json::to_value(&attachments).unwrap();

    assert_eq!(
        stored,
        json!([
            { "type": "base64-image", "base64": HELLO, "mime": "image/png" },
            { "type": "local-image", "path": "/tmp/cat.jpg" },
            { "type": "stored-document", "name": "March", "path": "reports/march.pdf", "disk": "s3" },
            { "type": "remote-document", "url": "https://example.com/terms.pdf" },
            { "type": "provider-image", "id": "file_1" },
        ])
    );
    assert_eq!(serde_json::from_value::<Vec<Attachment>>(stored).unwrap(), attachments);

    let message: Message = serde_json::from_value(json!({ "role": "user", "content": "Hi" })).unwrap();
    assert!(message.attachments.is_empty());
    assert!(serde_json::from_value::<Attachment>(json!({ "type": "local-video", "path": "a.mp4" })).is_err());
}

#[test]
fn names_default_to_the_file_name() {
    assert_eq!(Image::from_path("/tmp/cat.jpg").name(), Some("cat.jpg"));
    assert_eq!(Document::from_storage("reports/march.pdf").name(), Some("march.pdf"));
    assert_eq!(Document::from_url("https://example.com/a.pdf").name(), None);
    assert!(Image::from_url("https://example.com/a.png").is_image());
}
