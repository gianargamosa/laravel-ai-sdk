mod support;

use ai::events::{GeneratingImage, ImageFailedOver, ImageGenerated};
use ai::{Ai, AiServiceProvider, GenerateImage, Image, ImageQuality, Provider};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel::{event, queue, storage};
use serde_json::{Value, json};
use support::ai_error;

const OPENAI: &str = "api.openai.com/v1/images/generations";
const OPENAI_EDITS: &str = "api.openai.com/v1/images/edits";
const XAI: &str = "api.x.ai/v1/images/generations";
const XAI_EDITS: &str = "api.x.ai/v1/images/edits";
const GEMINI: &str = "generativelanguage.googleapis.com/v1beta/interactions";

fn app() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([
            ("OPENAI_API_KEY", "openai-key"),
            ("GEMINI_API_KEY", "gemini-key"),
            ("XAI_API_KEY", "xai-key"),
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
            ("AI_IMAGES_PROVIDER", "openai"),
            ("AI_IMAGES_MODEL", "gpt-image-3"),
            ("OPENAI_API_KEY", "openai-key"),
        ])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create()
}

fn base64(bytes: &[u8]) -> String {
    STANDARD.encode(bytes)
}

fn openai_image(bytes: &[u8]) -> Value {
    json!({
        "created": 1, "output_format": "webp",
        "data": [{ "b64_json": base64(bytes) }],
        "usage": { "input_tokens": 12, "output_tokens": 4160, "total_tokens": 4172 },
    })
}

fn xai_image(bytes: &[u8]) -> Value {
    json!({ "data": [{ "b64_json": base64(bytes) }] })
}

fn gemini_image(bytes: &[u8]) -> Value {
    json!({
        "id": "int_1", "status": "completed", "model": "gemini-3.1-flash-image",
        "steps": [
            { "type": "user_input", "content": [{ "type": "text", "text": "A donut" }] },
            { "type": "model_output", "content": [
                { "type": "text", "text": "Here's your donut." },
                { "type": "image", "mime_type": "image/jpeg", "data": base64(bytes) },
            ] },
        ],
        "usage": { "total_input_tokens": 9, "total_output_tokens": 1290 },
    })
}

#[laravel::test(app = app)]
async fn gemini_is_the_default_and_generates_through_an_interaction() {
    let http = client::fake().with(GEMINI, gemini_image(b"donut"));

    let image = ai::image("A donut").landscape().await.unwrap();

    assert_eq!(image.bytes, b"donut");
    assert_eq!((image.mime_type.as_str(), image.extension()), ("image/jpeg", "jpg"));
    assert_eq!(
        (image.provider, image.model.as_str()),
        (Provider::Gemini, "gemini-3.1-flash-image")
    );
    assert_eq!((image.usage.input_tokens, image.usage.output_tokens), (9, 1290));
    http.assert_sent(|request| {
        request.has_header("x-goog-api-key", "gemini-key")
            && request.data()
                == json!({
                    "model": "gemini-3.1-flash-image",
                    "input": [{ "type": "text", "text": "A donut" }],
                    "response_format": { "type": "image", "image_size": "1K", "aspect_ratio": "3:2" },
                    "store": false,
                })
    });
}

#[laravel::test(app = app)]
async fn gemini_sizes_by_quality_and_reads_reference_images() {
    let http = client::fake().with(GEMINI, gemini_image(b"donut"));

    ai::image("Make it pink")
        .provider(Provider::Gemini)
        .quality(ImageQuality::High)
        .attachments([Image::from_bytes(b"photo", "image/png")])
        .await
        .unwrap();

    http.assert_sent(|request| {
        let body = request.data();

        body["response_format"] == json!({ "type": "image", "image_size": "4K" })
            && body["input"][1] == json!({ "type": "image", "data": base64(b"photo"), "mime_type": "image/png" })
    });
}

#[laravel::test(app = app)]
async fn openai_maps_ratios_to_sizes() {
    let http = client::fake().with(OPENAI, openai_image(b"cat"));

    let image = ai::image("A cat")
        .provider(Provider::OpenAi)
        .portrait()
        .quality(ImageQuality::Medium)
        .await
        .unwrap();

    assert_eq!(image.bytes, b"cat");
    assert_eq!(image.mime_type, "image/webp");
    assert_eq!(image.model, "gpt-image-2.5-flare");
    assert_eq!(image.usage.total_tokens(), 4172);
    http.assert_sent(|request| {
        request.has_header("authorization", "Bearer openai-key")
            && request.data()
                == json!({
                    "model": "gpt-image-2.5-flare", "prompt": "A cat",
                    "size": "1024x1536", "quality": "medium", "moderation": "low",
                })
    });
}

#[laravel::test(app = app)]
async fn openai_asks_older_models_for_base64_and_passes_other_sizes_through() {
    let http = client::fake().with(OPENAI, openai_image(b"cat"));

    ai::image("A cat")
        .provider(Provider::OpenAi)
        .model("dall-e-3")
        .size("1792x1024")
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.data()
            == json!({ "model": "dall-e-3", "prompt": "A cat", "size": "1792x1024", "response_format": "b64_json" })
    });
}

#[laravel::test(app = app)]
async fn openai_edits_reference_images() {
    let http = client::fake()
        .with(OPENAI_EDITS, openai_image(b"edited"))
        .prevent_stray_requests();

    let image = ai::image("Add a hat")
        .provider(Provider::OpenAi)
        .square()
        .attachments([
            Image::from_bytes(b"photo", "image/png"),
            Image::from_url("https://example.com/hat.png"),
            Image::from_id("file_1"),
        ])
        .await
        .unwrap();

    assert_eq!(image.bytes, b"edited");
    http.assert_sent(|request| {
        let body = request.data();

        body["size"] == "1024x1024"
            && body["images"]
                == json!([
                    { "image_url": format!("data:image/png;base64,{}", base64(b"photo")) },
                    { "image_url": "https://example.com/hat.png" },
                    { "file_id": "file_1" },
                ])
    });
}

#[laravel::test(app = app)]
async fn xai_takes_an_aspect_ratio_and_resolution() {
    let http = client::fake().with(XAI, xai_image(b"grok"));

    let image = ai::image("A robot")
        .provider(Provider::Xai)
        .landscape()
        .quality(ImageQuality::High)
        .await
        .unwrap();

    assert_eq!(
        (image.bytes.as_slice(), image.mime_type.as_str()),
        (&b"grok"[..], "image/jpeg")
    );
    assert_eq!(image.model, "grok-imagine-image-2.0");
    http.assert_sent(|request| {
        request.has_header("authorization", "Bearer xai-key")
            && request.data()
                == json!({
                    "model": "grok-imagine-image-2.0", "prompt": "A robot", "response_format": "b64_json",
                    "aspect_ratio": "3:2", "resolution": "2k",
                })
    });
}

#[laravel::test(app = app)]
async fn xai_edits_from_image_urls() {
    let http = client::fake().with(XAI_EDITS, xai_image(b"grok"));

    ai::image("Make it red")
        .provider(Provider::Xai)
        .attachments([Image::from_url("https://example.com/car.jpg")])
        .await
        .unwrap();
    ai::image("Combine them")
        .provider(Provider::Xai)
        .attachments([
            Image::from_url("https://example.com/a.jpg"),
            Image::from_bytes(b"b", "image/png"),
        ])
        .await
        .unwrap();
    let id = ai::image("Hi")
        .provider(Provider::Xai)
        .attachments([Image::from_id("file_1")])
        .await
        .unwrap_err();

    http.assert_sent(|request| {
        request.data()["image"] == json!({ "type": "image_url", "url": "https://example.com/car.jpg" })
    });
    http.assert_sent(|request| {
        request.data()["images"][1]
            == json!({ "type": "image_url", "url": format!("data:image/png;base64,{}", base64(b"b")) })
    });
    assert!(matches!(
        ai_error(&id),
        ai::Error::UnsupportedAttachment {
            provider: Provider::Xai,
            ..
        }
    ));
}

#[laravel::test(app = configured)]
async fn the_provider_and_model_come_from_the_environment() {
    let http = client::fake().with(OPENAI, openai_image(b"cat"));

    let image = ai::image("A cat").await.unwrap();

    assert_eq!(
        (image.provider, image.model.as_str()),
        (Provider::OpenAi, "gpt-image-3")
    );
    http.assert_sent(|request| request.data()["model"] == "gpt-image-3");
}

#[laravel::test(app = configured)]
async fn the_configured_model_belongs_to_the_configured_provider(app: Application) {
    let ai = app.swap(Ai::fake());

    let image = ai::image("A cat").provider(Provider::Xai).await.unwrap();

    assert_eq!(image.model, "grok-imagine-image-2.0");
    ai.assert_image_generated(|image| image.provider == Provider::Xai);
}

#[laravel::test(app = app)]
async fn images_are_stored_on_a_disk() {
    let _http = client::fake().with(OPENAI, openai_image(b"cat"));
    let local = storage::fake("local").unwrap();
    let public = storage::fake("public").unwrap();

    let image = ai::image("A cat").provider(Provider::OpenAi).await.unwrap();
    let random = image.store("cats").await.unwrap();
    let named = image.store_as("cats", "tom.webp").disk("public").await.unwrap();
    let public_random = image.store_publicly("").await.unwrap();
    let public_named = image.store_publicly_as("cats/", "felix.webp").await.unwrap();

    assert!(random.starts_with("cats/") && random.ends_with(".webp"));
    assert_eq!(random.len(), "cats/".len() + 40 + ".webp".len());
    local.assert_contents(&random, b"cat").await;
    assert_eq!(
        (named.as_str(), public_named.as_str()),
        ("cats/tom.webp", "cats/felix.webp")
    );
    public.assert_contents("cats/tom.webp", b"cat").await;
    public.assert_contents("cats/felix.webp", b"cat").await;
    assert!(!public_random.contains('/'));
    public.assert_exists(&public_random).await;
}

#[laravel::test(app = app)]
async fn errors_come_back_as_ai_errors() {
    let _http = client::fake()
        .with(
            OPENAI,
            client::response().status(400).json(json!({
                "error": { "type": "invalid_request_error", "message": "Your prompt was rejected." },
            })),
        )
        .with(XAI, json!({ "data": [] }));

    let rejected = ai::image("A cat").provider(Provider::OpenAi).await.unwrap_err();
    let empty = ai::image("A cat").provider(Provider::Xai).await.unwrap_err();

    assert!(matches!(
        ai_error(&rejected),
        ai::Error::Api { provider: Provider::OpenAi, status: Some(400), message, .. } if message == "Your prompt was rejected."
    ));
    assert!(matches!(
        ai_error(&empty),
        ai::Error::UnexpectedResponse {
            provider: Provider::Xai,
            ..
        }
    ));
}

#[laravel::test(app = app)]
async fn rejects_blank_prompts_documents_and_providers_without_images() {
    let http = client::fake();

    let blank = ai::image("  ").await.unwrap_err();
    let anthropic = ai::image("A cat").provider(Provider::Anthropic).await.unwrap_err();
    let document = ai::image("A cat")
        .provider(Provider::OpenAi)
        .attachments([ai::Document::from_string("hi", "text/plain")])
        .await
        .unwrap_err();

    assert!(matches!(ai_error(&blank), ai::Error::BlankImagePrompt));
    assert!(matches!(
        ai_error(&anthropic),
        ai::Error::UnsupportedImages(Provider::Anthropic)
    ));
    assert!(matches!(
        ai_error(&document),
        ai::Error::UnsupportedAttachment {
            attachment: "documents",
            ..
        }
    ));
    http.assert_nothing_sent();
}

#[laravel::test(app = app)]
async fn an_unavailable_provider_fails_over_to_the_next() {
    let http = client::fake()
        .with(
            GEMINI,
            client::response().status(429).json(json!({
                "error": { "code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Slow down" },
            })),
        )
        .with(OPENAI, openai_image(b"cat"))
        .prevent_stray_requests();
    let events = event::fake();

    let image = ai::image("A cat")
        .failover([Provider::Anthropic, Provider::OpenAi])
        .await
        .unwrap();

    assert_eq!(
        (image.provider, image.model.as_str()),
        (Provider::OpenAi, "gpt-image-2.5-flare")
    );
    http.assert_sent(|request| request.url().contains("generativelanguage"));
    events.assert_dispatched_where::<ImageFailedOver>(|event| event.provider == Provider::Gemini);
    events.assert_dispatched_times::<GeneratingImage>(2);
    events.assert_dispatched_where::<ImageGenerated>(|event| {
        event.response.provider == Provider::OpenAi && event.prompt == "A cat"
    });
}

#[laravel::test(app = app)]
async fn the_fake_records_images_and_answers_with_placeholders(app: Application) {
    let ai = app.swap(Ai::fake().image(b"first".to_vec()));
    let http = client::fake();

    let first = ai::image("A donut")
        .square()
        .quality(ImageQuality::Low)
        .attachments([Image::from_url("https://example.com/plate.png")])
        .await
        .unwrap();
    let second = ai::image("A bagel").landscape().await.unwrap();

    assert_eq!(
        (first.bytes.as_slice(), second.bytes.as_slice()),
        (&b"first"[..], &b"fake-image-content"[..])
    );
    assert_eq!(
        (second.provider, second.mime_type.as_str()),
        (Provider::Gemini, "image/png")
    );
    ai.assert_image_generated(|image| {
        image.contains("donut") && image.is_square() && image.quality == Some(ImageQuality::Low)
    });
    ai.assert_image_generated(|image| image.is_landscape() && image.attachments.is_empty());
    ai.assert_image_not_generated(|image| image.is_portrait());
    assert_eq!(ai.images().len(), 2);
    http.assert_nothing_sent();
}

#[laravel::test(app = app)]
async fn the_fake_can_compute_images_or_prevent_strays(app: Application) {
    let ai = app.swap(Ai::fake().image_using(|image| image.prompt.to_uppercase().into_bytes()));
    assert_eq!(ai::image("cat").await.unwrap().bytes, b"CAT");
    ai.assert_image_generated(|image| image.prompt == "cat");

    let ai = app.swap(Ai::fake().prevent_stray_images());
    ai.assert_no_images_generated();
    let error = ai::image("A dog").await.unwrap_err();
    assert!(matches!(ai_error(&error), ai::Error::NoFakeImage(prompt) if prompt == "A dog"));
}

#[laravel::test(app = app)]
async fn queued_images_carry_their_options() {
    let queue = queue::fake();

    ai::image("A cat")
        .provider(Provider::OpenAi)
        .landscape()
        .attachments([Image::from_storage("cats/tom.png")])
        .queue()
        .store_as("cats", "felix.png")
        .disk("public")
        .on_queue("images")
        .await
        .unwrap();

    queue.assert_pushed_where::<GenerateImage>(|job| {
        job.prompt == "A cat"
            && job.provider == Some(Provider::OpenAi)
            && job.size.as_deref() == Some("3:2")
            && job.attachments.len() == 1
            && job.name.as_deref() == Some("felix.png")
            && job.disk.as_deref() == Some("public")
            && job.queue() == "images"
    });
}

#[laravel::test(app = app)]
async fn a_worker_generates_and_stores_the_image(app: Application) {
    let ai = app.swap(Ai::fake().image(b"cat".to_vec()));
    let disk = storage::fake("public").unwrap();

    ai::image("A cat")
        .queue()
        .store_as("cats", "felix.png")
        .disk("public")
        .await
        .unwrap();

    ai.assert_image_generated(|image| image.prompt == "A cat");
    disk.assert_contents("cats/felix.png", b"cat").await;
}
