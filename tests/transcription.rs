mod support;

use ai::events::{GeneratingTranscription, TranscriptionGenerated};
use ai::{Ai, AiServiceProvider, PendingTranscription, Provider, Transcription, TranscriptionSegment};
use laravel::event;
use laravel::http::UploadedFile;
use laravel::http::client::{self, Attachment};
use laravel::prelude::*;
use laravel::storage;
use laravel::testing::prelude::*;
use serde_json::json;
use support::ai_error;

const OPENAI: &str = "api.openai.com/v1/audio/transcriptions";
const MISTRAL: &str = "api.mistral.ai/v1/audio/transcriptions";
const ELEVEN_LABS: &str = "api.elevenlabs.io/v1/speech-to-text";

fn app() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([
            ("OPENAI_API_KEY", "openai-key"),
            ("MISTRAL_API_KEY", "mistral-key"),
            ("ELEVENLABS_API_KEY", "eleven-key"),
        ])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .with_routing(|routing, _| {
            routing.web(|route| {
                route.post("/voice-notes", store_voice_note);
            });
        })
        .create()
}

fn configured() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([
            ("AI_TRANSCRIPTION_PROVIDER", "elevenlabs"),
            ("AI_TRANSCRIPTION_MODEL", "scribe_v3"),
            ("ELEVENLABS_API_KEY", "eleven-key"),
            ("ELEVENLABS_URL", "https://api.eu.residency.elevenlabs.io/v1/"),
            ("OPENAI_API_KEY", "openai-key"),
        ])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create()
}

fn without_keys() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([("AI_PROVIDER", "eleven"), ("ELEVENLABS_API_KEY", "")])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create()
}

#[laravel::input]
#[validate(anyone)]
struct VoiceNote {
    #[validate(required)]
    audio: UploadedFile,
}

async fn store_voice_note(Valid(note): Valid<VoiceNote>) -> laravel::Result<String> {
    let transcript = Transcription::from_upload(&note.audio)
        .await?
        .provider(Provider::Mistral)
        .await?;

    Ok(transcript.text)
}

/// A short MP3, for tests that don't care about the audio.
fn audio() -> PendingTranscription {
    Transcription::from_bytes("fake-audio", "audio/mpeg")
}

#[laravel::test(app = app)]
async fn openai_uploads_the_audio_with_gpt_transcribe() {
    let http = client::fake()
        .with(
            OPENAI,
            json!({
                "text": " Hello, world! ",
                "languages": [{ "code": "en" }],
                "usage": { "type": "tokens", "input_tokens": 14, "output_tokens": 4, "total_tokens": 18 },
            }),
        )
        .prevent_stray_requests();

    let response = Transcription::from_bytes("fake-audio", "audio/mpeg")
        .language("en")
        .await
        .unwrap();

    assert_eq!(response.text, "Hello, world!");
    assert_eq!(response.to_string(), "Hello, world!");
    assert_eq!(response.language.as_deref(), Some("en"));
    assert_eq!((response.usage.input_tokens, response.usage.output_tokens), (14, 4));
    assert_eq!(
        (response.provider, response.model.as_str()),
        (Provider::OpenAi, "gpt-transcribe")
    );
    assert!(response.segments.is_empty());
    http.assert_sent(|request| {
        let file = &request.files()[0];

        request.url() == format!("https://{OPENAI}")
            && request.has_header("authorization", "Bearer openai-key")
            && request.has_file("file", "audio.mp3")
            && (file.content_type(), file.contents()) == ("audio/mpeg", b"fake-audio".as_slice())
            // `gpt-transcribe` takes a list of languages.
            && request.data() == json!({ "model": "gpt-transcribe", "response_format": "json", "languages[]": "en" })
    });
}

#[laravel::test(app = app)]
async fn openai_diarizes_with_its_diarizing_model() {
    let http = client::fake().with(
        OPENAI,
        json!({
            "task": "transcribe", "duration": 42.7, "text": "Hi there. Hello.",
            "segments": [
                { "type": "transcript.text.segment", "id": "seg_0", "start": 0.0, "end": 1.2, "text": "Hi there.", "speaker": "A" },
                { "type": "transcript.text.segment", "id": "seg_1", "start": 1.4, "end": 2.0, "text": " Hello.", "speaker": "B" },
            ],
            "usage": { "type": "tokens", "input_tokens": 14, "output_tokens": 4, "total_tokens": 18 },
        }),
    );

    let response = Transcription::from_bytes("fake-audio", "audio/wav")
        .diarize()
        .language("en")
        .await
        .unwrap();

    assert_eq!(response.model, "gpt-4o-transcribe-diarize");
    assert_eq!(response.audio_seconds, Some(42.7));
    assert_eq!(
        response.segments,
        [
            TranscriptionSegment {
                speaker: "A".into(),
                text: "Hi there.".into(),
                start: 0.0,
                end: 1.2
            },
            TranscriptionSegment {
                speaker: "B".into(),
                text: "Hello.".into(),
                start: 1.4,
                end: 2.0
            },
        ]
    );
    http.assert_sent(|request| {
        request.has_file("file", "audio.wav")
            && request.data()
                == json!({
                    "model": "gpt-4o-transcribe-diarize",
                    "response_format": "diarized_json",
                    "chunking_strategy": "auto",
                    "language": "en",
                })
    });
}

#[laravel::test(app = app)]
async fn openai_models_that_cant_diarize_fail_before_sending() {
    let http = client::fake().with(
        OPENAI,
        json!({ "text": "Hi", "usage": { "type": "duration", "seconds": 3.5 } }),
    );

    let error = Transcription::from_bytes("fake-audio", "audio/mpeg")
        .model("gpt-transcribe")
        .diarize()
        .await
        .unwrap_err();

    assert!(matches!(
        ai_error(&error),
        ai::Error::UnsupportedDiarization { provider: Provider::OpenAi, model } if model == "gpt-transcribe"
    ));
    http.assert_nothing_sent();

    // Without diarizing, a diarizing model gives way to its plain one, which takes one language.
    let response = Transcription::from_bytes("fake-audio", "audio/mpeg")
        .model("gpt-4o-transcribe-diarize")
        .language("fr")
        .await
        .unwrap();

    assert_eq!(response.audio_seconds, Some(3.5));
    http.assert_sent(|request| request.data()["model"] == "gpt-4o-transcribe" && request.data()["language"] == "fr");
}

#[laravel::test(app = app)]
async fn mistral_sends_the_language_unless_diarizing() {
    let http = client::fake().with(
        MISTRAL,
        json!({
            "model": "voxtral-mini-transcribe-3-0", "text": "Hello world", "language": "en",
            "segments": [
                { "type": "transcription_segment", "text": "Hello", "start": 0.0, "end": 0.5, "speaker_id": "speaker_0" },
                { "type": "transcription_segment", "text": "world", "start": 0.6, "end": 1.0, "speaker_id": "speaker_1" },
            ],
            "usage": { "prompt_audio_seconds": 203, "prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20 },
        }),
    );

    let plain = Transcription::from_bytes("fake-audio", "audio/mpeg")
        .provider(Provider::Mistral)
        .language("en")
        .await
        .unwrap();
    let diarized = Transcription::from_bytes("fake-audio", "audio/mpeg")
        .provider(Provider::Mistral)
        .language("en")
        .diarize()
        .await
        .unwrap();

    assert_eq!(
        (plain.text.as_str(), plain.language.as_deref()),
        ("Hello world", Some("en"))
    );
    assert!(plain.segments.is_empty());
    assert_eq!((plain.usage.input_tokens, plain.usage.output_tokens), (12, 8));
    assert_eq!(plain.audio_seconds, Some(203.0));
    assert_eq!(plain.model, "voxtral-mini-transcribe-3-0");
    assert_eq!(diarized.segments.len(), 2);
    assert_eq!(
        (
            diarized.segments[1].speaker.as_str(),
            diarized.segments[1].text.as_str()
        ),
        ("speaker_1", "world")
    );
    http.assert_sent(|request| {
        request.has_header("authorization", "Bearer mistral-key")
            && request.has_file("file", "audio.mp3")
            && request.data() == json!({ "model": "voxtral-mini-transcribe-3-0", "language": "en" })
    });
    // Mistral rejects a language alongside timestamps.
    http.assert_sent(|request| {
        request.data()
            == json!({ "model": "voxtral-mini-transcribe-3-0", "diarize": "true", "timestamp_granularities": "segment" })
    });
}

#[laravel::test(app = app)]
async fn eleven_labs_groups_a_speakers_words_into_segments() {
    let http = client::fake().with(
        ELEVEN_LABS,
        json!({
            "language_code": "eng", "language_probability": 0.98, "text": "Hello there. Hi!",
            "audio_duration_secs": 41.2,
            "words": [
                { "type": "word", "text": "Hello", "start": 0.0, "end": 0.4, "speaker_id": "speaker_0", "logprob": 0 },
                { "type": "spacing", "text": " ", "start": 0.4, "end": 0.5, "speaker_id": "speaker_0", "logprob": 0 },
                { "type": "word", "text": "there.", "start": 0.5, "end": 0.9, "speaker_id": "speaker_0", "logprob": 0 },
                { "type": "spacing", "text": " ", "start": 0.9, "end": 1.0, "speaker_id": "speaker_0", "logprob": 0 },
                { "type": "audio_event", "text": "(laughs)", "start": 1.0, "end": 1.2, "speaker_id": "speaker_1", "logprob": 0 },
                { "type": "word", "text": "Hi!", "start": 1.3, "end": 1.6, "speaker_id": "speaker_1", "logprob": 0 },
            ],
        }),
    );

    let response = Transcription::from_bytes("fake-audio", "audio/mpeg")
        .provider(Provider::ElevenLabs)
        .language("en")
        .diarize()
        .await
        .unwrap();

    assert_eq!(response.text, "Hello there. Hi!");
    assert_eq!(
        (response.provider, response.model.as_str()),
        (Provider::ElevenLabs, "scribe_v2")
    );
    assert_eq!(response.language.as_deref(), Some("eng"));
    assert_eq!(response.audio_seconds, Some(41.2));
    assert_eq!(
        response.segments,
        [
            TranscriptionSegment {
                speaker: "speaker_0".into(),
                text: "Hello there.".into(),
                start: 0.0,
                end: 0.9
            },
            TranscriptionSegment {
                speaker: "speaker_1".into(),
                text: "Hi!".into(),
                start: 1.3,
                end: 1.6
            },
        ]
    );
    http.assert_sent(|request| {
        request.has_header("xi-api-key", "eleven-key")
            && request.header("authorization").is_none()
            && request.has_file("file", "audio.mp3")
            && request.data() == json!({ "model_id": "scribe_v2", "diarize": "true", "language_code": "en" })
    });
}

#[laravel::test(app = app)]
async fn eleven_labs_leaves_segments_out_unless_diarizing() {
    let http = client::fake().with(ELEVEN_LABS, json!({ "text": "Hello", "words": [] }));

    let response = Transcription::from_bytes("fake-audio", "audio/mpeg")
        .provider(Provider::ElevenLabs)
        .await
        .unwrap();

    assert!(response.segments.is_empty());
    assert_eq!(response.audio_seconds, None);
    http.assert_sent(|request| request.data() == json!({ "model_id": "scribe_v2", "diarize": "false" }));
}

#[laravel::test(app = app)]
async fn audio_is_read_from_disk_and_storage() -> laravel::Result<()> {
    let path = std::env::temp_dir().join(format!("laravel-ai-sdk-{}.ogg", std::process::id()));
    std::fs::write(&path, "ogg-audio")?;
    let disk = storage::fake("local")?;
    disk.put("calls/1234.wav", "wav-audio").await?;
    let calls = storage::fake("public")?;
    calls.put("support.flac", "flac-audio").await?;
    let http = client::fake().with(OPENAI, json!({ "text": "Hi" }));

    Transcription::from_path(&path).await?;
    Transcription::from_storage("calls/1234.wav").await?;
    Transcription::from_disk("public", "support.flac").await?;
    Transcription::from_base64("YmFzZTY0LWF1ZGlv", "audio/webm").await?;

    std::fs::remove_file(&path)?;
    let sent: Vec<(String, String, Vec<u8>)> = http
        .sent()
        .iter()
        .map(|request| {
            let file = &request.files()[0];

            (
                file.file_name().to_owned(),
                file.content_type().to_owned(),
                file.contents().to_vec(),
            )
        })
        .collect();
    let name = path.file_name().unwrap().to_str().unwrap().to_owned();

    assert_eq!(
        sent,
        [
            (name, "audio/ogg".to_owned(), b"ogg-audio".to_vec()),
            ("1234.wav".to_owned(), "audio/wav".to_owned(), b"wav-audio".to_vec()),
            (
                "support.flac".to_owned(),
                "audio/flac".to_owned(),
                b"flac-audio".to_vec()
            ),
            (
                "audio.webm".to_owned(),
                "audio/webm".to_owned(),
                b"base64-audio".to_vec()
            ),
        ]
    );

    Ok(())
}

#[laravel::test(app = app)]
async fn uploads_are_forwarded_with_their_names(app: Application) {
    let http = client::fake().with(MISTRAL, json!({ "text": "Call me back." }));

    app.post("/voice-notes")
        .attach(
            "audio",
            Attachment::from_data("note-audio", "note.mp3").mime("audio/mpeg"),
        )
        .await
        .assert_ok()
        .assert_see("Call me back.");

    http.assert_sent(|request| request.has_file("file", "note.mp3") && request.files()[0].contents() == b"note-audio");
}

#[laravel::test(app = app)]
async fn missing_and_empty_audio_fail_before_sending() {
    let http = client::fake();

    let missing = Transcription::from_path("/nonexistent/call.mp3").await;
    let empty = Transcription::from_bytes("", "audio/mpeg").await.unwrap_err();

    assert!(missing.is_err());
    assert!(matches!(ai_error(&empty), ai::Error::EmptyAudio));
    http.assert_nothing_sent();
}

#[laravel::test(app = app)]
async fn provider_errors_carry_their_status_and_message() {
    let _http = client::fake()
        .with(
            OPENAI,
            client::response()
                .status(429)
                .json(json!({ "error": { "type": "rate_limit_error", "message": "Rate limit exceeded" } })),
        )
        .with(
            ELEVEN_LABS,
            client::response()
                .status(401)
                .json(json!({ "detail": { "status": "invalid_api_key", "message": "Invalid API key" } })),
        )
        .with(
            MISTRAL,
            client::response()
                .status(422)
                .json(json!({ "detail": [{ "loc": ["body", "file"], "msg": "Field required", "type": "missing" }] })),
        );

    let openai = audio().await.unwrap_err();
    let eleven_labs = audio().provider(Provider::ElevenLabs).await.unwrap_err();
    let mistral = audio().provider(Provider::Mistral).await.unwrap_err();

    assert_eq!(
        openai.to_string(),
        "openai returned an error (429): Rate limit exceeded"
    );
    assert!(matches!(
        ai_error(&eleven_labs),
        ai::Error::Api { provider: Provider::ElevenLabs, status: Some(401), kind, message }
            if kind == "invalid_api_key" && message == "Invalid API key"
    ));
    assert!(matches!(
        ai_error(&mistral),
        ai::Error::Api { status: Some(422), message, .. } if message == "Field required"
    ));
}

#[laravel::test(app = app)]
async fn providers_without_transcription_are_rejected() {
    let http = client::fake();

    let gemini = audio().provider(Provider::Gemini).await.unwrap_err();
    let prompt = ai::agent("")
        .provider(Provider::ElevenLabs)
        .prompt("Hi")
        .await
        .unwrap_err();

    assert!(matches!(
        ai_error(&gemini),
        ai::Error::UnsupportedTranscription(Provider::Gemini)
    ));
    assert_eq!(prompt.to_string(), "eleven doesn't answer prompts");
    http.assert_nothing_sent();
}

#[laravel::test(app = without_keys)]
async fn eleven_labs_needs_a_key() {
    let error = audio().provider(Provider::ElevenLabs).await.unwrap_err();

    assert_eq!(error.to_string(), "set ELEVENLABS_API_KEY to use the eleven provider");
}

#[laravel::test(app = configured)]
async fn the_provider_model_and_url_come_from_the_environment() {
    let http = client::fake()
        .with(
            "api.eu.residency.elevenlabs.io/v1/speech-to-text",
            json!({ "text": "Hej" }),
        )
        .with(OPENAI, json!({ "text": "Hi" }))
        .prevent_stray_requests();

    let configured = audio().await.unwrap();
    let openai = audio().provider(Provider::OpenAi).await.unwrap();

    assert_eq!(
        (configured.provider, configured.model.as_str()),
        (Provider::ElevenLabs, "scribe_v3")
    );
    // The configured model is ElevenLabs', so OpenAI keeps its own.
    assert_eq!(openai.model, "gpt-transcribe");
    http.assert_sent(|request| request.data()["model_id"] == "scribe_v3");
}

#[laravel::test(app = app)]
async fn the_fake_records_transcriptions(app: Application) {
    let ai = app.swap(Ai::fake().transcript("First call."));

    let first = Transcription::from_storage("calls/1.mp3").language("en").await.unwrap();
    let second = Transcription::from_storage("calls/2.mp3")
        .provider(Provider::ElevenLabs)
        .diarize()
        .await
        .unwrap();

    assert_eq!(first.text, "First call.");
    assert!(first.segments.is_empty());
    assert_eq!(second.text, "Fake transcription text.");
    assert_eq!(
        second.segments,
        [TranscriptionSegment {
            speaker: "Speaker 1".into(),
            text: "Fake transcription text.".into(),
            start: 0.0,
            end: 1.0
        }]
    );
    ai.assert_transcribed(|transcribed| {
        transcribed.audio.name() == Some("1.mp3")
            && transcribed.language.as_deref() == Some("en")
            && !transcribed.is_diarized()
    });
    ai.assert_transcribed(|transcribed| transcribed.is_diarized() && transcribed.provider == Provider::ElevenLabs);
    ai.assert_not_transcribed(|transcribed| transcribed.provider == Provider::Mistral);
    assert_eq!(ai.transcriptions().len(), 2);
    ai.assert_nothing_prompted();

    let ai = app.swap(Ai::fake());
    ai.assert_nothing_transcribed();
}

#[laravel::test(app = app)]
async fn the_fake_transcribes_with_a_closure_or_refuses_strays(app: Application) {
    app.swap(Ai::fake().transcribe_using(|transcribed| format!("In {}", transcribed.model)));

    let response = audio().provider(Provider::Mistral).await.unwrap();

    assert_eq!(response.text, "In voxtral-mini-transcribe-3-0");

    let ai = app.swap(Ai::fake().transcript("Only one.").prevent_stray_transcriptions());

    audio().await.unwrap();
    let error = audio().await.unwrap_err();

    assert!(matches!(ai_error(&error), ai::Error::NoFakeTranscription));
    assert_eq!(ai.transcriptions().len(), 2);
}

#[laravel::test(app = app)]
async fn transcriptions_dispatch_events(app: Application) {
    app.swap(Ai::fake().transcript("Hello."));
    let events = event::fake();

    audio().language("en").diarize().await.unwrap();

    events.assert_dispatched_where::<GeneratingTranscription>(|event| {
        event.provider == Provider::OpenAi
            && event.model == "gpt-4o-transcribe-diarize"
            && event.language.as_deref() == Some("en")
            && event.diarize
    });
    events.assert_dispatched_where::<TranscriptionGenerated>(|event| event.response.text == "Hello.");
}
