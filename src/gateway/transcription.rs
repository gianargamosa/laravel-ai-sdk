//! Speech to text through OpenAI's and Mistral's `/audio/transcriptions`
//! (<https://platform.openai.com/docs/api-reference/audio/createTranscription>,
//! <https://docs.mistral.ai/api/endpoint/audio/transcriptions>), and ElevenLabs'
//! `/speech-to-text` (<https://elevenlabs.io/docs/api-reference/speech-to-text/convert>). Each
//! takes the audio as a multipart upload.

use laravel::http::client::{self, Attachment, PendingRequest};
use serde_json::{Value, json};

use super::{error_from, tokens, unexpected};
use crate::config::{ElevenLabsConfig, MistralConfig, OpenAiConfig};
use crate::transcription::TranscriptionRun;
use crate::{Error, Provider, TranscriptionResponse, TranscriptionSegment, Usage};

/// Transcribe with `run`'s provider, which [`TranscriptionRun`] has checked transcribes.
pub(crate) async fn transcribe(run: &TranscriptionRun) -> laravel::Result<TranscriptionResponse> {
    let config = laravel::config();

    match run.provider {
        Provider::OpenAi => openai(run, config.section::<OpenAiConfig>()).await,
        Provider::Mistral => mistral(run, config.section::<MistralConfig>()).await,
        Provider::ElevenLabs => eleven_labs(run, config.section::<ElevenLabsConfig>()).await,
        provider => Err(Error::UnsupportedTranscription(provider).into()),
    }
}

async fn openai(run: &TranscriptionRun, config: &OpenAiConfig) -> laravel::Result<TranscriptionResponse> {
    let key = super::key(Provider::OpenAi, &config.key, "OPENAI_API_KEY")?;
    let mut fields = vec![("model", run.model.clone())];

    match run.diarize {
        // Diarizing audio over 30 seconds requires a chunking strategy.
        true => fields.extend([
            ("response_format", "diarized_json".to_owned()),
            ("chunking_strategy", "auto".to_owned()),
        ]),
        false => fields.push(("response_format", "json".to_owned())),
    }

    if let Some(language) = &run.language {
        // `gpt-transcribe` takes the languages the audio may be in, as a list.
        let name = match run.model.starts_with("gpt-transcribe") {
            true => "languages[]",
            false => "language",
        };

        fields.push((name, language.clone()));
    }

    let request = client::post(url(&config.url, "audio/transcriptions")).token(key);
    let body = send(Provider::OpenAi, request, run, fields).await?;
    let usage = &body["usage"];

    Ok(TranscriptionResponse {
        text: text(&body["text"]),
        segments: segments(run, &body, "speaker"),
        language: body["languages"][0]["code"]
            .as_str()
            .or(body["language"].as_str())
            .map(str::to_owned),
        usage: Usage {
            input_tokens: tokens(&usage["input_tokens"]),
            output_tokens: tokens(&usage["output_tokens"]),
        },
        // Duration-billed models report the seconds billed, and diarizing ones the audio's length.
        audio_seconds: usage["seconds"].as_f64().or(body["duration"].as_f64()),
        provider: Provider::OpenAi,
        model: run.model.clone(),
    })
}

async fn mistral(run: &TranscriptionRun, config: &MistralConfig) -> laravel::Result<TranscriptionResponse> {
    let key = super::key(Provider::Mistral, &config.key, "MISTRAL_API_KEY")?;
    let mut fields = vec![("model", run.model.clone())];

    // Mistral rejects a language alongside timestamps, which diarizing needs.
    match (run.diarize, &run.language) {
        (true, _) => fields.extend([
            ("diarize", "true".to_owned()),
            ("timestamp_granularities", "segment".to_owned()),
        ]),
        (false, Some(language)) => fields.push(("language", language.clone())),
        (false, None) => {}
    }

    let request = client::post(url(&config.url, "audio/transcriptions")).token(key);
    let body = send(Provider::Mistral, request, run, fields).await?;
    let usage = &body["usage"];

    Ok(TranscriptionResponse {
        text: text(&body["text"]),
        segments: segments(run, &body, "speaker_id"),
        language: body["language"].as_str().map(str::to_owned),
        usage: Usage {
            input_tokens: tokens(&usage["prompt_tokens"]),
            output_tokens: tokens(&usage["completion_tokens"]),
        },
        audio_seconds: usage["prompt_audio_seconds"].as_f64(),
        provider: Provider::Mistral,
        model: body["model"].as_str().unwrap_or(&run.model).to_owned(),
    })
}

async fn eleven_labs(run: &TranscriptionRun, config: &ElevenLabsConfig) -> laravel::Result<TranscriptionResponse> {
    let key = super::key(Provider::ElevenLabs, &config.key, "ELEVENLABS_API_KEY")?;
    let mut fields = vec![("model_id", run.model.clone()), ("diarize", run.diarize.to_string())];

    if let Some(language) = &run.language {
        fields.push(("language_code", language.clone()));
    }

    let request = client::post(url(&config.url, "speech-to-text")).header("xi-api-key", key);
    let body = send(Provider::ElevenLabs, request, run, fields).await?;

    Ok(TranscriptionResponse {
        text: text(&body["text"]),
        segments: match run.diarize {
            true => speaker_turns(&body["words"]),
            false => Vec::new(),
        },
        language: body["language_code"].as_str().map(str::to_owned),
        usage: Usage::default(),
        audio_seconds: body["audio_duration_secs"].as_f64(),
        provider: Provider::ElevenLabs,
        model: run.model.clone(),
    })
}

fn url(base: &str, path: &str) -> String {
    format!("{}/{path}", base.trim_end_matches('/'))
}

/// Upload the audio with `fields`, and return the JSON reply, or the provider's error.
async fn send(
    provider: Provider,
    request: PendingRequest,
    run: &TranscriptionRun,
    fields: Vec<(&str, String)>,
) -> laravel::Result<Value> {
    let audio = run.audio().await?;
    let mut file = Attachment::from_data(audio.bytes, audio.filename);

    if let Some(mime) = audio.mime {
        file = file.mime(mime);
    }

    let response = request
        .timeout(run.timeout)
        .attach("file", file)
        .form(fields)
        .send()
        .await?;

    if !response.successful() {
        return Err(api_error(provider, response.status().as_u16(), &response.text()));
    }

    response.json::<Value>().map_err(|error| unexpected(provider, error))
}

/// OpenAI wraps an error in `error`, ElevenLabs in `detail`, which is a list of problems when
/// the request is invalid, and Mistral sends it bare.
fn api_error(provider: Provider, status: u16, body: &str) -> laravel::Error {
    let json: Value = serde_json::from_str(body).unwrap_or_default();
    let error = match (&json["error"], &json["detail"]) {
        (error @ Value::Object(_), _) | (_, error @ Value::Object(_)) => error.clone(),
        (_, Value::String(message)) => json!({ "message": message }),
        (_, Value::Array(problems)) => json!({
            "type": "validation_error",
            "message": problems.iter().filter_map(|problem| problem["msg"].as_str()).collect::<Vec<_>>().join("; "),
        }),
        _ => json,
    };

    error_from(provider, Some(status), &error, body)
}

fn text(value: &Value) -> String {
    value.as_str().unwrap_or_default().trim().to_owned()
}

/// OpenAI's and Mistral's diarized segments, which name the speaker under `speaker`.
fn segments(run: &TranscriptionRun, body: &Value, speaker: &str) -> Vec<TranscriptionSegment> {
    if !run.diarize {
        return Vec::new();
    }

    body["segments"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|segment| TranscriptionSegment {
            speaker: segment[speaker].as_str().unwrap_or_default().to_owned(),
            text: text(&segment["text"]),
            start: segment["start"].as_f64().unwrap_or_default(),
            end: segment["end"].as_f64().unwrap_or_default(),
        })
        .collect()
}

/// ElevenLabs labels each word with its speaker, so a speaker's consecutive words become one
/// segment, as the other providers give them. Audio events, such as `(laughter)`, are left out.
fn speaker_turns(words: &Value) -> Vec<TranscriptionSegment> {
    let mut segments: Vec<TranscriptionSegment> = Vec::new();
    let mut spacing = "";

    for word in words.as_array().into_iter().flatten() {
        let text = word["text"].as_str().unwrap_or_default();

        match word["type"].as_str() {
            Some("word") => {}
            Some("spacing") => {
                spacing = text;
                continue;
            }
            _ => continue,
        }

        let speaker = word["speaker_id"].as_str().unwrap_or_default();
        let end = word["end"].as_f64().unwrap_or_default();

        match segments.last_mut() {
            Some(segment) if segment.speaker == speaker => {
                segment.text.push_str(spacing);
                segment.text.push_str(text);
                segment.end = end;
            }
            _ => segments.push(TranscriptionSegment {
                speaker: speaker.to_owned(),
                text: text.to_owned(),
                start: word["start"].as_f64().unwrap_or_default(),
                end,
            }),
        }

        spacing = "";
    }

    segments
}
