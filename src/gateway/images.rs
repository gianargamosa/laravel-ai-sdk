//! Image generation: OpenAI's and xAI's Images APIs
//! (<https://developers.openai.com/api/reference/resources/images>,
//! <https://docs.x.ai/docs/guides/image-generations>), and Gemini's Interactions API with an
//! image `response_format` (<https://ai.google.dev/gemini-api/docs/image-generation>).
//!
//! Every provider is asked for base64 data rather than a URL, so the image needn't be fetched
//! again before it expires.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client::{self, PendingRequest};
use serde_json::{Value, json};

use super::{tokens, unexpected};
use crate::config::{GeminiConfig, OpenAiConfig, XaiConfig};
use crate::files::{Data, File};
use crate::images::ImageRun;
use crate::{Error, ImageQuality, ImageResponse, Provider, Usage};

pub(crate) async fn generate(run: &ImageRun) -> laravel::Result<ImageResponse> {
    let config = laravel::config();
    let files = load(run).await?;

    match run.provider {
        Provider::OpenAi => {
            let config = config.section::<OpenAiConfig>();
            let key = super::key(Provider::OpenAi, &config.key, "OPENAI_API_KEY")?;

            openai(run, &files, &config.url, &key).await
        }
        Provider::Xai => {
            let config = config.section::<XaiConfig>();
            let key = super::key(Provider::Xai, &config.key, "XAI_API_KEY")?;

            xai(run, &files, &config.url, &key).await
        }
        Provider::Gemini => {
            let config = config.section::<GeminiConfig>();
            let key = super::key(Provider::Gemini, &config.key, "GEMINI_API_KEY")?;

            gemini(run, &files, &config.url, &key).await
        }
        provider => Err(Error::UnsupportedImages(provider).into()),
    }
}

/// Read the reference images. Image models take no documents.
async fn load(run: &ImageRun) -> laravel::Result<Vec<File>> {
    let mut files = Vec::with_capacity(run.attachments.len());

    for attachment in &run.attachments {
        if attachment.is_document() {
            return Err(Error::UnsupportedAttachment {
                provider: run.provider,
                attachment: "documents",
            }
            .into());
        }

        files.push(attachment.load().await?);
    }

    Ok(files)
}

fn post(base: &str, path: &str, key: &str, run: &ImageRun) -> PendingRequest {
    client::post(format!("{}/{path}", base.trim_end_matches('/')))
        .token(key)
        .timeout(run.timeout)
}

/// `images/generations`, or `images/edits` with the reference images. GPT Image models always
/// answer in base64 and reject `response_format`; older models default to a URL.
async fn openai(run: &ImageRun, files: &[File], url: &str, key: &str) -> laravel::Result<ImageResponse> {
    let mut body = json!({ "model": run.model, "prompt": run.prompt });

    if let Some(size) = &run.size {
        body["size"] = json!(match size.as_str() {
            "1:1" => "1024x1024",
            "2:3" => "1024x1536",
            "3:2" => "1536x1024",
            size => size,
        });
    }
    if let Some(quality) = run.quality {
        body["quality"] = json!(quality.as_str());
    }
    match ["gpt-image", "chatgpt-image"]
        .iter()
        .any(|prefix| run.model.starts_with(prefix))
    {
        true => body["moderation"] = json!("low"),
        false => body["response_format"] = json!("b64_json"),
    }

    let path = match files.is_empty() {
        true => "images/generations",
        false => {
            body["images"] = files
                .iter()
                .map(|file| match &file.data {
                    Data::Id(id) => json!({ "file_id": id }),
                    Data::Url(url) => json!({ "image_url": url }),
                    Data::Inline(bytes) => json!({ "image_url": file.data_url(bytes) }),
                })
                .collect();
            "images/edits"
        }
    };

    let response = super::send(Provider::OpenAi, post(url, path, key, run).json(body)).await?;
    let mime_type = match response["output_format"].as_str() {
        Some("jpeg" | "jpg") => "image/jpeg".to_owned(),
        Some("svg") => "image/svg+xml".to_owned(),
        Some(format) => format!("image/{format}"),
        None => "image/png".to_owned(),
    };

    image(
        run,
        &response["data"][0]["b64_json"],
        mime_type,
        Usage {
            input_tokens: tokens(&response["usage"]["input_tokens"]),
            output_tokens: tokens(&response["usage"]["output_tokens"]),
        },
    )
}

/// xAI's Images API looks like OpenAI's, but takes an aspect ratio and a resolution instead of a
/// size and quality, and edits from images given by URL, in JSON. Its images are JPEGs.
async fn xai(run: &ImageRun, files: &[File], url: &str, key: &str) -> laravel::Result<ImageResponse> {
    let mut body = json!({ "model": run.model, "prompt": run.prompt, "response_format": "b64_json" });

    if let Some(size) = &run.size {
        body["aspect_ratio"] = json!(size);
    }
    if let Some(quality) = run.quality {
        // xAI's largest resolution is 2k.
        body["resolution"] = json!(match quality {
            ImageQuality::Low => "1k",
            ImageQuality::Medium | ImageQuality::High => "2k",
        });
    }

    let path = match files {
        [] => "images/generations",
        files => {
            let images = files
                .iter()
                .map(|file| match &file.data {
                    Data::Url(url) => Ok(json!({ "type": "image_url", "url": url })),
                    Data::Inline(bytes) => Ok(json!({ "type": "image_url", "url": file.data_url(bytes) })),
                    Data::Id(_) => Err(Error::UnsupportedAttachment {
                        provider: Provider::Xai,
                        attachment: "file ids",
                    }),
                })
                .collect::<Result<Vec<_>, _>>()?;

            match <[Value; 1]>::try_from(images) {
                Ok([image]) => body["image"] = image,
                Err(images) => body["images"] = json!(images),
            }
            "images/edits"
        }
    };

    let response = super::send(Provider::Xai, post(url, path, key, run).json(body)).await?;

    image(
        run,
        &response["data"][0]["b64_json"],
        "image/jpeg".to_owned(),
        Usage::default(),
    )
}

/// An interaction whose `response_format` asks for an image. Gemini sizes images by `image_size`
/// (1K, 2K, or 4K), so the quality picks it, and takes the aspect ratio as given.
async fn gemini(run: &ImageRun, files: &[File], url: &str, key: &str) -> laravel::Result<ImageResponse> {
    let input: Vec<Value> = [json!({ "type": "text", "text": run.prompt })]
        .into_iter()
        .chain(files.iter().map(super::gemini::attachment))
        .collect();
    let mut format = json!({
        "type": "image",
        "image_size": match run.quality {
            Some(ImageQuality::Medium) => "2K",
            Some(ImageQuality::High) => "4K",
            Some(ImageQuality::Low) | None => "1K",
        },
    });

    if let Some(size) = &run.size {
        format["aspect_ratio"] = json!(size);
    }

    let request = client::post(format!("{}/interactions", url.trim_end_matches('/')))
        .header("x-goog-api-key", key)
        .timeout(run.timeout)
        .json(json!({ "model": run.model, "input": input, "response_format": format, "store": false }));
    let response = super::send(Provider::Gemini, request).await?;
    let block = response["steps"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|step| step["content"].as_array().into_iter().flatten())
        .find(|block| block["type"] == "image" && block["data"].is_string())
        .unwrap_or(&Value::Null);

    image(
        run,
        &block["data"],
        block["mime_type"].as_str().unwrap_or("image/png").to_owned(),
        Usage {
            input_tokens: tokens(&response["usage"]["total_input_tokens"]),
            output_tokens: tokens(&response["usage"]["total_output_tokens"]),
        },
    )
}

/// The response for a base64 image, or an error if the provider sent none.
fn image(run: &ImageRun, base64: &Value, mime_type: String, usage: Usage) -> laravel::Result<ImageResponse> {
    let base64 = base64
        .as_str()
        .filter(|base64| !base64.is_empty())
        .ok_or_else(|| unexpected(run.provider, "no image came back"))?;

    Ok(ImageResponse {
        bytes: STANDARD
            .decode(base64)
            .map_err(|error| unexpected(run.provider, format!("the image isn't valid base64: {error}")))?,
        mime_type,
        usage,
        provider: run.provider,
        model: run.model.clone(),
    })
}
