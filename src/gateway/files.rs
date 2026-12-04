//! The providers' file APIs:
//!
//! - OpenAI: <https://platform.openai.com/docs/api-reference/files>
//! - Anthropic: <https://platform.claude.com/docs/en/api/files/upload>
//! - Gemini: <https://ai.google.dev/api/files>, uploading with the resumable protocol

use laravel::http::Method;
use laravel::http::client::{self, Attachment, PendingRequest};
use serde_json::{Value, json};

use super::unexpected;
use crate::config::{AiConfig, AnthropicConfig, GeminiConfig, OpenAiConfig};
use crate::files::{StoredFile, Upload};
use crate::{Error, Provider};

/// Where a provider's file and store APIs live, and how to authenticate with them.
pub(super) struct Api {
    pub provider: Provider,
    pub url: String,
    headers: Vec<(&'static str, String)>,
}

impl Api {
    /// The API for `provider`, or `unsupported` if it has none this crate reaches.
    pub fn new(provider: Provider, unsupported: fn(Provider) -> Error) -> laravel::Result<Self> {
        let config = laravel::config();

        let (url, headers) = match provider {
            Provider::OpenAi => {
                let config = config.section::<OpenAiConfig>();
                let key = super::key(provider, &config.key, "OPENAI_API_KEY")?;
                (&config.url, vec![("authorization", format!("Bearer {key}"))])
            }
            Provider::Anthropic => {
                let config = config.section::<AnthropicConfig>();
                let key = super::key(provider, &config.key, "ANTHROPIC_API_KEY")?;
                (
                    &config.url,
                    vec![("x-api-key", key), ("anthropic-version", config.version.clone())],
                )
            }
            Provider::Gemini => {
                let config = config.section::<GeminiConfig>();
                let key = super::key(provider, &config.key, "GEMINI_API_KEY")?;
                (&config.url, vec![("x-goog-api-key", key)])
            }
            other => return Err(unsupported(other).into()),
        };

        Ok(Self {
            provider,
            url: url.trim_end_matches('/').to_owned(),
            headers,
        })
    }

    pub fn files(provider: Provider) -> laravel::Result<Self> {
        Self::new(provider, Error::UnsupportedFiles)
    }

    /// A request to `path`, under the API's URL.
    pub fn request(&self, method: Method, path: &str) -> PendingRequest {
        self.request_to(method, format!("{}/{path}", self.url))
    }

    /// An authenticated request to `url`.
    pub fn request_to(&self, method: Method, url: String) -> PendingRequest {
        let request = client::request(method, url).timeout(laravel::config().section::<AiConfig>().timeout);

        self.headers
            .iter()
            .fold(request, |request, (name, value)| request.header(name, value))
    }

    /// Send a request and return its JSON body, or the provider's error.
    pub async fn send(&self, request: PendingRequest) -> laravel::Result<Value> {
        super::send(self.provider, request).await
    }

    /// Send a request whose reply carries nothing to read, such as a delete.
    pub async fn send_ignoring_body(&self, request: PendingRequest) -> laravel::Result<()> {
        let response = request.send().await?;

        match response.successful() {
            true => Ok(()),
            false => Err(super::api_error(
                self.provider,
                Some(response.status().as_u16()),
                &response.text(),
            )),
        }
    }

    /// A string field of a reply, which the reply must have.
    pub fn text(&self, value: &Value, field: &str) -> laravel::Result<String> {
        value[field]
            .as_str()
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
            .ok_or_else(|| unexpected(self.provider, format!("the reply has no `{field}`")))
    }
}

/// `id` as one URL path segment, so an id can't reach another endpoint.
pub(super) fn segment(provider: Provider, id: &str) -> laravel::Result<String> {
    if matches!(id, "" | "." | "..") {
        return Err(unexpected(provider, format!("`{id}` isn't a valid id")));
    }

    Ok(id
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (byte as char).to_string(),
            _ => format!("%{byte:02X}"),
        })
        .collect())
}

/// Gemini names files `files/{id}`, but takes the id alone too.
pub(super) fn gemini_file(id: &str) -> laravel::Result<String> {
    let id = id.strip_prefix("files/").unwrap_or(id);

    Ok(format!("files/{}", segment(Provider::Gemini, id)?))
}

pub(crate) async fn put(provider: Provider, upload: &Upload) -> laravel::Result<StoredFile> {
    let api = Api::files(provider)?;
    let file = || Attachment::from_data(upload.contents.clone(), &upload.name).mime(&upload.mime_type);

    let (id, mime) = match provider {
        // `user_data` is OpenAI's purpose for files a model reads, in prompts or vector stores.
        Provider::OpenAi => {
            let reply = api
                .send(
                    api.request(Method::POST, "files")
                        .attach("file", file())
                        .form([("purpose", "user_data")]),
                )
                .await?;
            (api.text(&reply, "id")?, None)
        }
        Provider::Anthropic => {
            let reply = api
                .send(api.request(Method::POST, "files").attach("file", file()))
                .await?;
            (api.text(&reply, "id")?, reply["mime_type"].as_str().map(str::to_owned))
        }
        _ => {
            let reply = gemini_upload(&api, upload).await?;
            (
                api.text(&reply["file"], "name")?,
                reply["file"]["mimeType"].as_str().map(str::to_owned),
            )
        }
    };

    Ok(StoredFile {
        id,
        mime_type: mime.or_else(|| Some(upload.mime_type.clone())),
        provider,
    })
}

/// Gemini's resumable upload: one request announces the file and returns where to send it, and
/// a second sends the bytes and finishes.
async fn gemini_upload(api: &Api, upload: &Upload) -> laravel::Result<Value> {
    // `https://…/v1beta` uploads to `https://…/upload/v1beta`.
    let (root, version) = api.url.rsplit_once('/').unwrap_or((&api.url, ""));
    let start = api
        .request_to(Method::POST, format!("{root}/upload/{version}/files"))
        .header("x-goog-upload-protocol", "resumable")
        .header("x-goog-upload-command", "start")
        .header("x-goog-upload-header-content-length", upload.contents.len().to_string())
        .header("x-goog-upload-header-content-type", &upload.mime_type)
        .json(json!({ "file": { "display_name": upload.name } }))
        .send()
        .await?;

    if !start.successful() {
        return Err(super::api_error(
            api.provider,
            Some(start.status().as_u16()),
            &start.text(),
        ));
    }

    let location = start
        .header("x-goog-upload-url")
        .ok_or_else(|| unexpected(api.provider, "the upload didn't return an `x-goog-upload-url`"))?;
    let finish = client::post(location)
        .timeout(laravel::config().section::<AiConfig>().timeout)
        .header("x-goog-upload-offset", "0")
        .header("x-goog-upload-command", "upload, finalize")
        .body(upload.contents.clone(), &upload.mime_type);

    api.send(finish).await
}

pub(crate) async fn get(provider: Provider, id: &str) -> laravel::Result<StoredFile> {
    let api = Api::files(provider)?;

    let (id, mime) = match provider {
        Provider::Gemini => {
            let reply = api.send(api.request(Method::GET, &gemini_file(id)?)).await?;
            (api.text(&reply, "name")?, reply["mimeType"].as_str().map(str::to_owned))
        }
        Provider::Anthropic => {
            let path = format!("files/{}", segment(provider, id)?);
            let reply = api.send(api.request(Method::GET, &path)).await?;
            (api.text(&reply, "id")?, reply["mime_type"].as_str().map(str::to_owned))
        }
        // OpenAI keeps no type, so it's judged by the file's name.
        _ => {
            let path = format!("files/{}", segment(provider, id)?);
            let reply = api.send(api.request(Method::GET, &path)).await?;
            let mime = reply["filename"]
                .as_str()
                .and_then(|name| mime_guess::from_path(name).first_raw())
                .map(str::to_owned);
            (api.text(&reply, "id")?, mime)
        }
    };

    Ok(StoredFile {
        id,
        mime_type: mime,
        provider,
    })
}

pub(crate) async fn delete(provider: Provider, id: &str) -> laravel::Result<()> {
    let api = Api::files(provider)?;
    let path = match provider {
        Provider::Gemini => gemini_file(id)?,
        _ => format!("files/{}", segment(provider, id)?),
    };

    api.send_ignoring_body(api.request(Method::DELETE, &path)).await
}
