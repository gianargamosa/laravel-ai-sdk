//! The providers' vector stores, which [`FileSearch`](crate::FileSearch) searches:
//!
//! - OpenAI: <https://platform.openai.com/docs/api-reference/vector-stores>
//! - Gemini's file search stores: <https://ai.google.dev/api/file-search/file-search-stores>

use std::time::Duration;

use laravel::http::Method;
use laravel::time::ToSpan;
use serde_json::{Map, Value, json};

use super::files::{Api, gemini_file, segment};
use super::unexpected;
use crate::stores::{FileCounts, Store};
use crate::{Error, Provider};

/// How often, and how many times, to check whether Gemini has finished importing a file: five
/// minutes in all.
const IMPORT_POLLS: u32 = 60;
const IMPORT_POLL_SECONDS: i64 = 5;

fn api(provider: Provider) -> laravel::Result<Api> {
    match provider {
        Provider::OpenAi | Provider::Gemini => Api::new(provider, Error::UnsupportedStores),
        other => Err(Error::UnsupportedStores(other).into()),
    }
}

/// Gemini names stores `fileSearchStores/{id}`, but takes the id alone too.
fn gemini_store(id: &str) -> laravel::Result<String> {
    let id = id.strip_prefix("fileSearchStores/").unwrap_or(id);

    Ok(format!("fileSearchStores/{}", segment(Provider::Gemini, id)?))
}

pub(crate) async fn create(
    provider: Provider,
    name: &str,
    description: Option<&str>,
    expires_when_idle_for: Option<Duration>,
    file_ids: &[String],
) -> laravel::Result<Store> {
    let api = api(provider)?;

    if provider == Provider::Gemini {
        // Gemini's stores have no description or expiry, and are filled by importing files.
        let reply = api
            .send(
                api.request(Method::POST, "fileSearchStores")
                    .json(json!({ "displayName": name })),
            )
            .await?;
        let store = gemini(&api, &reply)?;

        for file_id in file_ids {
            add(provider, &store.id, file_id, &Map::new()).await?;
        }

        return match file_ids.is_empty() {
            true => Ok(store),
            false => get(provider, &store.id).await,
        };
    }

    let mut body = json!({ "name": name });
    if let Some(description) = description {
        body["description"] = json!(description);
    }
    if let Some(idle) = expires_when_idle_for {
        body["expires_after"] = json!({ "anchor": "last_active_at", "days": idle.as_secs().div_ceil(86_400).max(1) });
    }
    if !file_ids.is_empty() {
        body["file_ids"] = json!(file_ids);
    }

    let reply = api.send(api.request(Method::POST, "vector_stores").json(body)).await?;

    openai(&api, &reply)
}

pub(crate) async fn get(provider: Provider, id: &str) -> laravel::Result<Store> {
    let api = api(provider)?;

    match provider {
        Provider::Gemini => {
            let reply = api.send(api.request(Method::GET, &gemini_store(id)?)).await?;
            gemini(&api, &reply)
        }
        _ => {
            let path = format!("vector_stores/{}", segment(provider, id)?);
            let reply = api.send(api.request(Method::GET, &path)).await?;
            openai(&api, &reply)
        }
    }
}

pub(crate) async fn delete(provider: Provider, id: &str) -> laravel::Result<()> {
    let api = api(provider)?;
    let request = match provider {
        // `force` deletes the store's documents with it, which Gemini otherwise refuses.
        Provider::Gemini => api
            .request(Method::DELETE, &gemini_store(id)?)
            .query([("force", "true")]),
        _ => api.request(Method::DELETE, &format!("vector_stores/{}", segment(provider, id)?)),
    };

    api.send_ignoring_body(request).await
}

/// Add a stored file to a store, returning the document's id.
pub(crate) async fn add(
    provider: Provider,
    store: &str,
    file_id: &str,
    metadata: &Map<String, Value>,
) -> laravel::Result<String> {
    let api = api(provider)?;

    if provider == Provider::Gemini {
        return gemini_import(&api, store, file_id, metadata).await;
    }

    let mut body = json!({ "file_id": file_id });
    if !metadata.is_empty() {
        body["attributes"] = json!(metadata);
    }

    let path = format!("vector_stores/{}/files", segment(provider, store)?);
    let reply = api.send(api.request(Method::POST, &path).json(body)).await?;

    api.text(&reply, "id")
}

/// Import a file into a Gemini store, waiting for the import to finish so the document's id is
/// known.
async fn gemini_import(
    api: &Api,
    store: &str,
    file_id: &str,
    metadata: &Map<String, Value>,
) -> laravel::Result<String> {
    let mut body = json!({ "fileName": gemini_file(file_id)? });
    if !metadata.is_empty() {
        body["customMetadata"] = metadata
            .iter()
            .map(|(key, value)| match value {
                Value::Number(number) => json!({ "key": key, "numericValue": number }),
                Value::Array(values) => json!({ "key": key, "stringListValue": { "values": values } }),
                Value::String(text) => json!({ "key": key, "stringValue": text }),
                other => json!({ "key": key, "stringValue": other.to_string() }),
            })
            .collect();
    }

    let path = format!("{}:importFile", gemini_store(store)?);
    let mut operation = api.send(api.request(Method::POST, &path).json(body)).await?;

    for _ in 0..IMPORT_POLLS {
        if operation["done"].as_bool() == Some(true) {
            break;
        }

        laravel::task::sleep(IMPORT_POLL_SECONDS.seconds()).await;
        let name = api.text(&operation, "name")?;
        operation = api.send(api.request(Method::GET, &name)).await?;
    }

    if operation["done"].as_bool() != Some(true) {
        return Err(unexpected(
            api.provider,
            "the file's import didn't finish within five minutes",
        ));
    }

    if operation["error"].is_object() {
        return Err(super::error_from(
            api.provider,
            None,
            &operation["error"],
            "the file's import failed",
        ));
    }

    let document = api.text(&operation["response"], "documentName")?;

    Ok(document.rsplit('/').next().unwrap_or(&document).to_owned())
}

pub(crate) async fn remove(provider: Provider, store: &str, document: &str) -> laravel::Result<()> {
    let api = api(provider)?;
    let request = match provider {
        // `force` removes the document's chunks too, which Gemini otherwise refuses.
        Provider::Gemini => {
            let document = document.rsplit('/').next().unwrap_or(document);
            let path = format!("{}/documents/{}", gemini_store(store)?, segment(provider, document)?);
            api.request(Method::DELETE, &path).query([("force", "true")])
        }
        _ => {
            let path = format!(
                "vector_stores/{}/files/{}",
                segment(provider, store)?,
                segment(provider, document)?
            );
            api.request(Method::DELETE, &path)
        }
    };

    api.send_ignoring_body(request).await
}

/// An OpenAI vector store, which is ready once it has processed its files.
fn openai(api: &Api, store: &Value) -> laravel::Result<Store> {
    let counts = &store["file_counts"];

    Ok(Store {
        id: api.text(store, "id")?,
        name: store["name"].as_str().map(str::to_owned),
        file_counts: FileCounts {
            completed: count(&counts["completed"]),
            pending: count(&counts["in_progress"]),
            failed: count(&counts["failed"]),
        },
        ready: store["status"] == "completed",
        provider: api.provider,
    })
}

/// A Gemini file search store, whose full name is the id [`FileSearch`](crate::FileSearch)
/// takes. Gemini has no store-wide status, so a store is always ready.
fn gemini(api: &Api, store: &Value) -> laravel::Result<Store> {
    Ok(Store {
        id: api.text(store, "name")?,
        name: store["displayName"].as_str().map(str::to_owned),
        file_counts: FileCounts {
            completed: count(&store["activeDocumentsCount"]),
            pending: count(&store["pendingDocumentsCount"]),
            failed: count(&store["failedDocumentsCount"]),
        },
        ready: true,
        provider: api.provider,
    })
}

/// A count, which Gemini sends as a string because it's 64 bits.
fn count(value: &Value) -> u64 {
    match value {
        Value::String(text) => text.parse().unwrap_or_default(),
        other => other.as_u64().unwrap_or_default(),
    }
}
