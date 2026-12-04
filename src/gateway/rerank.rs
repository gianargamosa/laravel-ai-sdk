//! Reranking through Cohere's Rerank API, <https://docs.cohere.com/reference/rerank>, and Jina's
//! Reranker API, <https://jina.ai/reranker>. Both take the same request at `/rerank` and answer
//! with each document's `index` and `relevance_score`.

use laravel::http::client;
use serde_json::{Value, json};

use super::{error_from, tokens, unexpected};
use crate::config::{CohereConfig, JinaConfig};
use crate::reranking::RerankingRun;
use crate::{Provider, RankedDocument, RerankingResponse};

pub(crate) async fn rerank(run: &RerankingRun) -> laravel::Result<RerankingResponse> {
    let prompt = &run.prompt;
    let provider = prompt.provider;
    let config = laravel::config();
    let (key, url) = match provider {
        Provider::Jina => {
            let jina = config.section::<JinaConfig>();
            (super::key(provider, &jina.key, "JINA_API_KEY")?, jina.url.clone())
        }
        _ => {
            let cohere = config.section::<CohereConfig>();
            (super::key(provider, &cohere.key, "COHERE_API_KEY")?, cohere.url.clone())
        }
    };

    let mut body = json!({ "model": prompt.model, "query": prompt.query, "documents": prompt.documents });

    if let Some(limit) = prompt.limit {
        body["top_n"] = json!(limit);
    }

    let response = client::post(format!("{}/rerank", url.trim_end_matches('/')))
        .token(&key)
        .timeout(run.timeout)
        .json(body)
        .send()
        .await?;

    if !response.successful() {
        return Err(api_error(provider, response.status().as_u16(), &response.text()));
    }

    let data = response.json::<Value>().map_err(|error| unexpected(provider, error))?;
    let mut results = data["results"]
        .as_array()
        .ok_or_else(|| unexpected(provider, "there are no results"))?
        .iter()
        .map(|result| ranked(run, result))
        .collect::<laravel::Result<Vec<_>>>()?;

    // Both providers sort and limit already; this keeps the promise if one ever doesn't.
    results.sort_by(|a, b| b.score.total_cmp(&a.score));
    results.truncate(prompt.limit.unwrap_or(usize::MAX));

    let billed = &data["meta"]["billed_units"];

    Ok(RerankingResponse {
        results,
        tokens: match provider {
            Provider::Jina => tokens(&data["usage"]["total_tokens"]),
            _ => billed["input_tokens"].as_f64().unwrap_or_default() as u64,
        },
        search_units: billed["search_units"].as_f64(),
        provider,
        model: data["model"].as_str().unwrap_or(&prompt.model).to_owned(),
    })
}

/// A result as the document it ranks, which must be one of those sent.
fn ranked(run: &RerankingRun, result: &Value) -> laravel::Result<RankedDocument> {
    let provider = run.prompt.provider;
    let index = result["index"]
        .as_u64()
        .and_then(|index| usize::try_from(index).ok())
        .filter(|index| *index < run.prompt.documents.len())
        .ok_or_else(|| unexpected(provider, format!("a result's index isn't a document's: {result}")))?;
    let score = result["relevance_score"]
        .as_f64()
        .ok_or_else(|| unexpected(provider, format!("a result has no relevance score: {result}")))?;

    Ok(RankedDocument {
        index,
        document: run.prompt.documents[index].clone(),
        score,
    })
}

/// Cohere's errors are `{"message": ..}` and Jina's `{"detail": .., "code": ..}`, both at the top
/// level rather than under `error` as the chat providers put them.
fn api_error(provider: Provider, status: u16, body: &str) -> laravel::Error {
    let mut error: Value = serde_json::from_str(body).unwrap_or_default();

    if let Some(detail) = error.get("detail").filter(|detail| detail.is_string()).cloned() {
        error["message"] = detail;
    }

    error_from(provider, Some(status), &error, body)
}
