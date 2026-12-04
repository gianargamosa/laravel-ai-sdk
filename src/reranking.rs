use std::fmt;
use std::future::Future;
use std::time::Duration;

use laravel::time::ExactDuration;
use serde::Serialize;

use crate::agent::next_invocation;
use crate::config::{AiConfig, CohereConfig, JinaConfig, RerankingConfig};
use crate::events::{Reranked, Reranking};
use crate::{Ai, Error, Provider};

/// Order `documents` by how relevant each is to a query, most relevant first, such as to pick the
/// best of the passages a vector search found before handing them to an agent.
///
/// ```no_run
/// # async fn example() -> laravel::Result<()> {
/// let response = ai::reranking(["Refunds take 5 days.", "We ship worldwide.", "Returns are free."])
///     .limit(2)
///     .rerank("How long does a refund take?")
///     .await?;
///
/// let best = response.first().expect("a ranked document");
/// assert_eq!((best.index, best.document.as_str()), (0, "Refunds take 5 days."));
/// # Ok(()) }
/// ```
///
/// `AI_RERANKING_PROVIDER` picks the provider, Cohere unless set. Cohere and Jina rerank.
pub fn reranking<I>(documents: I) -> PendingReranking
where
    I: IntoIterator,
    I::Item: Into<String>,
{
    PendingReranking {
        documents: documents.into_iter().map(Into::into).collect(),
        limit: None,
        provider: None,
        model: None,
        timeout: None,
    }
}

/// Documents to rerank. Call [`rerank`](PendingReranking::rerank) with the query, and await it.
#[derive(Debug, Clone)]
#[must_use = "documents are reranked only when `rerank` is awaited"]
pub struct PendingReranking {
    documents: Vec<String>,
    limit: Option<usize>,
    provider: Option<Provider>,
    model: Option<String>,
    timeout: Option<Duration>,
}

impl PendingReranking {
    /// Return only the `limit` most relevant documents. Unset, every document comes back.
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Use another provider than `AI_RERANKING_PROVIDER`'s.
    pub fn provider(mut self, provider: Provider) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Use another model than the provider's, which `COHERE_MODEL` or `JINA_MODEL` sets.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Rank the documents by their relevance to `query`.
    pub fn rerank(self, query: impl Into<String>) -> impl Future<Output = laravel::Result<RerankingResponse>> + Send {
        let query = query.into();

        async move {
            let run = self.into_run(query)?;
            let ai = laravel::resolve::<Ai>().await?;
            let invocation = next_invocation();

            Reranking {
                invocation,
                prompt: run.prompt.clone(),
            }
            .dispatch()
            .await?;

            let response = match ai.is_fake() {
                true => ai.rerank(&run.prompt),
                false => crate::gateway::rerank(&run).await?,
            };

            Reranked {
                invocation,
                prompt: run.prompt,
                response: response.clone(),
            }
            .dispatch()
            .await?;

            Ok(response)
        }
    }

    fn into_run(self, query: String) -> laravel::Result<RerankingRun> {
        if self.documents.is_empty() {
            return Err(Error::InvalidRerankingInput("there's nothing to rerank".into()).into());
        }

        if let Some(index) = self.documents.iter().position(|document| document.trim().is_empty()) {
            return Err(Error::InvalidRerankingInput(format!("document {index} is blank")).into());
        }

        if query.trim().is_empty() {
            return Err(Error::InvalidRerankingInput("the query is blank".into()).into());
        }

        if self.limit == Some(0) {
            return Err(Error::InvalidRerankingInput("the limit must be at least 1".into()).into());
        }

        let config = laravel::config();
        let provider = match self.provider {
            Some(provider) => provider,
            None => config.section::<RerankingConfig>().provider.parse()?,
        };

        if !reranks(provider) {
            return Err(Error::UnsupportedReranking(provider).into());
        }

        Ok(RerankingRun {
            prompt: RerankingPrompt {
                model: self.model.unwrap_or_else(|| default_model(provider)),
                provider,
                documents: self.documents,
                query,
                limit: self.limit,
            },
            timeout: self
                .timeout
                .map(ExactDuration::from)
                .unwrap_or(config.section::<AiConfig>().timeout),
        })
    }
}

/// A reranking as it's sent: what [`Ai::reranked`] records and the [events](crate::events)
/// carry.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RerankingPrompt {
    pub documents: Vec<String>,
    pub query: String,
    pub limit: Option<usize>,
    pub provider: Provider,
    pub model: String,
}

impl RerankingPrompt {
    /// Whether the query contains `text`.
    pub fn contains(&self, text: &str) -> bool {
        self.query.contains(text)
    }

    /// Whether any document contains `text`.
    pub fn documents_contain(&self, text: &str) -> bool {
        self.documents.iter().any(|document| document.contains(text))
    }
}

/// The documents, most relevant first, and only as many as the limit allows.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RerankingResponse {
    pub results: Vec<RankedDocument>,
    /// The tokens the query and documents took. Cohere reports the tokens it bills.
    pub tokens: u64,
    /// The search units Cohere bills, when it reports them.
    pub search_units: Option<f64>,
    pub provider: Provider,
    pub model: String,
}

/// A document and how relevant it is to the query.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RankedDocument {
    /// Where the document was among those given.
    pub index: usize,
    pub document: String,
    /// The relevance, higher meaning more relevant. Cohere's and Jina's run from 0 to 1.
    pub score: f64,
}

impl fmt::Display for RankedDocument {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.document)
    }
}

impl RerankingResponse {
    /// The most relevant document.
    pub fn first(&self) -> Option<&RankedDocument> {
        self.results.first()
    }

    /// The documents' text, most relevant first.
    pub fn documents(&self) -> Vec<&str> {
        self.results.iter().map(|result| result.document.as_str()).collect()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, RankedDocument> {
        self.results.iter()
    }

    pub fn len(&self) -> usize {
        self.results.len()
    }

    pub fn is_empty(&self) -> bool {
        self.results.is_empty()
    }
}

impl IntoIterator for RerankingResponse {
    type Item = RankedDocument;
    type IntoIter = std::vec::IntoIter<RankedDocument>;

    fn into_iter(self) -> Self::IntoIter {
        self.results.into_iter()
    }
}

impl<'a> IntoIterator for &'a RerankingResponse {
    type Item = &'a RankedDocument;
    type IntoIter = std::slice::Iter<'a, RankedDocument>;

    fn into_iter(self) -> Self::IntoIter {
        self.results.iter()
    }
}

/// Everything a gateway needs to rerank.
#[derive(Debug, Clone)]
pub(crate) struct RerankingRun {
    pub prompt: RerankingPrompt,
    pub timeout: ExactDuration,
}

fn reranks(provider: Provider) -> bool {
    matches!(provider, Provider::Cohere | Provider::Jina)
}

/// The model `COHERE_MODEL` or `JINA_MODEL` sets, or laravel/ai's default.
pub(crate) fn default_model(provider: Provider) -> String {
    let config = laravel::config();

    match provider {
        Provider::Jina => config.section::<JinaConfig>().model.clone(),
        _ => config.section::<CohereConfig>().model.clone(),
    }
}
