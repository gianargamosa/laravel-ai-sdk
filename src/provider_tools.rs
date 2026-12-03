//! Tools the provider runs itself, such as web search, added to an agent's [`Tools`](crate::Tools):
//!
//! ```
//! use ai::{Tools, WebFetch, WebSearch};
//!
//! let tools = Tools::new()
//!     .provider_tool(WebSearch::new().max(5).allow(["laravel.com", "docs.rs"]))
//!     .provider_tool(WebFetch::new());
//! ```
//!
//! | Tool | Anthropic | OpenAI | Gemini | DeepSeek |
//! | --- | --- | --- | --- | --- |
//! | [`WebSearch`] | ✓ | ✓ | ✓ | |
//! | [`WebFetch`] | ✓ | | ✓ | |
//! | [`FileSearch`] | | ✓ | ✓ | |
//!
//! A provider without the tool fails the prompt with [`Error::UnsupportedTool`](crate::Error).

use serde::Serialize;
use serde_json::{Value, json};

/// A tool the provider runs, built with [`WebSearch`], [`WebFetch`], or [`FileSearch`].
#[derive(Debug, Clone, PartialEq)]
pub enum ProviderTool {
    WebSearch(WebSearch),
    WebFetch(WebFetch),
    FileSearch(FileSearch),
}

impl ProviderTool {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::WebSearch(_) => "web search",
            Self::WebFetch(_) => "web fetch",
            Self::FileSearch(_) => "file search",
        }
    }
}

/// Lets the model search the web. Its sources come back in
/// [`AgentResponse::citations`](crate::AgentResponse).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WebSearch {
    pub(crate) max: Option<u32>,
    pub(crate) domains: Vec<String>,
    pub(crate) location: Option<Location>,
}

/// Lets the model read the pages at URLs in the conversation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WebFetch {
    pub(crate) max: Option<u32>,
    pub(crate) domains: Vec<String>,
}

/// Lets the model search vector stores you created with the provider, by their ids: OpenAI's
/// vector stores, or Gemini's file search stores.
#[derive(Debug, Clone, PartialEq)]
pub struct FileSearch {
    pub(crate) stores: Vec<String>,
    pub(crate) filters: Vec<(String, Value)>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub(crate) struct Location {
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    city: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    region: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    country: Option<String>,
}

impl WebSearch {
    pub fn new() -> Self {
        Self::default()
    }

    /// The most searches one request may make. Anthropic only.
    pub fn max(mut self, searches: u32) -> Self {
        self.max = Some(searches);
        self
    }

    /// Search only these domains. Anthropic and OpenAI.
    pub fn allow<S: Into<String>>(mut self, domains: impl IntoIterator<Item = S>) -> Self {
        self.domains = domains.into_iter().map(Into::into).collect();
        self
    }

    /// Prefer results near the user. `country` is a two-letter code, such as `"PH"`. Anthropic
    /// and OpenAI.
    pub fn location(mut self, city: Option<&str>, region: Option<&str>, country: Option<&str>) -> Self {
        self.location = Some(Location {
            kind: "approximate",
            city: city.map(str::to_owned),
            region: region.map(str::to_owned),
            country: country.map(str::to_owned),
        });
        self
    }
}

impl WebFetch {
    pub fn new() -> Self {
        Self::default()
    }

    /// The most pages one request may fetch. Anthropic only.
    pub fn max(mut self, fetches: u32) -> Self {
        self.max = Some(fetches);
        self
    }

    /// Fetch only from these domains. Anthropic only.
    pub fn allow<S: Into<String>>(mut self, domains: impl IntoIterator<Item = S>) -> Self {
        self.domains = domains.into_iter().map(Into::into).collect();
        self
    }
}

impl FileSearch {
    pub fn new<S: Into<String>>(stores: impl IntoIterator<Item = S>) -> Self {
        Self {
            stores: stores.into_iter().map(Into::into).collect(),
            filters: Vec::new(),
        }
    }

    /// Search only files whose metadata `key` equals `value`.
    pub fn filter(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.filters.push((key.into(), value.into()));
        self
    }

    /// OpenAI's filter: every condition must hold.
    pub(crate) fn openai_filters(&self) -> Option<Value> {
        let filters: Vec<Value> = self
            .filters
            .iter()
            .map(|(key, value)| json!({ "type": "eq", "key": key, "value": value }))
            .collect();

        match filters.len() {
            0 => None,
            1 => filters.into_iter().next(),
            _ => Some(json!({ "type": "and", "filters": filters })),
        }
    }

    /// Gemini's filter, in its AIP-160 syntax: `author = "Taylor" AND year = 2026`.
    pub(crate) fn gemini_filter(&self) -> Option<String> {
        let conditions: Vec<String> = self
            .filters
            .iter()
            .map(|(key, value)| match value {
                Value::String(text) => format!("{key} = {}", json!(text)),
                other => format!("{key} = {other}"),
            })
            .collect();

        (!conditions.is_empty()).then(|| conditions.join(" AND "))
    }
}

impl From<WebSearch> for ProviderTool {
    fn from(tool: WebSearch) -> Self {
        Self::WebSearch(tool)
    }
}

impl From<WebFetch> for ProviderTool {
    fn from(tool: WebFetch) -> Self {
        Self::WebFetch(tool)
    }
}

impl From<FileSearch> for ProviderTool {
    fn from(tool: FileSearch) -> Self {
        Self::FileSearch(tool)
    }
}

/// A source the reply drew on, such as a page a web search found.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct Citation {
    pub url: String,
    pub title: Option<String>,
}

impl Citation {
    /// A citation from a provider's JSON with `url` and `title` fields, if it has a URL.
    pub(crate) fn from_json(value: &Value) -> Option<Self> {
        let url = value["url"].as_str().filter(|url| !url.is_empty())?;

        Some(Self {
            url: url.to_owned(),
            title: value["title"].as_str().map(str::to_owned),
        })
    }
}
