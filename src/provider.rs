use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::Error;

/// The AI provider an agent talks to.
///
/// `AI_PROVIDER` picks the default, by the name [`as_str`](Provider::as_str) gives, such as
/// `anthropic` or `groq`. An agent may choose its own by overriding
/// [`Agent::provider`](crate::Agent::provider), and a single prompt with
/// [`Prompt::provider`](crate::Prompt::provider).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Provider {
    /// Claude, through the Anthropic Messages API.
    Anthropic,
    /// OpenAI, through the Responses API.
    #[serde(rename = "openai")]
    OpenAi,
    /// Google Gemini, through the Interactions API.
    Gemini,
    /// DeepSeek, through its Chat Completions API.
    #[serde(rename = "deepseek")]
    DeepSeek,
    /// OpenAI models deployed on Azure, through the Responses API.
    #[serde(rename = "azure")]
    AzureOpenAi,
    /// Groq, through its Chat Completions API.
    Groq,
    /// Mistral, through its Chat Completions API.
    Mistral,
    /// Models running on Ollama, through its OpenAI-compatible Chat Completions API.
    Ollama,
    /// OpenRouter, which routes to many providers' models, through its Chat Completions API.
    #[serde(rename = "openrouter")]
    OpenRouter,
    /// xAI's Grok, through the Responses API.
    Xai,
    /// Cohere, for [reranking](crate::reranking) only.
    Cohere,
    /// Jina AI, for [reranking](crate::reranking) only.
    Jina,
}

impl Provider {
    /// Every provider, in the order the crate lists them.
    pub const ALL: [Self; 12] = [
        Self::Anthropic,
        Self::OpenAi,
        Self::Gemini,
        Self::DeepSeek,
        Self::AzureOpenAi,
        Self::Groq,
        Self::Mistral,
        Self::Ollama,
        Self::OpenRouter,
        Self::Xai,
        Self::Cohere,
        Self::Jina,
    ];

    /// The name `AI_PROVIDER` uses for this provider.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
            Self::Gemini => "gemini",
            Self::DeepSeek => "deepseek",
            Self::AzureOpenAi => "azure",
            Self::Groq => "groq",
            Self::Mistral => "mistral",
            Self::Ollama => "ollama",
            Self::OpenRouter => "openrouter",
            Self::Xai => "xai",
            Self::Cohere => "cohere",
            Self::Jina => "jina",
        }
    }

    /// Whether agents can be prompted through the provider. Cohere and Jina only
    /// [rerank](crate::reranking).
    pub fn generates_text(self) -> bool {
        !matches!(self, Self::Cohere | Self::Jina)
    }

    /// Whether the provider reads [documents](crate::Document), such as PDFs, and not only images.
    pub fn reads_documents(self) -> bool {
        matches!(
            self,
            Self::Anthropic | Self::OpenAi | Self::Gemini | Self::AzureOpenAi | Self::OpenRouter
        )
    }
}

impl fmt::Display for Provider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for Provider {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        let name = name.trim().to_ascii_lowercase();

        Self::ALL
            .into_iter()
            .find(|provider| provider.as_str() == name)
            .ok_or(Error::UnknownProvider(name))
    }
}
