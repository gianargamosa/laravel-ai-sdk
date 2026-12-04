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
    /// ElevenLabs, which only [transcribes](crate::Transcription) audio.
    #[serde(rename = "eleven")]
    ElevenLabs,
}

impl Provider {
    /// Every provider, in the order the crate lists them.
    pub const ALL: [Self; 11] = [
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
        Self::ElevenLabs,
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
            Self::ElevenLabs => "eleven",
        }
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
        let name = match name.trim().to_ascii_lowercase() {
            // laravel/ai calls it `eleven`, but people write the company's name.
            name if name == "elevenlabs" => "eleven".to_owned(),
            name => name,
        };

        Self::ALL
            .into_iter()
            .find(|provider| provider.as_str() == name)
            .ok_or(Error::UnknownProvider(name))
    }
}
