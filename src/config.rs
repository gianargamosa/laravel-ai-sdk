use laravel::config::Section;
use laravel::time::ExactDuration;

/// Settings shared by every provider.
#[derive(Debug, Clone, Section)]
pub struct AiConfig {
    /// The provider agents use unless they choose one, such as `anthropic`, `openai`, or `groq`.
    #[env("AI_PROVIDER", default = "anthropic")]
    pub provider: String,

    /// How long to wait for the provider. While streaming, this applies to each chunk.
    #[env("AI_TIMEOUT", seconds, default = 300)]
    pub timeout: ExactDuration,
}

/// Settings for Anthropic's Messages API.
#[derive(Debug, Clone, Section)]
pub struct AnthropicConfig {
    #[env("ANTHROPIC_API_KEY")]
    pub key: Option<String>,

    #[env("ANTHROPIC_URL", default = "https://api.anthropic.com/v1")]
    pub url: String,

    /// The model agents use unless they choose one.
    #[env("ANTHROPIC_MODEL", default = "claude-opus-5-5")]
    pub model: String,

    /// The `anthropic-version` header.
    #[env("ANTHROPIC_VERSION", default = "2026-10-21")]
    pub version: String,

    /// The most tokens a reply may use, which Anthropic requires on every request.
    #[env("ANTHROPIC_MAX_TOKENS", default = 16000)]
    pub max_tokens: u32,
}

/// Settings for OpenAI's Responses API.
#[derive(Debug, Clone, Section)]
pub struct OpenAiConfig {
    #[env("OPENAI_API_KEY")]
    pub key: Option<String>,

    #[env("OPENAI_URL", default = "https://api.openai.com/v1")]
    pub url: String,

    /// The model agents use unless they choose one.
    #[env("OPENAI_MODEL", default = "gpt-6.2-sol")]
    pub model: String,

    /// The most tokens a reply may use. Unset leaves it to OpenAI.
    #[env("OPENAI_MAX_TOKENS")]
    pub max_tokens: Option<u32>,
}

/// Settings for Google's Gemini Interactions API.
#[derive(Debug, Clone, Section)]
pub struct GeminiConfig {
    #[env("GEMINI_API_KEY")]
    pub key: Option<String>,

    #[env("GEMINI_URL", default = "https://generativelanguage.googleapis.com/v1beta")]
    pub url: String,

    /// The model agents use unless they choose one.
    #[env("GEMINI_MODEL", default = "gemini-4-hydrogen")]
    pub model: String,

    /// The most tokens a reply may use. Unset leaves it to Gemini.
    #[env("GEMINI_MAX_TOKENS")]
    pub max_tokens: Option<u32>,
}

/// Settings for DeepSeek's Chat Completions API.
#[derive(Debug, Clone, Section)]
pub struct DeepSeekConfig {
    #[env("DEEPSEEK_API_KEY")]
    pub key: Option<String>,

    #[env("DEEPSEEK_URL", default = "https://api.deepseek.com/v1")]
    pub url: String,

    /// The model agents use unless they choose one.
    #[env("DEEPSEEK_MODEL", default = "deepseek-flash")]
    pub model: String,

    /// The most tokens a reply may use. Unset leaves it to DeepSeek.
    #[env("DEEPSEEK_MAX_TOKENS")]
    pub max_tokens: Option<u32>,
}

/// Settings for OpenAI models on Azure, through the Responses API.
#[derive(Debug, Clone, Section)]
pub struct AzureOpenAiConfig {
    #[env("AZURE_OPENAI_API_KEY")]
    pub key: Option<String>,

    /// The resource's endpoint, such as `https://my-resource.openai.azure.com`.
    #[env("AZURE_OPENAI_URL")]
    pub url: Option<String>,

    /// The deployment agents use unless they choose one.
    #[env("AZURE_OPENAI_DEPLOYMENT", default = "gpt-4o")]
    pub model: String,

    /// The most tokens a reply may use. Unset leaves it to Azure.
    #[env("AZURE_OPENAI_MAX_TOKENS")]
    pub max_tokens: Option<u32>,
}

/// Settings for Groq's Chat Completions API.
#[derive(Debug, Clone, Section)]
pub struct GroqConfig {
    #[env("GROQ_API_KEY")]
    pub key: Option<String>,

    #[env("GROQ_URL", default = "https://api.groq.com/openai/v1")]
    pub url: String,

    /// The model agents use unless they choose one.
    #[env("GROQ_MODEL", default = "openai/gpt-oss-120b")]
    pub model: String,

    /// The most tokens a reply may use. Unset leaves it to Groq.
    #[env("GROQ_MAX_TOKENS")]
    pub max_tokens: Option<u32>,
}

/// Settings for Mistral's Chat Completions API.
#[derive(Debug, Clone, Section)]
pub struct MistralConfig {
    #[env("MISTRAL_API_KEY")]
    pub key: Option<String>,

    #[env("MISTRAL_URL", default = "https://api.mistral.ai/v1")]
    pub url: String,

    /// The model agents use unless they choose one.
    #[env("MISTRAL_MODEL", default = "mistral-medium-latest")]
    pub model: String,

    /// The most tokens a reply may use. Unset leaves it to Mistral.
    #[env("MISTRAL_MAX_TOKENS")]
    pub max_tokens: Option<u32>,
}

/// Settings for Ollama's OpenAI-compatible API.
#[derive(Debug, Clone, Section)]
pub struct OllamaConfig {
    /// Only needed when Ollama sits behind something that checks keys, such as Ollama's cloud.
    #[env("OLLAMA_API_KEY")]
    pub key: Option<String>,

    #[env("OLLAMA_URL", default = "http://localhost:11434/v1")]
    pub url: String,

    /// The model agents use unless they choose one. Pull it with `ollama pull` first.
    #[env("OLLAMA_MODEL", default = "llama3.1:8b")]
    pub model: String,

    /// The most tokens a reply may use. Unset leaves it to Ollama.
    #[env("OLLAMA_MAX_TOKENS")]
    pub max_tokens: Option<u32>,
}

/// Settings for OpenRouter's Chat Completions API.
#[derive(Debug, Clone, Section)]
pub struct OpenRouterConfig {
    #[env("OPENROUTER_API_KEY")]
    pub key: Option<String>,

    #[env("OPENROUTER_URL", default = "https://openrouter.ai/api/v1")]
    pub url: String,

    /// The model agents use unless they choose one, such as `anthropic/claude-sonnet-4.6`.
    /// `openrouter/auto` lets OpenRouter pick.
    #[env("OPENROUTER_MODEL", default = "openrouter/auto")]
    pub model: String,

    /// The most tokens a reply may use. Unset leaves it to OpenRouter.
    #[env("OPENROUTER_MAX_TOKENS")]
    pub max_tokens: Option<u32>,
}

/// Settings for xAI's Responses API.
#[derive(Debug, Clone, Section)]
pub struct XaiConfig {
    #[env("XAI_API_KEY")]
    pub key: Option<String>,

    #[env("XAI_URL", default = "https://api.x.ai/v1")]
    pub url: String,

    /// The model agents use unless they choose one.
    #[env("XAI_MODEL", default = "grok-4-1-fast-reasoning")]
    pub model: String,

    /// The most tokens a reply may use. Unset leaves it to xAI.
    #[env("XAI_MAX_TOKENS")]
    pub max_tokens: Option<u32>,
}

/// Settings for [embeddings](crate::embeddings).
#[derive(Debug, Clone, Section)]
pub struct EmbeddingsConfig {
    /// The provider that makes embeddings: `openai`, `azure`, `gemini`, `mistral`, `ollama`, or
    /// `openrouter`. It uses that provider's API key and URL.
    #[env("AI_EMBEDDINGS_PROVIDER", default = "openai")]
    pub provider: String,

    /// The model, when not the provider's default, such as `text-embedding-3-large`. Azure needs
    /// the name of your embeddings deployment.
    #[env("AI_EMBEDDINGS_MODEL")]
    pub model: Option<String>,

    /// How long each vector is, when not the model's default.
    #[env("AI_EMBEDDINGS_DIMENSIONS")]
    pub dimensions: Option<u32>,
}

/// Settings for ElevenLabs, which only [transcribes](crate::Transcription) audio.
#[derive(Debug, Clone, Section)]
pub struct ElevenLabsConfig {
    #[env("ELEVENLABS_API_KEY")]
    pub key: Option<String>,

    #[env("ELEVENLABS_URL", default = "https://api.elevenlabs.io/v1")]
    pub url: String,

    /// The speech-to-text model transcriptions use unless they, or `AI_TRANSCRIPTION_MODEL`,
    /// choose one.
    #[env("ELEVENLABS_MODEL", default = "scribe_v2")]
    pub model: String,
}

/// Settings for [transcription](crate::Transcription).
#[derive(Debug, Clone, Section)]
pub struct TranscriptionConfig {
    /// The provider that transcribes audio: `openai`, `mistral`, or `eleven`. It uses that
    /// provider's API key and URL.
    #[env("AI_TRANSCRIPTION_PROVIDER", default = "openai")]
    pub provider: String,

    /// The model, when not the provider's default, such as `gpt-4o-transcribe`.
    #[env("AI_TRANSCRIPTION_MODEL")]
    pub model: Option<String>,
}
