//! An AI SDK for [Laravel for Rust](https://laravel.com/rust), ported from
//! [laravel/ai](https://github.com/laravel/ai).
//!
//! Describe an [`Agent`] once, with its instructions, conversation, and [`Tool`]s, then prompt it
//! through Anthropic, OpenAI, Gemini, DeepSeek, Azure OpenAI, Groq, Mistral, Ollama, OpenRouter, or
//! xAI:
//!
//! ```no_run
//! use ai::Agent;
//!
//! struct SupportAgent;
//!
//! impl Agent for SupportAgent {
//!     fn instructions(&self) -> String {
//!         "You answer questions about orders, briefly.".into()
//!     }
//! }
//!
//! # async fn example() -> laravel::Result<()> {
//! let response = SupportAgent.prompt("Where is my order?").await?;
//!
//! println!("{response}");
//! # Ok(()) }
//! ```
//!
//! Register [`AiServiceProvider`] in your application, and set the provider's API key, such as
//! `ANTHROPIC_API_KEY`. In tests, swap in [`Ai::fake`] so no request leaves your machine.

mod agent;
mod config;
mod console;
mod conversations;
mod embeddings;
mod error;
pub mod events;
mod fake;
mod files;
mod gateway;
mod message;
mod middleware;
mod provider;
mod provider_tools;
mod queue;
mod response;
mod service_provider;
mod stream;
mod structured;
mod tool;
mod transcription;

pub use agent::{Agent, AnonymousAgent, Prompt, StructuredPrompt, agent};
pub use config::{
    AiConfig, AnthropicConfig, AzureOpenAiConfig, DeepSeekConfig, EmbeddingsConfig, GeminiConfig, GroqConfig,
    MistralConfig, OllamaConfig, OpenAiConfig, OpenRouterConfig, XaiConfig,
};
pub use config::{ElevenLabsConfig, TranscriptionConfig};
#[cfg(feature = "database")]
pub use conversations::DatabaseConversationStore;
pub use conversations::{Conversation, ConversationStore, MemoryConversationStore};
pub use embeddings::{EmbeddingsResponse, PendingEmbeddings, embeddings};
pub use error::Error;
pub use fake::{Ai, Embedded, Prompted, Transcribed};
pub use files::{Attachment, Document, Image};
pub use message::{Message, Role};
pub use middleware::{AgentMiddleware, AgentPrompt, Middleware, Next};
pub use provider::Provider;
pub use provider_tools::{Citation, FileSearch, ProviderTool, WebFetch, WebSearch};
pub use queue::{BroadcastChannel, InvokeAgent, QueueAgent, QueuedPrompt};
pub use response::{AgentResponse, FinishReason, Usage};
pub use service_provider::AiServiceProvider;
pub use stream::{AgentStream, StreamEvent};

#[doc(hidden)]
pub mod __private {
    pub use crate::queue::QueueableAgent;
    pub use inventory;
}
pub use structured::StructuredResponse;
pub use tool::{Tool, ToolCall, ToolResult, Tools};
pub use transcription::{PendingTranscription, Transcription, TranscriptionResponse, TranscriptionSegment};
