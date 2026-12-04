//! Events fired while an agent works, for logging, tracking usage, or auditing tool calls. Listen
//! with `#[listener]`, as for any event:
//!
//! ```ignore
//! use ai::events::AgentPrompted;
//! use laravel::event::{Event, listener};
//!
//! #[listener]
//! pub async fn record_usage(event: Event<AgentPrompted>) {
//!     tracing::info!(agent = event.agent, tokens = event.response.usage.total_tokens(), "AI usage");
//! }
//! ```
//!
//! Every event of one prompt has the same `invocation`, so listeners can tell prompts apart. A
//! listener's error fails the prompt.

use laravel::event::Event;

use crate::{AgentResponse, ImageResponse, Provider, ToolCall, ToolResult};

/// A prompt is about to be sent.
#[derive(Event, Debug, Clone)]
pub struct PromptingAgent {
    pub invocation: u64,
    /// The agent's type name, such as `app::agents::SupportAgent`.
    pub agent: &'static str,
    pub provider: Provider,
    pub model: String,
    pub prompt: String,
}

/// A prompt was answered. The response names the provider and model that answered it, which
/// differ from the agent's after a failover.
#[derive(Event, Debug, Clone)]
pub struct AgentPrompted {
    pub invocation: u64,
    pub agent: &'static str,
    pub prompt: String,
    pub response: AgentResponse,
}

/// The model called a tool, which is about to run.
#[derive(Event, Debug, Clone)]
pub struct InvokingTool {
    pub invocation: u64,
    pub agent: &'static str,
    pub call: ToolCall,
}

/// A tool ran. Its result goes back to the model.
#[derive(Event, Debug, Clone)]
pub struct ToolInvoked {
    pub invocation: u64,
    pub agent: &'static str,
    pub call: ToolCall,
    pub result: ToolResult,
}

/// A provider was unavailable, so the prompt moves to the agent's next
/// [`failover`](crate::Agent::failover) provider.
#[derive(Event, Debug, Clone)]
pub struct AgentFailedOver {
    pub invocation: u64,
    pub agent: &'static str,
    /// The provider and model that failed.
    pub provider: Provider,
    pub model: String,
    pub error: String,
}

/// An [image](crate::image) is about to be generated, once for each provider tried.
#[derive(Event, Debug, Clone)]
pub struct GeneratingImage {
    pub invocation: u64,
    pub provider: Provider,
    pub model: String,
    pub prompt: String,
}

/// An image was generated. The response names the provider and model that made it.
#[derive(Event, Debug, Clone)]
pub struct ImageGenerated {
    pub invocation: u64,
    pub prompt: String,
    pub response: ImageResponse,
}

/// A provider was unavailable, so the image moves to the next
/// [`failover`](crate::PendingImage::failover) provider.
#[derive(Event, Debug, Clone)]
pub struct ImageFailedOver {
    pub invocation: u64,
    /// The provider and model that failed.
    pub provider: Provider,
    pub model: String,
    pub error: String,
}
