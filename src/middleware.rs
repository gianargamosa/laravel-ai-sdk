//! Middleware that wraps an agent's prompts, to log them, change them, or answer them itself.
//!
//! ```
//! use ai::{AgentPrompt, AgentResponse, Middleware, Next};
//!
//! /// Tells the model today's date.
//! struct Dated;
//!
//! impl Middleware for Dated {
//!     async fn handle(&self, mut prompt: AgentPrompt, next: Next<'_>) -> laravel::Result<AgentResponse> {
//!         let instructions = format!("{}\n\nIt is now {}.", prompt.instructions(), laravel::now());
//!         prompt.set_instructions(instructions);
//!
//!         next.run(prompt).await
//!     }
//! }
//! ```
//!
//! Return them from [`Agent::middleware`](crate::Agent::middleware), outermost first.

use std::any::type_name;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;

use crate::agent::Run;
use crate::stream::Events;
use crate::{Agent, AgentResponse, Ai, Attachment, Message, Provider, StreamEvent};

type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub trait Middleware: Send + Sync + 'static {
    /// Handle a prompt: change it, then call `next.run(prompt)` for the response, or return a
    /// response without calling `next` at all.
    ///
    /// A streamed prompt streams from inside `next.run`, so a response changed afterwards
    /// reaches only its [`StreamEvent::Finished`].
    fn handle(
        &self,
        prompt: AgentPrompt,
        next: Next<'_>,
    ) -> impl Future<Output = laravel::Result<AgentResponse>> + Send;
}

/// A [`Middleware`], ready to return from [`Agent::middleware`]. Build one with `.into()`:
///
/// ```ignore
/// fn middleware(&self) -> Vec<AgentMiddleware> {
///     vec![Timed.into(), RedactEmails.into()]
/// }
/// ```
#[derive(Clone)]
pub struct AgentMiddleware(Arc<dyn ErasedMiddleware>);

impl AgentMiddleware {
    pub fn new(middleware: impl Middleware) -> Self {
        Self(Arc::new(middleware))
    }
}

impl<M: Middleware> From<M> for AgentMiddleware {
    fn from(middleware: M) -> Self {
        Self::new(middleware)
    }
}

impl fmt::Debug for AgentMiddleware {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0.name())
    }
}

trait ErasedMiddleware: Send + Sync {
    fn name(&self) -> &'static str;
    fn handle<'a>(&'a self, prompt: AgentPrompt, next: Next<'a>) -> BoxFuture<'a, laravel::Result<AgentResponse>>;
}

impl<M: Middleware> ErasedMiddleware for M {
    fn name(&self) -> &'static str {
        type_name::<M>()
    }

    fn handle<'a>(&'a self, prompt: AgentPrompt, next: Next<'a>) -> BoxFuture<'a, laravel::Result<AgentResponse>> {
        Box::pin(Middleware::handle(self, prompt, next))
    }
}

/// A prompt on its way through an agent's middleware.
pub struct AgentPrompt {
    pub(crate) run: Run,
}

impl AgentPrompt {
    /// The agent's type name, such as `app::agents::SupportAgent`.
    pub fn agent(&self) -> &'static str {
        self.run.agent_type
    }

    /// Whether agent `A` is being prompted.
    pub fn is<A: Agent>(&self) -> bool {
        self.run.agent_type == type_name::<A>()
    }

    /// The id that this prompt's [events](crate::events) share.
    pub fn invocation(&self) -> u64 {
        self.run.invocation
    }

    pub fn prompt(&self) -> &str {
        &self.run.prompt
    }

    pub fn set_prompt(&mut self, prompt: impl Into<String>) {
        self.run.prompt = prompt.into();
    }

    pub fn attachments(&self) -> &[Attachment] {
        &self.run.attachments
    }

    pub fn attach(&mut self, attachment: Attachment) {
        self.run.attachments.push(attachment);
    }

    pub fn instructions(&self) -> &str {
        &self.run.instructions
    }

    pub fn set_instructions(&mut self, instructions: impl Into<String>) {
        self.run.instructions = instructions.into();
    }

    /// The conversation before the prompt, from the agent and any
    /// [remembered conversation](crate::Conversation).
    pub fn messages(&self) -> &[Message] {
        &self.run.messages
    }

    pub fn provider(&self) -> Provider {
        self.run.provider
    }

    pub fn model(&self) -> &str {
        &self.run.model
    }
}

impl fmt::Debug for AgentPrompt {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentPrompt")
            .field("agent", &self.run.agent_type)
            .field("prompt", &self.run.prompt)
            .field("provider", &self.run.provider)
            .field("model", &self.run.model)
            .finish_non_exhaustive()
    }
}

/// The rest of the middleware, and then the provider.
pub struct Next<'a> {
    pub(crate) middleware: &'a [AgentMiddleware],
    pub(crate) ai: &'a Ai,
    pub(crate) events: Option<&'a Events>,
}

impl Next<'_> {
    /// Pass the prompt on, and return its response.
    pub async fn run(self, prompt: AgentPrompt) -> laravel::Result<AgentResponse> {
        match self.middleware.split_first() {
            Some((first, rest)) => {
                let next = Next {
                    middleware: rest,
                    ai: self.ai,
                    events: self.events,
                };

                first.0.handle(prompt, next).await
            }
            None if self.ai.is_fake() => {
                let response = prompt.run.fake(self.ai).await?;
                if let Some(events) = self.events {
                    let _ = events.send(Ok(StreamEvent::TextDelta(response.text.clone())));
                }
                Ok(response)
            }
            None => prompt.run.execute(self.events).await,
        }
    }
}
