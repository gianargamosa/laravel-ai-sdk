//! Prompts answered by a queue worker, and replies broadcast to the browser as they're written.

use std::any::type_name;
use std::future::IntoFuture;
use std::pin::Pin;

use laravel::broadcast;
use laravel::queue::{JobId, Queueable, job};
use laravel::stream::TryStreamExt;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Agent, AgentResponse, Attachment, Conversation, Error, Prompt, Provider, StreamEvent};

type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send>>;

/// A channel a reply is broadcast to, named without its `private-` or `presence-` prefix.
/// Authorize private and presence channels in `src/routes/channels.rs`, as for any broadcast.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", content = "name", rename_all = "snake_case")]
pub enum BroadcastChannel {
    Public(String),
    Private(String),
    Presence(String),
}

impl BroadcastChannel {
    pub fn public(name: impl Into<String>) -> Self {
        Self::Public(name.into())
    }

    pub fn private(name: impl Into<String>) -> Self {
        Self::Private(name.into())
    }

    pub fn presence(name: impl Into<String>) -> Self {
        Self::Presence(name.into())
    }

    async fn send(&self, event: &str, payload: &Value) -> laravel::Result<()> {
        let channel = match self {
            Self::Public(name) => broadcast::public(name),
            Self::Private(name) => broadcast::private(name),
            Self::Presence(name) => broadcast::presence(name),
        };

        channel.send_now(event, payload).await
    }
}

impl Prompt<'_> {
    /// Stream the reply to `channels` as it's written, and return the whole response.
    ///
    /// Each [`StreamEvent`] is broadcast immediately, as `text_delta`, `tool_call`,
    /// `tool_result`, `citation`, and finally `stream_end` with the response, or `error`. Every
    /// payload has the prompt's `invocation` id, which is also the response's `invocation`, so
    /// the browser can tell replies apart.
    pub async fn broadcast(
        self,
        channels: impl IntoIterator<Item = BroadcastChannel>,
    ) -> laravel::Result<AgentResponse> {
        let channels: Vec<BroadcastChannel> = channels.into_iter().collect();
        let invocation = laravel::str::uuid7().to_string();

        match broadcast_stream(self, &channels, &invocation).await {
            Ok(response) => Ok(response),
            Err(error) => {
                send_all(
                    &channels,
                    "error",
                    json!({ "invocation": invocation, "message": "The reply failed." }),
                )
                .await?;
                Err(error)
            }
        }
    }
}

async fn broadcast_stream(
    prompt: Prompt<'_>,
    channels: &[BroadcastChannel],
    invocation: &str,
) -> laravel::Result<AgentResponse> {
    let mut stream = prompt.stream().await?;

    while let Some(event) = stream.try_next().await? {
        let (name, mut payload) = match &event {
            StreamEvent::TextDelta(delta) => ("text_delta", json!({ "delta": delta })),
            StreamEvent::ToolCall(call) => ("tool_call", json!({ "tool_call": call })),
            StreamEvent::ToolResult(result) => ("tool_result", json!({ "tool_result": result })),
            StreamEvent::Citation(citation) => ("citation", json!({ "citation": citation })),
            StreamEvent::Finished(response) => ("stream_end", json!({ "response": response })),
        };
        payload["invocation"] = json!(invocation);
        send_all(channels, name, payload).await?;

        if let StreamEvent::Finished(response) = event {
            return Ok(response);
        }
    }

    Err(laravel::Error::msg("the AI stream ended before the reply finished"))
}

async fn send_all(channels: &[BroadcastChannel], event: &str, payload: Value) -> laravel::Result<()> {
    for channel in channels {
        channel.send(event, &payload).await?;
    }

    Ok(())
}

/// Lets a queue worker prompt agents of type `A`, which it rebuilds from their serde form.
/// Register each agent you [`queue`](QueueAgent::queue) once, anywhere in your crate:
///
/// ```ignore
/// #[derive(Serialize, Deserialize)]
/// pub struct SupportAgent {
///     pub customer_id: i64,
/// }
///
/// impl Agent for SupportAgent { /* ... */ }
///
/// ai::queueable!(SupportAgent);
/// ```
#[macro_export]
macro_rules! queueable {
    ($agent:ty) => {
        $crate::__private::inventory::submit! {
            $crate::__private::QueueableAgent::new::<$agent>()
        }
    };
}

/// An agent type [`queueable!`] registered.
#[doc(hidden)]
pub struct QueueableAgent {
    name: fn() -> &'static str,
    run: fn(InvokeAgent) -> BoxFuture<laravel::Result<()>>,
}

impl QueueableAgent {
    pub const fn new<A: Agent + DeserializeOwned + 'static>() -> Self {
        Self {
            name: type_name::<A>,
            run: run::<A>,
        }
    }

    fn find(name: &str) -> laravel::Result<&'static Self> {
        inventory::iter::<Self>
            .into_iter()
            .find(|agent| (agent.name)() == name)
            .ok_or_else(|| Error::UnqueueableAgent(name.to_owned()).into())
    }
}

inventory::collect!(QueueableAgent);

fn run<A: Agent + DeserializeOwned + 'static>(job: InvokeAgent) -> BoxFuture<laravel::Result<()>> {
    Box::pin(async move {
        let agent: A = serde_json::from_value(job.state)?;
        let mut prompt = agent.prompt(job.prompt).attachments(job.attachments);

        if let Some(provider) = job.provider {
            prompt = prompt.provider(provider);
        }
        if let Some(model) = job.model {
            prompt = prompt.model(model);
        }
        if let Some(conversation) = job.conversation {
            prompt = prompt.remember(conversation);
        }

        match job.broadcast.is_empty() {
            true => prompt.await.map(drop),
            false => prompt.broadcast(job.broadcast).await.map(drop),
        }
    })
}

/// Queue a prompt for an agent that serializes, so a worker answers it. Register the agent with
/// [`queueable!`] first.
pub trait QueueAgent: Agent + Serialize + Sized {
    /// Queue `prompt`. Await the returned [`QueuedPrompt`] to push it onto the queue, which
    /// returns the job's id.
    ///
    /// The worker's response isn't returned: [remember](QueuedPrompt::remember) the
    /// conversation, [broadcast](QueuedPrompt::broadcast) the reply, or listen for
    /// [`AgentPrompted`](crate::events::AgentPrompted).
    fn queue(&self, prompt: impl Into<String>) -> QueuedPrompt<'_, Self> {
        QueuedPrompt {
            agent: self,
            prompt: prompt.into(),
            attachments: Vec::new(),
            provider: None,
            model: None,
            conversation: None,
            broadcast: Vec::new(),
            queue: None,
        }
    }
}

impl<A: Agent + Serialize> QueueAgent for A {}

/// A prompt on its way to the queue, from [`QueueAgent::queue`].
#[must_use = "a queued prompt is pushed only when it's awaited"]
pub struct QueuedPrompt<'a, A> {
    agent: &'a A,
    prompt: String,
    attachments: Vec<Attachment>,
    provider: Option<Provider>,
    model: Option<String>,
    conversation: Option<Conversation>,
    broadcast: Vec<BroadcastChannel>,
    queue: Option<String>,
}

impl<A: Agent + Serialize> QueuedPrompt<'_, A> {
    /// Attachments the worker reads when it sends the prompt. Use stored files, such as
    /// [`Document::from_storage`](crate::Document::from_storage), rather than paths on this
    /// machine.
    pub fn attachments(mut self, attachments: impl IntoIterator<Item = Attachment>) -> Self {
        self.attachments.extend(attachments);
        self
    }

    pub fn provider(mut self, provider: Provider) -> Self {
        self.provider = Some(provider);
        self
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Continue and save to a conversation, as [`Prompt::remember`] does.
    pub fn remember(mut self, conversation: Conversation) -> Self {
        self.conversation = Some(conversation);
        self
    }

    /// Broadcast the reply as the worker writes it, as [`Prompt::broadcast`] does.
    pub fn broadcast(mut self, channels: impl IntoIterator<Item = BroadcastChannel>) -> Self {
        self.broadcast.extend(channels);
        self
    }

    /// Push onto this queue instead of the default one.
    pub fn on_queue(mut self, queue: impl Into<String>) -> Self {
        self.queue = Some(queue.into());
        self
    }

    async fn push(self) -> laravel::Result<JobId> {
        let agent = type_name::<A>();
        QueueableAgent::find(agent)?;

        let job = InvokeAgent {
            agent: agent.to_owned(),
            state: serde_json::to_value(self.agent)?,
            prompt: self.prompt,
            attachments: self.attachments,
            provider: self.provider,
            model: self.model,
            conversation: self.conversation,
            broadcast: self.broadcast,
        };

        match self.queue {
            Some(queue) => job.dispatch().on_queue(queue).await,
            None => job.dispatch().await,
        }
    }
}

impl<'a, A: Agent + Serialize> IntoFuture for QueuedPrompt<'a, A> {
    type Output = laravel::Result<JobId>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.push())
    }
}

/// Prompts a [`queueable!`] agent on a queue worker. Push one with [`QueueAgent::queue`].
#[derive(Debug, Queueable)]
pub struct InvokeAgent {
    /// The agent's type name.
    pub agent: String,
    /// The agent, serialized.
    pub state: Value,
    pub prompt: String,
    pub attachments: Vec<Attachment>,
    pub provider: Option<Provider>,
    pub model: Option<String>,
    pub conversation: Option<Conversation>,
    pub broadcast: Vec<BroadcastChannel>,
}

// A prompt that fails partway may already have run tools, so it isn't retried.
#[job(name = "ai.invoke_agent", tries = 1)]
impl InvokeAgent {
    async fn handle(self) -> laravel::Result<()> {
        let agent = QueueableAgent::find(&self.agent)?;

        (agent.run)(self).await
    }
}
