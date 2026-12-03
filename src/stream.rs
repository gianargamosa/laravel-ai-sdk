use std::pin::Pin;
use std::task::{Context, Poll};

use laravel::stream::{Stream, StreamExt};
use tokio::sync::mpsc;

use crate::{AgentResponse, Citation, ToolCall, ToolResult};

pub(crate) type Events = mpsc::UnboundedSender<laravel::Result<StreamEvent>>;

/// What happens while a streamed prompt runs.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum StreamEvent {
    /// The next piece of the reply's text.
    TextDelta(String),
    /// The model called a tool, which runs next.
    ToolCall(ToolCall),
    /// A tool finished, and its result goes back to the model.
    ToolResult(ToolResult),
    /// The reply cites a source, once per source, after the request that found it.
    Citation(Citation),
    /// The reply is complete. This is always the last event.
    Finished(AgentResponse),
}

/// A reply arriving as it's written, from [`Prompt::stream`](crate::Prompt::stream).
///
/// It's a [`Stream`] of [`StreamEvent`]s. Pass the text on as it arrives, for example as
/// server-sent events:
///
/// ```no_run
/// use ai::StreamEvent;
/// use laravel::http::sse::EventStream;
/// use laravel::stream::TryStreamExt;
///
/// # async fn chat() -> laravel::Result<EventStream> {
/// let mut reply = ai::agent("You are a helpful assistant.")
///     .prompt("Write a haiku about Rust.")
///     .stream()
///     .await?;
///
/// Ok(EventStream::channel(async move |sender| {
///     while let Some(event) = reply.try_next().await? {
///         if let StreamEvent::TextDelta(text) = event {
///             sender.send(text).await?;
///         }
///     }
///
///     Ok(())
/// }))
/// # }
/// ```
#[derive(Debug)]
#[must_use = "streams do nothing unless read"]
pub struct AgentStream {
    receiver: mpsc::UnboundedReceiver<laravel::Result<StreamEvent>>,
}

impl AgentStream {
    pub(crate) fn new(receiver: mpsc::UnboundedReceiver<laravel::Result<StreamEvent>>) -> Self {
        Self { receiver }
    }

    /// Read the rest of the stream and return the finished response.
    pub async fn response(mut self) -> laravel::Result<AgentResponse> {
        while let Some(event) = self.next().await {
            if let StreamEvent::Finished(response) = event? {
                return Ok(response);
            }
        }

        Err(laravel::Error::msg("the AI stream ended before the reply finished"))
    }
}

impl Stream for AgentStream {
    type Item = laravel::Result<StreamEvent>;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.receiver.poll_recv(context)
    }
}
