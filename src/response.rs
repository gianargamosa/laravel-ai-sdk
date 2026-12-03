use std::fmt;
use std::ops::{Add, AddAssign};

use serde::Serialize;

use crate::{Citation, Message, Provider, ToolCall, ToolResult};

/// Tokens a prompt used, summed over every step of the agent's tool loop.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl Usage {
    /// Input and output tokens together.
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }
}

impl Add for Usage {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            input_tokens: self.input_tokens + other.input_tokens,
            output_tokens: self.output_tokens + other.output_tokens,
        }
    }
}

impl AddAssign for Usage {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

/// Why the model stopped writing.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
#[non_exhaustive]
pub enum FinishReason {
    /// The model finished its reply.
    Stop,
    /// The reply hit the token limit and is cut short.
    Length,
    /// The model asked to call tools. A finished prompt only ends this way when its tools ran out
    /// of steps, which is an error, so you'll rarely see it.
    ToolCalls,
    /// The model declined to answer. The text may be empty or explain the refusal.
    Refusal,
    /// A reason this crate doesn't know, as the provider named it.
    Other(String),
}

/// The finished answer to a prompt.
///
/// Displays as its text, so `format!("{response}")` and `response.to_string()` give the reply.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AgentResponse {
    /// The model's final reply.
    pub text: String,
    pub usage: Usage,
    pub provider: Provider,
    /// The model that answered, as the provider reported it.
    pub model: String,
    pub finish_reason: FinishReason,
    /// Every tool call the model made while answering, in order.
    pub tool_calls: Vec<ToolCall>,
    /// The result of each tool call, in the same order.
    pub tool_results: Vec<ToolResult>,
    /// The sources the reply drew on, such as pages a [`WebSearch`](crate::WebSearch) found,
    /// each once.
    pub citations: Vec<Citation>,
    /// The id of the conversation a [remembered](crate::Prompt::remember) prompt was saved to.
    pub conversation: Option<String>,
}

impl AgentResponse {
    pub(crate) fn new(provider: Provider, model: String) -> Self {
        Self {
            text: String::new(),
            usage: Usage::default(),
            provider,
            model,
            finish_reason: FinishReason::Stop,
            tool_calls: Vec::new(),
            tool_results: Vec::new(),
            citations: Vec::new(),
            conversation: None,
        }
    }

    /// The reply as an assistant [`Message`], to keep in the conversation's history.
    /// Add a source, unless it's already cited. Returns whether it was new.
    pub(crate) fn cite(&mut self, citation: Citation) -> bool {
        let new = !self.citations.iter().any(|existing| existing.url == citation.url);
        if new {
            self.citations.push(citation);
        }
        new
    }

    pub fn message(&self) -> Message {
        Message::assistant(&self.text)
    }
}

impl fmt::Display for AgentResponse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text)
    }
}
