use std::any::type_name;
use std::collections::HashMap;
use std::future::IntoFuture;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use laravel::time::ExactDuration;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use crate::config::AiConfig;
use crate::conversations::Conversation;
use crate::events::{AgentFailedOver, AgentPrompted, InvokingTool, PromptingAgent, ToolInvoked};
use crate::gateway::{Gateway, Turn};
use crate::middleware::{AgentMiddleware, AgentPrompt, Next};
use crate::stream::Events;
use crate::structured::{self, StructuredResponse};
use crate::{
    AgentResponse, AgentStream, Ai, Attachment, ConversationStore, Error, FinishReason, Message, Provider, StreamEvent,
    Tools,
};

/// An AI agent: instructions, an optional conversation, and tools, prompted through a provider.
///
/// Only [`instructions`](Agent::instructions) is required. Override the other methods to give
/// the agent a conversation to continue, tools, or its own provider and model.
///
/// ```no_run
/// use ai::{Agent, Message, Tools};
///
/// struct SupportAgent {
///     history: Vec<Message>,
/// }
///
/// impl Agent for SupportAgent {
///     fn instructions(&self) -> String {
///         "You answer questions about orders, briefly.".into()
///     }
///
///     fn messages(&self) -> Vec<Message> {
///         self.history.clone()
///     }
/// }
///
/// # async fn example(history: Vec<Message>) -> laravel::Result<()> {
/// let response = SupportAgent { history }.prompt("And when will it arrive?").await?;
/// # Ok(()) }
/// ```
pub trait Agent: Send + Sync {
    /// The system instructions the model follows.
    fn instructions(&self) -> String;

    /// The conversation so far, oldest first. The prompt continues it.
    fn messages(&self) -> Vec<Message> {
        Vec::new()
    }

    /// The tools the model may call.
    fn tools(&self) -> Tools {
        Tools::new()
    }

    /// The provider to use instead of `AI_PROVIDER`.
    fn provider(&self) -> Option<Provider> {
        None
    }

    /// The model to use instead of the provider's configured model.
    fn model(&self) -> Option<String> {
        None
    }

    /// The most requests one prompt may make while the model calls tools.
    fn max_steps(&self) -> u32 {
        10
    }

    /// The most tokens each reply may use, instead of the provider's configured limit.
    fn max_tokens(&self) -> Option<u32> {
        None
    }

    /// How random the reply is, usually from 0 to 1. Some models, such as Gemini 4, ignore it, and
    /// some reject it.
    fn temperature(&self) -> Option<f32> {
        None
    }

    /// Nucleus sampling: the model picks from the likeliest tokens that make up this share of the
    /// probability. Set this or [`temperature`](Agent::temperature), not both.
    fn top_p(&self) -> Option<f32> {
        None
    }

    /// How long each request to the provider may take, instead of `AI_TIMEOUT`.
    fn timeout(&self) -> Option<Duration> {
        None
    }

    /// Fields to add to the request body for `provider`, for options this crate doesn't model,
    /// such as Claude's `thinking`. They replace fields of the same name.
    fn provider_options(&self, provider: Provider) -> Map<String, Value> {
        let _ = provider;
        Map::new()
    }

    /// Middleware that wraps every prompt, outermost first. See [`Middleware`](crate::Middleware).
    fn middleware(&self) -> Vec<AgentMiddleware> {
        Vec::new()
    }

    /// Providers to try in turn, with their configured models, when the agent's provider is rate
    /// limited, overloaded, or out of credits. Providers without an API key are skipped.
    fn failover(&self) -> Vec<Provider> {
        Vec::new()
    }

    /// Prompt the agent. Await the returned [`Prompt`] for the whole reply, or call
    /// [`stream`](Prompt::stream) to receive it as it's written.
    fn prompt(&self, prompt: impl Into<String>) -> Prompt<'_>
    where
        Self: Sized,
    {
        Prompt {
            agent: self,
            agent_type: type_name::<Self>(),
            text: prompt.into(),
            attachments: Vec::new(),
            provider: None,
            model: None,
            schema: None,
            conversation: None,
        }
    }
}

/// An agent built in place, for prompts that don't need a type of their own.
///
/// ```no_run
/// # async fn example() -> laravel::Result<()> {
/// let summary = ai::agent("Summarize the text in one sentence.")
///     .prompt("Rust is a language empowering everyone...")
///     .await?;
/// # Ok(()) }
/// ```
pub fn agent(instructions: impl Into<String>) -> AnonymousAgent {
    AnonymousAgent {
        instructions: instructions.into(),
        messages: Vec::new(),
        tools: Tools::new(),
        provider: None,
        model: None,
        max_steps: 10,
        max_tokens: None,
        temperature: None,
        top_p: None,
        timeout: None,
        provider_options: HashMap::new(),
        failover: Vec::new(),
        middleware: Vec::new(),
    }
}

/// The agent [`agent()`] builds.
#[derive(Debug, Clone)]
pub struct AnonymousAgent {
    instructions: String,
    messages: Vec<Message>,
    tools: Tools,
    provider: Option<Provider>,
    model: Option<String>,
    max_steps: u32,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    timeout: Option<Duration>,
    provider_options: HashMap<Provider, Map<String, Value>>,
    failover: Vec<Provider>,
    middleware: Vec<AgentMiddleware>,
}

impl AnonymousAgent {
    /// Prompt the agent, the same as [`Agent::prompt`], without importing the trait.
    pub fn prompt(&self, prompt: impl Into<String>) -> Prompt<'_> {
        Agent::prompt(self, prompt)
    }

    /// The conversation so far, oldest first.
    pub fn messages(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.messages = messages.into_iter().collect();
        self
    }

    pub fn tools(mut self, tools: Tools) -> Self {
        self.tools = tools;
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

    pub fn max_steps(mut self, steps: u32) -> Self {
        self.max_steps = steps;
        self
    }

    pub fn max_tokens(mut self, tokens: u32) -> Self {
        self.max_tokens = Some(tokens);
        self
    }

    pub fn temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    pub fn top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Fields to add to requests to `provider`. See [`Agent::provider_options`].
    pub fn provider_options(mut self, provider: Provider, options: Map<String, Value>) -> Self {
        self.provider_options.insert(provider, options);
        self
    }

    /// Wrap prompts in one more middleware, inside those added before it.
    pub fn middleware(mut self, middleware: impl Into<AgentMiddleware>) -> Self {
        self.middleware.push(middleware.into());
        self
    }

    /// Providers to fall back to, in order. See [`Agent::failover`].
    pub fn failover(mut self, providers: impl IntoIterator<Item = Provider>) -> Self {
        self.failover = providers.into_iter().collect();
        self
    }
}

impl Agent for AnonymousAgent {
    fn instructions(&self) -> String {
        self.instructions.clone()
    }

    fn messages(&self) -> Vec<Message> {
        self.messages.clone()
    }

    fn tools(&self) -> Tools {
        self.tools.clone()
    }

    fn provider(&self) -> Option<Provider> {
        self.provider
    }

    fn model(&self) -> Option<String> {
        self.model.clone()
    }

    fn max_steps(&self) -> u32 {
        self.max_steps
    }

    fn max_tokens(&self) -> Option<u32> {
        self.max_tokens
    }

    fn temperature(&self) -> Option<f32> {
        self.temperature
    }

    fn top_p(&self) -> Option<f32> {
        self.top_p
    }

    fn timeout(&self) -> Option<Duration> {
        self.timeout
    }

    fn provider_options(&self, provider: Provider) -> Map<String, Value> {
        self.provider_options.get(&provider).cloned().unwrap_or_default()
    }

    fn failover(&self) -> Vec<Provider> {
        self.failover.clone()
    }

    fn middleware(&self) -> Vec<AgentMiddleware> {
        self.middleware.clone()
    }
}

/// A prompt on its way to an agent. Await it for the [`AgentResponse`].
#[must_use = "a prompt does nothing until it's awaited or streamed"]
pub struct Prompt<'a> {
    agent: &'a dyn Agent,
    agent_type: &'static str,
    text: String,
    attachments: Vec<Attachment>,
    provider: Option<Provider>,
    model: Option<String>,
    schema: Option<Value>,
    conversation: Option<Conversation>,
}

impl<'a> Prompt<'a> {
    /// Continue a conversation the SDK keeps: send its earlier messages before the prompt, and
    /// save the prompt and the response to it. The response's
    /// [`conversation`](AgentResponse::conversation) is the conversation's id.
    pub fn remember(mut self, conversation: Conversation) -> Self {
        self.conversation = Some(conversation);
        self
    }

    /// Ask for a reply that matches `T`'s JSON schema, and parse it into a `T`:
    ///
    /// ```no_run
    /// use schemars::JsonSchema;
    /// use serde::Deserialize;
    ///
    /// /// A product review, classified.
    /// #[derive(Deserialize, JsonSchema)]
    /// struct Review {
    ///     /// From 1, the worst, to 5.
    ///     rating: u8,
    ///     /// Short phrases, such as "fast shipping".
    ///     pros: Vec<String>,
    /// }
    ///
    /// # async fn example() -> laravel::Result<()> {
    /// let review = ai::agent("You classify product reviews.")
    ///     .prompt("Arrived in a day and works great, though it's loud.")
    ///     .structured::<Review>()
    ///     .await?;
    ///
    /// println!("{} stars", review.rating);
    /// # Ok(()) }
    /// ```
    pub fn structured<T: DeserializeOwned + JsonSchema>(mut self) -> StructuredPrompt<'a, T> {
        self.schema = Some(structured::schema::<T>());

        StructuredPrompt {
            prompt: self,
            output: PhantomData,
        }
    }

    /// Send images or documents with the prompt, built with [`Image`](crate::Image) and
    /// [`Document`](crate::Document).
    pub fn attachments(mut self, attachments: impl IntoIterator<Item = Attachment>) -> Self {
        self.attachments.extend(attachments);
        self
    }

    /// Send this prompt to another provider than the agent's.
    pub fn provider(mut self, provider: Provider) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Use another model than the agent's.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Stream the reply as the model writes it.
    ///
    /// The returned stream yields [`StreamEvent`]s and ends with [`StreamEvent::Finished`].
    /// The work runs in a task of its own, so the stream may outlive the agent and the request.
    pub async fn stream(mut self) -> laravel::Result<AgentStream> {
        let ai = laravel::resolve::<Ai>().await?;
        let middleware = self.agent.middleware();
        let conversation = self.conversation.take();
        let run = self.into_run()?;
        let (sender, receiver) = mpsc::unbounded_channel();

        laravel::task::spawn(async move {
            let finished = respond(run, &middleware, conversation, &ai, Some(&sender))
                .await
                .map(StreamEvent::Finished);
            let _ = sender.send(finished);
        });

        Ok(AgentStream::new(receiver))
    }

    async fn send(mut self) -> laravel::Result<AgentResponse> {
        let ai = laravel::resolve::<Ai>().await?;
        let middleware = self.agent.middleware();
        let conversation = self.conversation.take();
        let run = self.into_run()?;

        respond(run, &middleware, conversation, &ai, None).await
    }

    fn into_run(self) -> laravel::Result<Run> {
        let config = laravel::config();
        let ai = config.section::<AiConfig>();
        let provider = match self.provider.or_else(|| self.agent.provider()) {
            Some(provider) => provider,
            None => ai.provider.parse()?,
        };

        if !provider.generates_text() {
            return Err(Error::UnsupportedText(provider).into());
        }

        let model = self
            .model
            .or_else(|| self.agent.model())
            .unwrap_or_else(|| Gateway::default_model(provider));
        let failover = self
            .agent
            .failover()
            .into_iter()
            .filter(|fallback| *fallback != provider)
            .collect();

        Ok(Run {
            invocation: next_invocation(),
            agent_type: self.agent_type,
            provider,
            model,
            instructions: self.agent.instructions(),
            messages: self.agent.messages(),
            prompt: self.text,
            attachments: self.attachments,
            tools: self.agent.tools(),
            max_steps: self.agent.max_steps(),
            max_tokens: self.agent.max_tokens(),
            temperature: self.agent.temperature(),
            top_p: self.agent.top_p(),
            timeout: self.agent.timeout().map(ExactDuration::from).unwrap_or(ai.timeout),
            provider_options: Provider::ALL
                .into_iter()
                .map(|provider| (provider, self.agent.provider_options(provider)))
                .filter(|(_, options)| !options.is_empty())
                .collect(),
            failover,
            schema: self.schema,
        })
    }
}

impl<'a> IntoFuture for Prompt<'a> {
    type Output = laravel::Result<AgentResponse>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.send())
    }
}

/// Answer a prompt through the agent's middleware, in the remembered conversation if it has one.
async fn respond(
    mut run: Run,
    middleware: &[AgentMiddleware],
    conversation: Option<Conversation>,
    ai: &Ai,
    events: Option<&Events>,
) -> laravel::Result<AgentResponse> {
    let Some(conversation) = conversation else {
        return Next { middleware, ai, events }.run(AgentPrompt { run }).await;
    };

    let store = laravel::resolve::<dyn ConversationStore>().await?;
    let agent = run.agent_type;
    let prompt = Message::user(&run.prompt).with_attachments(run.attachments.clone());
    run.messages.extend(conversation.recall(&*store).await?);

    let mut response = Next { middleware, ai, events }.run(AgentPrompt { run }).await?;
    response.conversation = Some(conversation.remember(&*store, agent, &prompt, &response).await?);

    Ok(response)
}

/// A prompt whose reply is parsed into a `T`, from [`Prompt::structured`]. Await it for a
/// [`StructuredResponse`].
#[must_use = "a prompt does nothing until it's awaited"]
pub struct StructuredPrompt<'a, T> {
    prompt: Prompt<'a>,
    output: PhantomData<fn() -> T>,
}

impl<'a, T: DeserializeOwned + Send + 'a> IntoFuture for StructuredPrompt<'a, T> {
    type Output = laravel::Result<StructuredResponse<T>>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send + 'a>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move { StructuredResponse::parse(self.prompt.send().await?) })
    }
}

/// Everything one prompt needs, owned, so a streamed prompt can run in a task of its own.
pub(crate) struct Run {
    /// Tells this prompt's events apart from other prompts'.
    pub invocation: u64,
    pub agent_type: &'static str,
    pub provider: Provider,
    pub model: String,
    pub instructions: String,
    pub messages: Vec<Message>,
    pub prompt: String,
    pub attachments: Vec<Attachment>,
    pub tools: Tools,
    pub max_steps: u32,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub timeout: ExactDuration,
    pub provider_options: HashMap<Provider, Map<String, Value>>,
    pub failover: Vec<Provider>,
    /// The JSON schema a structured prompt's reply must match.
    pub schema: Option<Value>,
}

impl Run {
    /// Send the prompt, through the failover providers in turn when one is unavailable.
    pub(crate) async fn execute(mut self, events: Option<&Events>) -> laravel::Result<AgentResponse> {
        self.prompting().await?;
        let mut fallbacks = std::mem::take(&mut self.failover)
            .into_iter()
            .filter(|provider| Gateway::is_configured(*provider));

        loop {
            match self.attempt(events).await {
                Ok(response) => {
                    self.prompted(&response).await?;
                    return Ok(response);
                }
                Err(Attempt::Unavailable(error)) => {
                    let Some(next) = fallbacks.next() else {
                        return Err(error);
                    };

                    AgentFailedOver {
                        invocation: self.invocation,
                        agent: self.agent_type,
                        provider: self.provider,
                        model: self.model.clone(),
                        error: error.to_string(),
                    }
                    .dispatch()
                    .await?;

                    self.provider = next;
                    self.model = Gateway::default_model(next);
                }
                Err(Attempt::Failed(error)) => return Err(error),
            }
        }
    }

    /// Run the prompt on the current provider: send it, run the tools the model calls, and send
    /// their results back, until the model answers without calling a tool.
    async fn attempt(&self, events: Option<&Events>) -> Result<AgentResponse, Attempt> {
        let gateway = Gateway::new(self)?;
        let turns = Turn::load(&self.messages, &self.prompt, &self.attachments).await?;
        let mut transcript = gateway.transcript(&turns)?;
        let mut response = AgentResponse::new(self.provider, self.model.clone());
        // The text of a turn the provider paused, which the next request continues.
        let mut paused_text = String::new();

        for step in 0..self.max_steps {
            let reply = match events {
                Some(events) => gateway.stream(self, &transcript, events).await,
                None => gateway.send(self, &transcript).await,
            };
            // Only the first request may move to another provider: once a tool has run, starting
            // over would run it again.
            let reply = match reply {
                Err(error) if step == 0 && is_unavailable(&error) => return Err(Attempt::Unavailable(error)),
                reply => reply?,
            };

            response.usage += reply.usage;
            response.model = reply.model.clone();
            response.text = format!("{paused_text}{}", reply.text);
            response.finish_reason = reply.finish_reason.clone();

            for citation in &reply.citations {
                if response.cite(citation.clone()) {
                    emit(events, StreamEvent::Citation(citation.clone()));
                }
            }

            if reply.paused {
                paused_text = response.text.clone();
                gateway.record(&mut transcript, &reply, &[]);
                continue;
            }
            paused_text.clear();

            if reply.finish_reason != FinishReason::ToolCalls || reply.tool_calls.is_empty() {
                return Ok(response);
            }

            let mut results = Vec::with_capacity(reply.tool_calls.len());

            for call in &reply.tool_calls {
                emit(events, StreamEvent::ToolCall(call.clone()));
                self.invoking(call).await?;
                let result = self.tools.call(call).await?;
                self.invoked(call, &result).await?;
                emit(events, StreamEvent::ToolResult(result.clone()));
                results.push(result);
            }

            gateway.record(&mut transcript, &reply, &results);
            response.tool_calls.extend(reply.tool_calls);
            response.tool_results.extend(results);
        }

        Err(Error::TooManySteps(self.max_steps).into())
    }

    /// Answer from a faked [`Ai`], firing the same events as a real prompt.
    pub(crate) async fn fake(&self, ai: &Ai) -> laravel::Result<AgentResponse> {
        self.prompting().await?;
        let response = ai.respond_to(self)?;
        self.prompted(&response).await?;

        Ok(response)
    }

    async fn prompting(&self) -> laravel::Result<()> {
        PromptingAgent {
            invocation: self.invocation,
            agent: self.agent_type,
            provider: self.provider,
            model: self.model.clone(),
            prompt: self.prompt.clone(),
        }
        .dispatch()
        .await
    }

    async fn prompted(&self, response: &AgentResponse) -> laravel::Result<()> {
        AgentPrompted {
            invocation: self.invocation,
            agent: self.agent_type,
            prompt: self.prompt.clone(),
            response: response.clone(),
        }
        .dispatch()
        .await
    }

    async fn invoking(&self, call: &crate::ToolCall) -> laravel::Result<()> {
        InvokingTool {
            invocation: self.invocation,
            agent: self.agent_type,
            call: call.clone(),
        }
        .dispatch()
        .await
    }

    async fn invoked(&self, call: &crate::ToolCall, result: &crate::ToolResult) -> laravel::Result<()> {
        ToolInvoked {
            invocation: self.invocation,
            agent: self.agent_type,
            call: call.clone(),
            result: result.clone(),
        }
        .dispatch()
        .await
    }

    /// The fields to add to a request to the current provider.
    pub fn provider_options(&self) -> Option<&Map<String, Value>> {
        self.provider_options.get(&self.provider)
    }
}

/// How a prompt failed on one provider: because the provider is unavailable, so another may
/// answer, or for good.
enum Attempt {
    Unavailable(laravel::Error),
    Failed(laravel::Error),
}

impl<E: Into<laravel::Error>> From<E> for Attempt {
    fn from(error: E) -> Self {
        Self::Failed(error.into())
    }
}

/// Rate limited (429), out of credits (402), or overloaded (503, and Anthropic's 529).
fn is_unavailable(error: &laravel::Error) -> bool {
    matches!(
        error.downcast_ref::<Error>(),
        Some(Error::Api {
            status: Some(402 | 429 | 503 | 529),
            ..
        })
    )
}

pub(crate) fn next_invocation() -> u64 {
    static INVOCATIONS: AtomicU64 = AtomicU64::new(1);

    INVOCATIONS.fetch_add(1, Ordering::Relaxed)
}

fn emit(events: Option<&Events>, event: StreamEvent) {
    if let Some(events) = events {
        let _ = events.send(Ok(event));
    }
}
