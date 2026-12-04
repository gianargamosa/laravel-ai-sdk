use crate::Provider;

/// What can go wrong when prompting an agent.
///
/// Every function in this crate returns `laravel::Result`, so these errors arrive as
/// `laravel::Error`. Inspect one with `error.downcast_ref::<ai::Error>()`.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The provider's API key isn't configured.
    #[error("set {variable} to use the {provider} provider")]
    MissingKey { provider: Provider, variable: &'static str },

    /// `AI_PROVIDER` names a provider this crate doesn't support.
    #[error(
        "unknown AI provider `{0}`, expected anthropic, openai, gemini, deepseek, azure, groq, mistral, ollama, \
         eleven, openrouter, or xai"
    )]
    UnknownProvider(String),

    /// The provider rejected the request or failed while answering it.
    #[error("{provider} returned an error{}: {message}", status.map(|status| format!(" ({status})")).unwrap_or_default())]
    Api {
        provider: Provider,
        /// The HTTP status, or `None` for an error reported partway through a stream.
        status: Option<u16>,
        /// The provider's error type, such as `invalid_request_error`.
        kind: String,
        message: String,
    },

    /// The provider sent a response this crate couldn't read.
    #[error("{provider} sent a response that couldn't be read: {detail}")]
    UnexpectedResponse { provider: Provider, detail: String },

    /// The provider can't read this kind of attachment.
    #[error("{provider} can't read {attachment}")]
    UnsupportedAttachment {
        provider: Provider,
        attachment: &'static str,
    },

    /// A queued prompt's agent wasn't registered with [`queueable!`](crate::queueable).
    #[error("`{0}` can't be queued: register it with `ai::queueable!`")]
    UnqueueableAgent(String),

    /// A remembered prompt names a conversation the store doesn't have.
    #[error("there's no conversation `{0}`")]
    UnknownConversation(String),

    /// The provider can't run one of the agent's provider tools.
    #[error("{provider} has no {tool} tool")]
    UnsupportedTool { provider: Provider, tool: &'static str },

    /// A structured prompt's reply isn't JSON that matches the type it asked for.
    #[error("{provider} replied with data that doesn't match the requested type: {detail}")]
    InvalidStructuredOutput { provider: Provider, detail: String },

    /// The model kept calling tools past the agent's [`max_steps`](crate::Agent::max_steps).
    /// The provider has no embeddings API.
    #[error("{0} doesn't make embeddings")]
    UnsupportedEmbeddings(Provider),

    /// The inputs to embed were empty, or one was blank.
    #[error("invalid embeddings input: {0}")]
    InvalidEmbeddingsInput(String),

    /// The provider has no speech-to-text API.
    #[error("{0} doesn't transcribe audio")]
    UnsupportedTranscription(Provider),

    /// The model can't label speakers, so it can't make a diarized transcript.
    #[error("{provider}'s {model} can't diarize a transcript")]
    UnsupportedDiarization { provider: Provider, model: String },

    /// The audio to transcribe is empty.
    #[error("there's no audio to transcribe")]
    EmptyAudio,

    /// The provider doesn't answer prompts, such as ElevenLabs, which only transcribes.
    #[error("{0} doesn't answer prompts")]
    UnsupportedPrompts(Provider),

    #[error("the agent was still calling tools after {0} steps")]
    TooManySteps(u32),

    /// A faked [`Ai`](crate::Ai) ran out of responses.
    #[error("the AI fake has no response left for the prompt {0:?}")]
    NoFakeResponse(String),

    /// A faked [`Ai`](crate::Ai) that [prevents stray transcriptions](crate::Ai::prevent_stray_transcriptions)
    /// ran out of transcripts.
    #[error("the AI fake has no transcript left")]
    NoFakeTranscription,
}
