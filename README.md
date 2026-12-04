# laravel-ai-sdk

An AI SDK for [Laravel for Rust](https://laravel.com/rust), ported from [laravel/ai](https://github.com/laravel/ai). Describe an agent once, with its instructions, conversation, and tools, then prompt it through Anthropic, OpenAI, Gemini, DeepSeek, Azure OpenAI, Groq, Mistral, Ollama, OpenRouter, or xAI:

```rust
use ai::Agent;

let response = SupportAgent.prompt("Where is my order?").await?;
```

It covers the core of laravel/ai:

- **Agents:** instructions, a conversation to continue, tools, and a provider and model of their own.
- **Tools:** plain Rust functions with typed input. The crate runs the tool loop until the model answers.
- **Streaming:** the reply arrives as it's written, ready for server-sent events.
- **Ten providers:** Anthropic, OpenAI, Gemini, DeepSeek, Azure OpenAI, Groq, Mistral, Ollama, OpenRouter, and xAI, behind one API.
- **Test fakes:** `Ai::fake()` replies with canned text and records every prompt, so tests never call a provider.

Image generation, audio, reranking, and Amazon Bedrock aren't ported yet.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Agents](#agents)
- [Conversations](#conversations)
- [Attachments](#attachments)
- [Tools](#tools)
- [Provider tools](#provider-tools)
- [Structured output](#structured-output)
- [Embeddings](#embeddings)
- [Files](#files)
- [Vector stores](#vector-stores)
- [Streaming](#streaming)
- [Broadcasting and queueing](#broadcasting-and-queueing)
- [Middleware](#middleware)
- [Failover](#failover)
- [Events](#events)
- [Generators](#generators)
- [Responses](#responses)
- [Errors](#errors)
- [Testing](#testing)
- [Running the tests](#running-the-tests)
- [License](#license)

## Installation

The crate needs Rust 1.99 or later and a [Laravel for Rust](https://laravel.com/rust) 0.1 application. Add it with Cargo:

```shell
cargo add laravel-ai-sdk
```

The crate is imported as `ai`, so you write `use ai::Agent`, not `use laravel_ai_sdk::Agent`. Register its service provider in `src/app.rs`:

```rust
Application::configure()
    .with_providers(|providers| {
        providers.add(ai::AiServiceProvider);
    })
```

The service provider loads the [configuration](#configuration), registers the `Ai` service, and adds the [generator commands](#generators).

### Features

| Feature | |
| --- | --- |
| `database` | Keep [remembered conversations](#remembered-conversations) in your database with `DatabaseConversationStore`, and register its migration. Off by default. |

## Quick start

Set a provider's key in `.env`:

```ini
AI_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

Write an agent, here in `src/agents/support_agent.rs` (or generate one with `laravel make:agent SupportAgent`):

```rust
use ai::Agent;

pub struct SupportAgent;

impl Agent for SupportAgent {
    fn instructions(&self) -> String {
        "You answer customers' questions about their orders. Keep replies short.".into()
    }
}
```

Prompt it from a handler:

```rust
use ai::Agent;
use laravel::prelude::*;

use crate::agents::SupportAgent;

#[laravel::input]
pub struct Question {
    #[validate(required, max_length(2000))]
    pub question: String,
}

pub async fn store(Valid(input): Valid<Question>) -> laravel::Result<String> {
    let response = SupportAgent.prompt(&input.question).await?;

    Ok(response.text)
}
```

From there, give the agent [tools](#tools), [stream](#streaming) its reply, or [remember](#remembered-conversations) the conversation. In tests, swap in [`Ai::fake()`](#testing) so nothing calls the provider.

## Configuration

Set the default provider and its API key in `.env`:

```ini
AI_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

| Variable | Default | |
| --- | --- | --- |
| `AI_PROVIDER` | `anthropic` | `anthropic`, `openai`, `gemini`, `deepseek`, `azure`, `groq`, `mistral`, `ollama`, `openrouter`, or `xai` |
| `AI_TIMEOUT` | `300` | Seconds to wait for a provider. While streaming, this applies to each chunk. |
| `ANTHROPIC_API_KEY` | | |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | |
| `ANTHROPIC_MAX_TOKENS` | `16000` | Anthropic requires a limit on every request. |
| `ANTHROPIC_VERSION` | `2026-10-21` | The `anthropic-version` header. |
| `OPENAI_API_KEY` | | |
| `OPENAI_MODEL` | `gpt-6.2-sol` | |
| `OPENAI_MAX_TOKENS` | | Unset leaves it to OpenAI. |
| `GEMINI_API_KEY` | | |
| `GEMINI_MODEL` | `gemini-4-hydrogen` | |
| `GEMINI_MAX_TOKENS` | | Unset leaves it to Gemini. |
| `DEEPSEEK_API_KEY` | | |
| `DEEPSEEK_MODEL` | `deepseek-flash` | |
| `DEEPSEEK_MAX_TOKENS` | | Unset leaves it to DeepSeek. |
| `AZURE_OPENAI_API_KEY` | | |
| `AZURE_OPENAI_URL` | | Required: the resource's endpoint, such as `https://acme.openai.azure.com`. |
| `AZURE_OPENAI_DEPLOYMENT` | `gpt-4o` | The deployment's name, which Azure takes as the model. |
| `GROQ_API_KEY` | | |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | |
| `MISTRAL_API_KEY` | | |
| `MISTRAL_MODEL` | `mistral-medium-latest` | |
| `OLLAMA_URL` | `http://localhost:11434/v1` | Ollama needs no key. `OLLAMA_API_KEY` is sent if set. |
| `OLLAMA_MODEL` | `llama3.1:8b` | Pull it with `ollama pull` first. |
| `OPENROUTER_API_KEY` | | |
| `OPENROUTER_MODEL` | `openrouter/auto` | A model such as `anthropic/claude-sonnet-4.6`, or `openrouter/auto` to let OpenRouter pick. |
| `XAI_API_KEY` | | |
| `XAI_MODEL` | `grok-4-1-fast-reasoning` | |

Every provider also reads a base URL (`ANTHROPIC_URL`, `OPENAI_URL`, `GROQ_URL`, and so on), for a proxy or a compatible gateway, and a `*_MAX_TOKENS` limit, which is left to the provider when unset (`AZURE_OPENAI_MAX_TOKENS` for Azure).

The settings live in configuration sections (`AiConfig`, `AnthropicConfig`, `OpenAiConfig`, `GroqConfig`, and so on), so you can also read or change them in `with_config`. `Provider::ALL` lists every provider, and `Provider::reads_documents()` says which ones take documents.

The crate talks to each provider's own API:

| Provider | API |
| --- | --- |
| Anthropic | [Messages](https://docs.claude.com/en/api/messages) |
| OpenAI | [Responses](https://platform.openai.com/docs/api-reference/responses) |
| Gemini | [Interactions](https://ai.google.dev/api/interactions-api) |
| DeepSeek | [Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion) |
| Azure OpenAI | Responses, under `/openai/v1` on the resource's endpoint, with an `api-key` header |
| Groq | Chat Completions |
| Mistral | Chat Completions |
| Ollama | Its OpenAI-compatible Chat Completions |
| OpenRouter | Chat Completions |
| xAI | Responses |

## Agents

An agent is any type that implements `ai::Agent`. Only `instructions` is required:

```rust
use ai::Agent;

pub struct SupportAgent;

impl Agent for SupportAgent {
    fn instructions(&self) -> String {
        "You answer questions about orders. Keep replies short.".into()
    }
}
```

Prompt it, and await the reply:

```rust
let response = SupportAgent.prompt("Where is my order?").await?;

println!("{response}");
```

Override the trait's other methods to change how the agent runs:

| Method | Default | |
| --- | --- | --- |
| `messages()` | none | The conversation so far. See [Conversations](#conversations). |
| `tools()` | none | See [Tools](#tools). |
| `provider()` | `AI_PROVIDER` | |
| `model()` | the provider's configured model | |
| `max_tokens()` | the provider's configured limit | |
| `max_steps()` | `10` | The most requests one prompt may make while the model calls tools. |
| `temperature()`, `top_p()` | the model's | Sampling. Set one, not both. Gemini 4 ignores them, and some Claude models reject them. |
| `timeout()` | `AI_TIMEOUT` | How long each request may take. |
| `provider_options(provider)` | none | Fields added to the request body for `provider`, such as Claude's `thinking`. They replace fields of the same name. |
| `failover()` | none | See [Failover](#failover). |

A single prompt may also choose its provider or model:

```rust
use ai::Provider;

let response = SupportAgent
    .prompt("Where is my order?")
    .provider(Provider::Gemini)
    .model("gemini-3.1-flash-lite")
    .await?;
```

For a one-off prompt, build an agent in place with `ai::agent`:

```rust
let summary = ai::agent("Summarize the text in one sentence.")
    .prompt(&post.body)
    .await?;
```

`ai::agent` returns an `AnonymousAgent`, which has a builder method for each setting: `.messages(..)`, `.tools(..)`, `.provider(..)`, `.model(..)`, `.max_tokens(..)`, `.max_steps(..)`, `.temperature(..)`, `.top_p(..)`, `.timeout(..)`,
`.provider_options(provider, ..)`, and `.failover(..)`.

## Conversations

Return earlier messages from `messages()`, oldest first, and the prompt continues them. `Message` serializes with serde, so you can keep a conversation in the session or the database:

```rust
use ai::{Agent, Message};

pub struct SupportAgent {
    pub history: Vec<Message>,
}

impl Agent for SupportAgent {
    fn instructions(&self) -> String {
        "You answer questions about orders.".into()
    }

    fn messages(&self) -> Vec<Message> {
        self.history.clone()
    }
}

let mut history = vec![Message::user("Where is my order?"), Message::assistant("It shipped on Monday.")];

let response = SupportAgent { history: history.clone() }
    .prompt("When will it arrive?")
    .await?;

history.push(Message::user("When will it arrive?"));
history.push(response.message());
```

### Remembered conversations

The crate can keep conversations for you. Call `.remember(..)` on a prompt, and it sends the conversation's earlier messages before the prompt, then saves the prompt and the reply:

```rust
use ai::Conversation;

// A new conversation for the user, created when the reply arrives.
let response = SupportAgent
    .prompt("Where is my order?")
    .remember(Conversation::new().user(user.id))
    .await?;

let conversation_id = response.conversation.unwrap();

// Later, by its id, or the user's most recent one.
SupportAgent
    .prompt("When will it arrive?")
    .remember(Conversation::resume(&conversation_id))
    .await?;

let latest = Conversation::latest(user.id).await?;
```

A new conversation is titled with the prompt's first line. Each prompt sends the latest 100 messages; `.limit(n)` changes that. Tool calls are saved with the reply but not sent again.

Conversations are kept by a `ConversationStore`. Enable the crate's `database` feature for `DatabaseConversationStore`, which the service provider registers along with a migration for laravel/ai's `agent_conversations` and `agent_conversation_messages` tables. Run `migrate` after enabling it. The feature uses your application's database driver, so enable one, such as `database-postgres`, on `laravel-rust`:

```toml
laravel-ai-sdk = { version = "0.1", features = ["database"] }
```

Without the feature, register a store of your own with `instance_as::<dyn ConversationStore>`. `MemoryConversationStore` keeps conversations in memory, for tests:

```rust
app.swap_as::<dyn ConversationStore>(Arc::new(MemoryConversationStore::new()));
```

## Attachments

Send images and documents with a prompt. Build them with `Image` and `Document`, from base64, bytes, a path, a storage disk, a URL, or a file already uploaded to the provider:

```rust
use ai::{Attachment, Document, Image};

let response = ai::agent("You review receipts.")
    .prompt("What did I spend, and where?")
    .attachments([
        Image::from_path("receipts/lunch.jpg"),
        Image::from_url("https://example.com/dinner.png"),
        Document::from_storage("statements/march.pdf"),
        Document::from_disk("s3", "statements/april.pdf"),
        Document::from_string("date,total\n2026-03-01,42", "text/csv").named("Expenses"),
        Document::from_id("file_011CNha8iCJcU1wXNR6q4V8w"),
    ])
    .await?;
```

A file a user uploads becomes an attachment with `Image::from_upload`, `Document::from_upload`, or `Attachment::from_upload`, which sends JPEG, PNG, GIF, and WebP files as images and anything else as a document:

```rust
let receipt = Attachment::from_upload(&form.receipt).await?;
```

Paths and storage files are read when the prompt is sent, and their type comes from their name, unless you set one with `with_mime_type`. A user's `Message` carries attachments too, with `Message::user("...").with_attachments([...])`. Attachments serialize in the same form laravel/ai stores them, such as `{"type": "stored-document", "path": "statements/march.pdf"}`, so stored conversations keep their files by reference.

Providers read attachments differently:

| | Anthropic | OpenAI, Azure | Gemini | OpenRouter | DeepSeek, Groq, Mistral, Ollama | xAI |
|---|---|---|---|---|---|---|
| Images | Yes | Yes | Yes | Yes, not by provider file id | Yes, not by provider file id | Yes |
| Documents | PDFs, and text files as text | Yes | Yes | Yes, not by provider file id | No | No |

Whether a model reads images depends on the model, especially on Groq, Mistral, Ollama, and OpenRouter.

A prompt with an attachment its provider can't read fails with `ai::Error::UnsupportedAttachment` before anything is sent.

## Tools

A tool is a type that implements `ai::Tool`. Its input is a struct that derives serde's `Deserialize` and [schemars](https://docs.rs/schemars)' `JsonSchema`. The model sees the JSON schema generated from it, so the fields' doc comments become their descriptions:

```rust
use ai::Tool;
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
pub struct OrderLookup {
    /// The order number, such as "A-1042".
    pub number: String,
}

pub struct LookUpOrder;

impl Tool for LookUpOrder {
    type Input = OrderLookup;

    fn description(&self) -> &str {
        "Look up an order's status by its number."
    }

    async fn handle(&self, input: OrderLookup) -> laravel::Result<String> {
        // Your own code, such as a model query.
        let status = crate::orders::status(&input.number).await?;

        Ok(format!("Order {} is {status}.", input.number))
    }
}
```

Give the agent its tools:

```rust
use ai::Tools;

impl Agent for SupportAgent {
    // ...

    fn tools(&self) -> Tools {
        Tools::new().tool(LookUpOrder)
    }
}
```

When the model calls a tool, the crate runs it, sends the result back, and repeats until the model answers. That's at most `max_steps()` requests per prompt. The response lists every call and its result in `tool_calls` and `tool_results`.

A tool's name defaults to its type name in snake case, so `LookUpOrder` is `look_up_order`. Override `name()` to choose another.

If the model sends input that doesn't match the schema, or names a tool the agent doesn't have, it gets an error result and can try again. An error returned from `handle` ends the prompt with that error.

The crate keeps each provider's own record of a turn and sends it back verbatim, so the tool loop works with reasoning models:

- Claude's thinking blocks
- OpenAI's reasoning items
- Gemini's thought signatures
- DeepSeek's `reasoning_content`

## Provider tools

Some tools run at the provider rather than in your application. Add them to an agent's `Tools` with `provider_tool`:

```rust
use ai::{FileSearch, Tools, WebFetch, WebSearch};

fn tools(&self) -> Tools {
    Tools::new()
        .tool(LookUpOrder)
        .provider_tool(WebSearch::new().max(5).allow(["laravel.com"]).location(Some("Manila"), None, Some("PH")))
        .provider_tool(WebFetch::new())
}
```

| Tool | Anthropic | OpenAI | Gemini | xAI | Azure | Others |
| --- | --- | --- | --- | --- | --- | --- |
| `WebSearch` | ✓ | ✓ | ✓ | ✓ | | |
| `WebFetch` | ✓ | | ✓ | | | |
| `FileSearch::new(["store-id"])` | | ✓ | ✓ | | ✓ | |

`max` applies to Anthropic only, `allow` to Anthropic and OpenAI, and `location` to Anthropic and OpenAI. A provider without the tool fails the prompt with `Error::UnsupportedTool` before sending it.

For Claude the crate uses the `20260209` tool versions, which filter results before Claude reads them. Older models, such as Claude Haiku 4.5, don't support them. When Claude pauses a long search turn, the crate resumes it.

The pages a reply cites are in `response.citations`, each with its `url` and `title`, once per source. Streamed prompts also yield `StreamEvent::Citation` as each new source arrives.

## Structured output

Call `.structured::<T>()` on a prompt to have the reply match `T`'s JSON schema and parse it into a `T`. Doc comments become the schema's descriptions, which guide the model:

```rust
use schemars::JsonSchema;
use serde::Deserialize;

/// A product review, classified.
#[derive(Deserialize, JsonSchema)]
struct Review {
    /// From 1, the worst, to 5.
    rating: u8,
    /// Short phrases, such as "fast shipping".
    pros: Vec<String>,
}

let review = ai::agent("You classify product reviews.")
    .prompt(&text)
    .structured::<Review>()
    .await?;

println!("{} stars", review.rating);
```

The `StructuredResponse<T>` dereferences to the `T`. Its `data` field holds the `T`, and `response` holds the `AgentResponse` for the usage and model; `into_inner()` takes the `T`.

Every provider but DeepSeek takes the schema itself. DeepSeek only has a JSON mode, so the schema goes into the instructions. A reply that doesn't parse fails with `Error::InvalidStructuredOutput`.

## Embeddings

`ai::embeddings` turns texts into vectors whose closeness reflects how close the texts are in meaning. Store them in a [vector column](https://laravel.com/rust/docs/schema#vector-columns) and search with `similar_to`, for retrieval-augmented generation:

```rust
use laravel::db::{self, values};

let response = ai::embeddings(["Refunds take five business days."])
    .dimensions(1536)
    .await?;

db::table("passages")
    .insert(values! { content: "Refunds take five business days.", embedding: db::vector(response.first()) })
    .await?;

let question = ai::embeddings(["How long do refunds take?"]).dimensions(1536).await?;
let passages = db::table("passages").similar_to("embedding", question.first(), 0.3).limit(5).get::<Passage>().await?;
```

The response has one embedding per input, in order, with `tokens`, `provider`, and `model`. Inputs must not be blank.

| Variable | Default | |
| --- | --- | --- |
| `AI_EMBEDDINGS_PROVIDER` | `openai` | `openai`, `azure`, `gemini`, `mistral`, `ollama`, or `openrouter`. It uses that provider's key and URL. |
| `AI_EMBEDDINGS_MODEL` | The provider's | `text-embedding-3-small` (OpenAI, Azure), `gemini-embedding-001`, `mistral-embed`, `nomic-embed-text` (Ollama), or `google/gemini-embedding-001` (OpenRouter). Azure needs your embeddings deployment's name. |
| `AI_EMBEDDINGS_DIMENSIONS` | The model's | How long each vector is. Mistral's models have a fixed size and ignore it. |

A single request may also choose with `.provider(..)`, `.model(..)`, `.dimensions(..)`, and `.timeout(..)`. Other providers fail with `Error::UnsupportedEmbeddings`.

`Ai::fake()` makes embeddings without a provider: by default a unit vector derived from each text, so equal texts get equal vectors. Pass `embed_using(|text| ..)` to choose them, such as to make two texts similar, and assert with `assert_embedded(|embedded| ..)`, `embedded()`, and `assert_nothing_embedded()`.

## Files

`ai::files` stores files with the provider, so a large document is uploaded once and then attached to prompts, or added to a [vector store](#vector-stores), by its id:

```rust
use ai::{Document, Image, Provider};

let stored = ai::files::put(Document::from_path("manuals/router.pdf")).await?;
let photo = Image::from_storage("photos/router.jpg").put().provider(Provider::Gemini).await?;

let response = ai::agent("You answer questions about the router.")
    .prompt("How do I reset it?")
    .attachments([stored.document()])
    .await?;

let file = ai::files::get(&stored.id).await?;
ai::files::delete(&stored.id).await?;
```

`put` takes any [attachment](#attachments): a path, a storage disk, a URL (fetched, then uploaded), bytes, a string with `Document::from_string`, or an upload with `Attachment::from_upload`. Name it with `.named("..")`; a nameless document is named after its type, such as `document.pdf`. A file given by id with `Document::from_id` is already stored, so `put` returns it as it is. `Attachment::put()` does the same as `ai::files::put`.

A `StoredFile` has the provider's `id`, its `mime_type` when known, and the `provider`. `stored.document()` and `stored.image()` attach it to a prompt, the same as `Document::from_id(&stored.id)`.

| Provider | Upload | Get and delete | Ids |
| --- | --- | --- | --- |
| OpenAI | `POST /files`, multipart, with the `user_data` purpose | `/files/{id}` | `file-…` |
| Anthropic | `POST /files`, multipart | `/files/{id}` | `file_…` |
| Gemini | Resumable upload to `/upload/v1beta/files` | `/files/{id}` | `files/…` |

`AI_PROVIDER` picks the provider, unless a request chooses with `.provider(..)`. Other providers fail with `Error::UnsupportedFiles`. OpenAI keeps no file type, so `get` judges OpenAI's by the file's name.

## Vector stores

`ai::stores` creates the collections of files that the [`FileSearch`](#provider-tools) tool searches, for retrieval-augmented generation. A store's `id` is what `FileSearch` takes:

```rust
use ai::{Document, FileSearch, Tools};
use std::time::Duration;

let store = ai::stores::create("Knowledge Base")
    .description("Product manuals.")
    .expires_when_idle_for(Duration::from_secs(30 * 24 * 60 * 60))
    .await?;

let document = store
    .add(Document::from_path("manuals/router.pdf"))
    .metadata("product", "router")
    .metadata("year", 2026)
    .await?;

let tools = Tools::new().provider_tool(FileSearch::new([&store.id]).filter("product", "router"));
```

`add` uploads a file that isn't stored yet, or takes one that is, with `Document::from_id(..)` or a `StoredFile`. It returns a `StoreDocument` with the document's `id` and the `file_id` it came from; keep both, since Gemini gives the document an id of its own. Metadata narrows searches with `FileSearch::filter`.

```rust
let store = ai::stores::get("vs_123").await?;

store.file_counts;   // completed, pending, and failed
store.ready;         // whether every file is indexed; `store.refresh()` checks again

store.remove(&document).await?;               // the file stays stored
store.remove(&document).delete_file().await?; // and delete the file too
store.delete().await?;                        // or ai::stores::delete("vs_123")
```

| Provider | Stores | Ids | Notes |
| --- | --- | --- | --- |
| OpenAI | [Vector stores](https://platform.openai.com/docs/api-reference/vector-stores) | `vs_…` | A store is `ready` once its status is `completed`. |
| Gemini | [File search stores](https://ai.google.dev/api/file-search/file-search-stores) | `fileSearchStores/…` | No description or expiry. `add` imports the file and waits for the import, polling every 5 seconds for up to 5 minutes. Deleting a store or document forces it, removing its chunks. |

`AI_PROVIDER` picks the provider, unless `create`, `get`, or `delete` chooses with `.provider(..)`; a store's own methods use its provider. Other providers fail with `Error::UnsupportedStores`.

## Streaming

Call `stream()` instead of awaiting the prompt to receive the reply as it's written. The stream yields `StreamEvent`s:

| Event | |
| --- | --- |
| `TextDelta(String)` | The next piece of the reply. |
| `ToolCall(ToolCall)` | The model called a tool, which runs next. |
| `ToolResult(ToolResult)` | A tool finished. |
| `Finished(AgentResponse)` | The reply is complete. Always the last event. |

For example, this handler streams a reply to the browser as [server-sent events](https://github.com/laravel/rust-framework/blob/0.x/docs/responses.md#event-streams):

```rust
use ai::StreamEvent;
use laravel::http::sse::EventStream;
use laravel::stream::TryStreamExt;

pub async fn chat() -> laravel::Result<EventStream> {
    let mut reply = SupportAgent.prompt("Where is my order?").stream().await?;

    Ok(EventStream::channel(async move |sender| {
        while let Some(event) = reply.try_next().await? {
            if let StreamEvent::TextDelta(text) = event {
                sender.send(text).await?;
            }
        }

        Ok(())
    }))
}
```

The prompt runs in a task of its own, so the stream may outlive the agent and the request that started it. To wait for the whole reply, call `reply.response().await?`.

With [turbo-laravel-rust](https://github.com/gianargamosa/turbo-laravel-rust), you can broadcast each piece into the page with a Turbo Stream.

## Broadcasting and queueing

`.broadcast(..)` streams a reply to broadcast channels as it's written, and returns the response once it's done:

```rust
use ai::BroadcastChannel;

let response = SupportAgent
    .prompt(question)
    .broadcast([BroadcastChannel::private(format!("chats.{}", chat.id))])
    .await?;
```

Each event goes out immediately as `text_delta` (with `delta`), `tool_call`, `tool_result`, `citation`, and finally `stream_end` (with the `response`), or `error` if the reply fails. Every payload carries the same `invocation` id. Listen with Echo as for any broadcast: `.listen('.text_delta', ...)`.

To have a queue worker answer a prompt, the worker must rebuild the agent, so the agent derives serde's `Serialize` and `Deserialize`, and you register it once with `ai::queueable!`:

```rust
use ai::QueueAgent;

#[derive(Serialize, Deserialize)]
pub struct SupportAgent {
    pub customer_id: i64,
}

impl Agent for SupportAgent { /* ... */ }

ai::queueable!(SupportAgent);

SupportAgent { customer_id: 7 }
    .queue("Where is my order?")
    .remember(Conversation::resume(&conversation_id))
    .broadcast([BroadcastChannel::private("chats.1")])
    .await?;
```

Awaiting pushes an `InvokeAgent` job and returns its `JobId`; `.on_queue(..)`, `.provider(..)`, `.model(..)`, and `.attachments(..)` are also available. The reply isn't returned to you, so remember the conversation, broadcast the reply, or listen for `AgentPrompted`. A queued prompt isn't retried, since its tools may already have run. Attach stored files rather than paths on the dispatching machine.

## Middleware

Middleware wraps every prompt to an agent. It can change the prompt, log it, change the response, or answer without calling the provider:

```rust
use ai::{AgentMiddleware, AgentPrompt, AgentResponse, Middleware, Next};

pub struct Dated;

impl Middleware for Dated {
    async fn handle(&self, mut prompt: AgentPrompt, next: Next<'_>) -> laravel::Result<AgentResponse> {
        let instructions = format!("{}\n\nIt is now {}.", prompt.instructions(), laravel::now());
        prompt.set_instructions(instructions);

        next.run(prompt).await
    }
}

impl Agent for SupportAgent {
    fn middleware(&self) -> Vec<AgentMiddleware> {
        vec![Dated.into()]
    }
}
```

`AgentPrompt` exposes the agent's type, the prompt, attachments, instructions, earlier messages, provider, and model, with setters for the prompt and instructions. Middleware runs outermost first. Events, failover, and a faked `Ai` all run inside it, so they see its changes. A streamed prompt streams from inside `next.run`, so a response changed afterwards reaches only `StreamEvent::Finished`.

## Failover

An agent can name providers to try when its own is rate limited (`429`), out of credits (`402`), or overloaded (`503` or `529`). Each uses its configured model, and providers without an API key are skipped:

```rust
fn failover(&self) -> Vec<Provider> {
    vec![Provider::OpenAi, Provider::Gemini]
}
```

Only the first request of a prompt fails over. Once a tool has run, starting over on another provider would run it again, so later errors fail the prompt. Every failover dispatches `AgentFailedOver`, and `response.provider` says who answered.

## Events

Prompts dispatch events from `ai::events`, for logging, tracking usage, or auditing tool calls:

| Event | When |
| --- | --- |
| `PromptingAgent` | A prompt is about to be sent. |
| `AgentPrompted` | A prompt was answered, with the `AgentResponse`. |
| `InvokingTool`, `ToolInvoked` | A tool is about to run, and ran, with its call and result. |
| `AgentFailedOver` | A provider was unavailable, so the prompt moves to the next. |
| `StoringFile`, `FileStored`, `FileDeleted` | A file is about to be uploaded, was uploaded, or was deleted. |
| `CreatingStore`, `StoreCreated`, `StoreDeleted` | A vector store is about to be created, was created, or was deleted. |
| `AddingFileToStore`, `FileAddedToStore` | A file is about to be added, or was added, to a vector store. |
| `RemovingFileFromStore`, `FileRemovedFromStore` | A document is about to be removed, or was removed, from a vector store. |

The prompt events have the agent's type name in `agent`, and every event of one prompt, or of one file or store operation, has the same `invocation`. Listen as for any event:

```rust
use ai::events::AgentPrompted;
use laravel::event::{Event, listener};

#[listener]
pub async fn record_usage(event: Event<AgentPrompted>) {
    tracing::info!(agent = event.agent, tokens = event.response.usage.total_tokens(), "AI usage");
}
```

A listener's error fails the prompt. A faked `Ai` dispatches the prompt events too, and `event::fake()` records them in tests.

## Generators

The service provider adds commands that write a new agent, tool, or middleware into `src/agents` and declare its module, so it compiles at once:

```shell
laravel make:agent SupportAgent             # src/agents/support_agent.rs
laravel make:tool LookUpOrder               # src/agents/tools/look_up_order.rs
laravel make:agent-middleware LogPrompts    # src/agents/middleware/log_prompts.rs
```

The tool's stub derives `JsonSchema` and `Deserialize`, so your application needs `schemars` and `serde`.

## Responses

A prompt returns an `AgentResponse`:

| Field | |
| --- | --- |
| `text` | The reply. The response also displays as its text. |
| `usage` | `input_tokens` and `output_tokens`, summed over every request in the tool loop. |
| `provider`, `model` | Who answered. |
| `finish_reason` | `Stop`, `Length` (cut off at the token limit), `Refusal`, or `Other` with the provider's reason. |
| `tool_calls`, `tool_results` | Every tool call the model made, and its result. |
| `citations` | The sources the reply cites, from [provider tools](#provider-tools). |
| `conversation` | The id of a [remembered conversation](#remembered-conversations). |

Check `finish_reason` before trusting a reply in full. A `Length` reply is cut short, and a `Refusal` may be empty or explain why the model declined.

## Errors

Every function returns `laravel::Result`. Returned from a handler, an error is reported and becomes a `500`. To handle one yourself, downcast it to `ai::Error`:

```rust
match SupportAgent.prompt(question).await {
    Ok(response) => Ok(response.text),
    Err(error) => match error.downcast_ref::<ai::Error>() {
        Some(ai::Error::Api { status: Some(429), .. }) => Ok("We're busy. Try again in a minute.".into()),
        _ => Err(error),
    },
}
```

| Variant | When |
| --- | --- |
| `MissingKey` | The provider's API key isn't set. |
| `UnknownProvider` | `AI_PROVIDER` names a provider the crate doesn't support. |
| `Api` | The provider returned an error. It carries the HTTP status, or `None` for an error partway through a stream, and the provider's kind and message. |
| `UnexpectedResponse` | The provider's response couldn't be read. |
| `UnsupportedAttachment`, `UnsupportedTool` | The provider can't read the attachment, or run the provider tool. |
| `UnknownConversation` | A remembered prompt names a conversation the store doesn't have. |
| `UnqueueableAgent` | A queued agent wasn't registered with `ai::queueable!`. |
| `InvalidStructuredOutput` | A structured prompt's reply doesn't match its type. |
| `UnsupportedEmbeddings` | The embeddings provider doesn't make embeddings. |
| `UnsupportedFiles`, `UnsupportedStores` | The provider doesn't store [files](#files), or has no [vector stores](#vector-stores). |
| `InvalidEmbeddingsInput` | An input to `ai::embeddings` is blank. |
| `TooManySteps` | The model was still calling tools after `max_steps()` requests. |
| `NoFakeResponse` | A faked `Ai` ran out of replies. |

## Testing

Swap in `Ai::fake()` and queue the replies. Prompts take them in order and never reach a provider, so tests need no API keys:

```rust
use ai::Ai;
use laravel::testing::prelude::*;

#[laravel::test]
async fn support_answers_questions(app: Application) {
    let ai = app.swap(Ai::fake().respond("It shipped on Monday."));

    app.post("/support")
        .form([("question", "Where is my order?")])
        .await
        .assert_ok()
        .assert_see("It shipped on Monday.");

    ai.assert_prompted(|prompt| prompt.is::<SupportAgent>() && prompt.prompt.contains("order"));
}
```

| Method | |
| --- | --- |
| `respond(text)` | Queue a reply. |
| `respond_using(\|prompt\| ..)` | Reply with a closure once the queue is empty. Otherwise a prompt that finds the queue empty fails with `NoFakeResponse`. |
| `prompts()` | Every prompt received, as `Prompted` values: the agent's type, instructions, messages, prompt, provider, model, and tool names. |
| `assert_prompted(\|prompt\| ..)` | At least one prompt matches. |
| `assert_not_prompted(\|prompt\| ..)` | No prompt matches. |
| `assert_prompted_count(n)` | Exactly `n` prompts. |
| `assert_nothing_prompted()` | No prompts. |
| `embed_using(\|text\| ..)`, `assert_embedded(\|embedded\| ..)`, `embedded()`, `assert_nothing_embedded()` | [Embeddings](#embeddings). |
| `assert_file_stored(\|file\| ..)`, `assert_file_not_stored(\|file\| ..)`, `assert_nothing_stored()`, `stored_files()` | [Files](#files) uploaded, as `Upload`s with `name`, `mime_type`, `contents`, `text()`, and `provider`. |
| `assert_file_deleted(id)`, `assert_file_not_deleted(id)`, `assert_no_files_deleted()` | Files deleted. |
| `assert_store_created(name)`, `assert_store_not_created(name)`, `assert_no_stores_created()`, `created_stores()` | [Vector stores](#vector-stores) created. |
| `assert_store_deleted(id)`, `assert_store_not_deleted(id)`, `assert_no_stores_deleted()` | Vector stores deleted. |
| `assert_added(store_id, file_id)`, `assert_not_added(..)`, `added_files()` | Files added to a store. |
| `assert_removed(store_id, document_id)`, `assert_not_removed(..)` | Documents removed from a store. |

The fake stores files and stores without a provider too. A stored file's id is `ai::files::fake_id(name)`, from its name or else its contents, and a created store's is `ai::stores::fake_id(name)`. A file added to a store keeps its id as the document's:

```rust
let ai = app.swap(Ai::fake());

let store = ai::stores::create("Knowledge Base").await?;
store.add(Document::from_string("Hello!", "text/plain").named("hello.txt")).await?;

ai.assert_store_created("Knowledge Base");
ai.assert_added(&store.id, &ai::files::fake_id("hello.txt"));
ai.assert_file_stored(|file| file.text() == "Hello!");
```

Streamed prompts work with the fake too. They yield the reply as a single `TextDelta`, then `Finished`. The fake doesn't run tools.

To test how your code handles a provider's real responses, fake the HTTP client instead with `client::fake()`. This crate's own tests work that way.

## Running the tests

```shell
cargo test
cargo test --features database
cargo clippy --all-targets -- -D warnings
```

The `database` tests use SQLite in the system's temporary folder.

The tests fake every provider's HTTP API, so they need no API keys or network.

## License

MIT. See [LICENSE.md](LICENSE.md). This crate ports the design of [laravel/ai](https://github.com/laravel/ai) to Rust. laravel/ai is also MIT-licensed, copyright Taylor Otwell.
