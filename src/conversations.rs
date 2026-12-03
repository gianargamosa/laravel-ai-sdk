//! Conversations the SDK keeps for you, from [`Prompt::remember`](crate::Prompt::remember).

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use async_trait::async_trait;

use crate::{AgentResponse, Message};

/// The conversation a prompt continues, and where its messages are kept:
///
/// ```no_run
/// use ai::{Agent, Conversation};
///
/// # async fn example(user_id: i64, conversation_id: Option<String>) -> laravel::Result<()> {
/// let conversation = match conversation_id {
///     Some(id) => Conversation::resume(id),
///     None => Conversation::new().user(user_id),
/// };
///
/// let response = ai::agent("You are a helpful assistant.")
///     .prompt("What did I ask you before?")
///     .remember(conversation)
///     .await?;
///
/// let id = response.conversation.expect("remembered prompts have a conversation");
/// # Ok(()) }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Conversation {
    pub(crate) id: Option<String>,
    pub(crate) user: Option<i64>,
    pub(crate) limit: Option<usize>,
}

impl Conversation {
    /// A new conversation, created when its first prompt is answered.
    pub fn new() -> Self {
        Self::default()
    }

    /// Continue the conversation with this id.
    pub fn resume(id: impl Into<String>) -> Self {
        Self {
            id: Some(id.into()),
            ..Self::default()
        }
    }

    /// Continue `user`'s most recent conversation, or start one for them.
    pub async fn latest(user: i64) -> laravel::Result<Self> {
        let store = laravel::resolve::<dyn ConversationStore>().await?;

        Ok(Self {
            id: store.latest_conversation(user).await?,
            user: Some(user),
            limit: None,
        })
    }

    /// The user the conversation belongs to.
    pub fn user(mut self, user: i64) -> Self {
        self.user = Some(user);
        self
    }

    /// Send at most this many of the latest messages with each prompt, instead of 100.
    pub fn limit(mut self, messages: usize) -> Self {
        self.limit = Some(messages);
        self
    }

    pub fn id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    /// Load the earlier messages, to send before the prompt.
    pub(crate) async fn recall(&self, store: &dyn ConversationStore) -> laravel::Result<Vec<Message>> {
        match &self.id {
            Some(id) => store.messages(id, self.limit.unwrap_or(100)).await,
            None => Ok(Vec::new()),
        }
    }

    /// Save the prompt and its response, creating the conversation if it's new, and return its id.
    pub(crate) async fn remember(
        &self,
        store: &dyn ConversationStore,
        agent: &str,
        prompt: &Message,
        response: &AgentResponse,
    ) -> laravel::Result<String> {
        let id = match &self.id {
            Some(id) => id.clone(),
            None => store.create_conversation(self.user, &title(&prompt.content)).await?,
        };

        store.store(&id, self.user, agent, prompt, response).await?;

        Ok(id)
    }
}

/// The prompt's first line, cut at a word to 100 characters at most.
fn title(prompt: &str) -> String {
    let line = prompt
        .lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("New conversation")
        .trim();

    if line.chars().count() <= 100 {
        return line.to_owned();
    }

    let cut: String = line.chars().take(100).collect();
    let cut = cut.rsplit_once(' ').map_or(cut.as_str(), |(words, _)| words);
    format!("{}…", cut.trim_end())
}

/// Where conversations are kept. With the crate's `database` feature,
/// [`AiServiceProvider`](crate::AiServiceProvider) registers `DatabaseConversationStore`.
/// Register your own with `instance_as`, or [`MemoryConversationStore`] in tests:
///
/// ```ignore
/// app.swap_as::<dyn ConversationStore>(Arc::new(MemoryConversationStore::new()));
/// ```
#[async_trait]
pub trait ConversationStore: Send + Sync {
    /// The id of `user`'s most recently updated conversation.
    async fn latest_conversation(&self, user: i64) -> laravel::Result<Option<String>>;

    /// Create a conversation and return its id.
    async fn create_conversation(&self, user: Option<i64>, title: &str) -> laravel::Result<String>;

    /// The conversation's latest `limit` messages, oldest first.
    async fn messages(&self, conversation: &str, limit: usize) -> laravel::Result<Vec<Message>>;

    /// Save a prompt and the agent's response to it.
    async fn store(
        &self,
        conversation: &str,
        user: Option<i64>,
        agent: &str,
        prompt: &Message,
        response: &AgentResponse,
    ) -> laravel::Result<()>;
}

/// Keeps conversations in memory, for tests and short-lived processes. They're lost when the
/// process ends.
#[derive(Debug, Default)]
pub struct MemoryConversationStore {
    conversations: Mutex<Vec<StoredConversation>>,
}

#[derive(Debug, Clone)]
struct StoredConversation {
    id: String,
    user: Option<i64>,
    title: String,
    messages: Vec<Message>,
}

impl MemoryConversationStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// The conversations' titles by id, for assertions.
    pub fn titles(&self) -> HashMap<String, String> {
        self.conversations()
            .iter()
            .map(|conversation| (conversation.id.clone(), conversation.title.clone()))
            .collect()
    }

    fn conversations(&self) -> std::sync::MutexGuard<'_, Vec<StoredConversation>> {
        self.conversations.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[async_trait]
impl ConversationStore for MemoryConversationStore {
    async fn latest_conversation(&self, user: i64) -> laravel::Result<Option<String>> {
        // The last one written to was touched most recently.
        Ok(self
            .conversations()
            .iter()
            .rev()
            .find(|conversation| conversation.user == Some(user))
            .map(|conversation| conversation.id.clone()))
    }

    async fn create_conversation(&self, user: Option<i64>, title: &str) -> laravel::Result<String> {
        let id = laravel::str::uuid7().to_string();

        self.conversations().push(StoredConversation {
            id: id.clone(),
            user,
            title: title.to_owned(),
            messages: Vec::new(),
        });

        Ok(id)
    }

    async fn messages(&self, conversation: &str, limit: usize) -> laravel::Result<Vec<Message>> {
        let conversations = self.conversations();
        let messages = conversations
            .iter()
            .find(|stored| stored.id == conversation)
            .map(|stored| stored.messages.as_slice())
            .unwrap_or_default();

        Ok(messages[messages.len().saturating_sub(limit)..].to_vec())
    }

    async fn store(
        &self,
        conversation: &str,
        _user: Option<i64>,
        _agent: &str,
        prompt: &Message,
        response: &AgentResponse,
    ) -> laravel::Result<()> {
        let mut conversations = self.conversations();
        let Some(index) = conversations.iter().position(|stored| stored.id == conversation) else {
            return Err(crate::Error::UnknownConversation(conversation.to_owned()).into());
        };

        let mut stored = conversations.remove(index);
        stored.messages.push(prompt.clone());
        stored.messages.push(response.message());
        conversations.push(stored);

        Ok(())
    }
}

#[cfg(feature = "database")]
pub use database::DatabaseConversationStore;

#[cfg(feature = "database")]
mod database {
    use async_trait::async_trait;
    use laravel::db::{self, col, values};
    use laravel::time::Timestamp;

    use super::ConversationStore;
    use crate::{AgentResponse, Attachment, Message, Role};

    /// Keeps conversations in the `agent_conversations` and `agent_conversation_messages` tables,
    /// laid out as laravel/ai lays them out. Run `migrate` to create them.
    #[derive(Debug, Clone, Copy, Default)]
    pub struct DatabaseConversationStore;

    #[derive(db::FromRow)]
    struct Row {
        role: String,
        content: String,
        attachments: String,
    }

    #[async_trait]
    impl ConversationStore for DatabaseConversationStore {
        async fn latest_conversation(&self, user: i64) -> laravel::Result<Option<String>> {
            db::table("agent_conversations")
                .filter(col("user_id").eq(user))
                .order_by(col("updated_at").desc())
                .order_by(col("id").desc())
                .value("id")
                .await
        }

        async fn create_conversation(&self, user: Option<i64>, title: &str) -> laravel::Result<String> {
            let id = laravel::str::uuid7().to_string();
            let now = Timestamp::now();

            db::table("agent_conversations")
                .insert(values! { id: &id, user_id: user, title: title, created_at: now, updated_at: now })
                .await?;

            Ok(id)
        }

        async fn messages(&self, conversation: &str, limit: usize) -> laravel::Result<Vec<Message>> {
            let mut rows: Vec<Row> = db::table("agent_conversation_messages")
                .select(["role", "content", "attachments"])
                .filter(col("conversation_id").eq(conversation))
                .order_by(col("created_at").desc())
                .order_by(col("id").desc())
                .limit(limit as u64)
                .get()
                .await?;
            rows.reverse();

            rows.into_iter()
                .map(|row| {
                    let attachments: Vec<Attachment> = serde_json::from_str(&row.attachments).unwrap_or_default();
                    let message = match row.role.as_str() {
                        "assistant" => Message::assistant(row.content),
                        _ => Message::user(row.content),
                    };

                    Ok(message.with_attachments(attachments))
                })
                .collect()
        }

        async fn store(
            &self,
            conversation: &str,
            user: Option<i64>,
            agent: &str,
            prompt: &Message,
            response: &AgentResponse,
        ) -> laravel::Result<()> {
            let now = Timestamp::now();
            // Both are saved in the same instant, so their ids keep them in order.
            let mut ids = [laravel::str::uuid7().to_string(), laravel::str::uuid7().to_string()];
            ids.sort();
            let [user_id, assistant_id] = ids;
            let role = |message: &Message| match message.role {
                Role::User => "user",
                Role::Assistant => "assistant",
            };

            db::table("agent_conversation_messages")
                .insert([
                    values! {
                        id: &user_id, conversation_id: conversation, user_id: user, agent: agent,
                        role: role(prompt), content: &prompt.content,
                        attachments: serde_json::to_string(&prompt.attachments)?,
                        tool_calls: "[]", tool_results: "[]", usage: "[]", meta: "[]",
                        created_at: now, updated_at: now,
                    },
                    values! {
                        id: &assistant_id, conversation_id: conversation, user_id: user, agent: agent,
                        role: "assistant", content: &response.text, attachments: "[]",
                        tool_calls: serde_json::to_string(&response.tool_calls)?,
                        tool_results: serde_json::to_string(&response.tool_results)?,
                        usage: serde_json::to_string(&response.usage)?,
                        meta: serde_json::to_string(&serde_json::json!({
                            "provider": response.provider,
                            "model": response.model,
                            "citations": response.citations,
                        }))?,
                        created_at: now, updated_at: now,
                    },
                ])
                .await?;

            db::table("agent_conversations")
                .filter(col("id").eq(conversation))
                .update(values! { updated_at: now })
                .await?;

            Ok(())
        }
    }
}
