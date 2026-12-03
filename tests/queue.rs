mod support;

use std::sync::Arc;

use ai::{
    Agent, Ai, BroadcastChannel, Conversation, ConversationStore, InvokeAgent, MemoryConversationStore, Message,
    QueueAgent,
};
use laravel::testing::prelude::*;
use laravel::{broadcast, queue};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Serialize, Deserialize)]
struct Support {
    customer: i64,
}

impl Agent for Support {
    fn instructions(&self) -> String {
        format!("You help customer {}.", self.customer)
    }
}

ai::queueable!(Support);

#[derive(Serialize)]
struct Unregistered;

impl Agent for Unregistered {
    fn instructions(&self) -> String {
        String::new()
    }
}

#[laravel::test(app = support::anthropic)]
async fn a_worker_rebuilds_the_agent_and_prompts_it(app: Application) {
    let ai = app.swap(Ai::fake().respond("It ships today."));

    Support { customer: 7 }.queue("Where is my order?").await.unwrap();

    ai.assert_prompted(|prompt| {
        prompt.is::<Support>() && prompt.instructions == "You help customer 7." && prompt.prompt == "Where is my order?"
    });
}

#[laravel::test(app = support::anthropic)]
async fn queued_prompts_carry_their_options() {
    let queue = queue::fake();

    Support { customer: 7 }
        .queue("Hi")
        .provider(ai::Provider::OpenAi)
        .model("gpt-6.2-sol")
        .remember(Conversation::resume("c1"))
        .broadcast([BroadcastChannel::private("chats.1")])
        .on_queue("ai")
        .await
        .unwrap();

    queue.assert_pushed_where::<InvokeAgent>(|job| {
        job.agent == std::any::type_name::<Support>()
            && job.state == json!({ "customer": 7 })
            && job.provider == Some(ai::Provider::OpenAi)
            && job.conversation == Some(Conversation::resume("c1"))
            && job.broadcast == [BroadcastChannel::private("chats.1")]
    });
}

#[laravel::test(app = support::anthropic)]
async fn unregistered_agents_cant_be_queued() {
    let queue = queue::fake();

    let error = Unregistered.queue("Hi").await.unwrap_err();

    assert!(matches!(support::ai_error(&error), ai::Error::UnqueueableAgent(name) if name.ends_with("Unregistered")));
    queue.assert_nothing_pushed();
}

#[laravel::test(app = support::anthropic)]
async fn replies_are_broadcast_as_theyre_written(app: Application) {
    app.swap(Ai::fake().respond("Hi there."));
    let broadcasts = broadcast::fake();

    let response = ai::agent("")
        .prompt("Hi")
        .broadcast([BroadcastChannel::private("chats.1")])
        .await
        .unwrap();

    assert_eq!(response.text, "Hi there.");
    let deltas = broadcasts.broadcast_named("text_delta");
    let ends = broadcasts.broadcast_named("stream_end");
    assert_eq!(deltas[0].channels, ["private-chats.1"]);
    assert_eq!(deltas[0].payload["delta"], "Hi there.");
    assert_eq!(ends[0].payload["response"]["text"], "Hi there.");
    assert_eq!(deltas[0].payload["invocation"], ends[0].payload["invocation"]);
}

#[laravel::test(app = support::anthropic)]
async fn a_failed_reply_broadcasts_an_error(app: Application) {
    app.swap(Ai::fake());
    let broadcasts = broadcast::fake();

    let result = ai::agent("")
        .prompt("Hi")
        .broadcast([BroadcastChannel::public("news")])
        .await;

    assert!(result.is_err());
    assert_eq!(broadcasts.broadcast_named("error")[0].channels, ["news"]);
}

#[laravel::test(app = support::anthropic)]
async fn a_worker_remembers_and_broadcasts(app: Application) {
    let store = Arc::new(MemoryConversationStore::new());
    app.swap_as::<dyn ConversationStore>(store.clone());
    app.swap(Ai::fake().respond("Noted."));
    let broadcasts = broadcast::fake();
    let id = store.create_conversation(Some(7), "Orders").await.unwrap();

    Support { customer: 7 }
        .queue("Remember order 42.")
        .remember(Conversation::resume(&id))
        .broadcast([BroadcastChannel::private("chats.1")])
        .await
        .unwrap();

    assert_eq!(
        store.messages(&id, 10).await.unwrap(),
        [Message::user("Remember order 42."), Message::assistant("Noted.")]
    );
    assert_eq!(broadcasts.broadcast_named("stream_end").len(), 1);
}
