mod support;

use std::sync::Arc;

use ai::{Ai, Conversation, ConversationStore, Document, MemoryConversationStore, Message, Role};
use laravel::testing::prelude::*;

fn memory(app: &Application) -> Arc<MemoryConversationStore> {
    let store = Arc::new(MemoryConversationStore::new());
    app.swap_as::<dyn ConversationStore>(store.clone());
    store
}

#[laravel::test(app = support::anthropic)]
async fn a_new_conversation_is_created_with_the_first_prompt(app: Application) {
    let store = memory(&app);
    app.swap(Ai::fake().respond("Hi Taylor."));

    let response = ai::agent("")
        .prompt("Hi, I'm Taylor.\nI build things.")
        .remember(Conversation::new().user(7))
        .await
        .unwrap();

    let id = response.conversation.unwrap();
    assert_eq!(store.titles()[&id], "Hi, I'm Taylor.");
    assert_eq!(
        store.messages(&id, 10).await.unwrap(),
        [
            Message::user("Hi, I'm Taylor.\nI build things."),
            Message::assistant("Hi Taylor.")
        ]
    );
}

#[laravel::test(app = support::anthropic)]
async fn later_prompts_carry_the_conversation(app: Application) {
    memory(&app);
    let ai = app.swap(Ai::fake().respond("Hi Taylor.").respond("You're Taylor."));
    let agent = ai::agent("");

    let first = agent
        .prompt("I'm Taylor.")
        .remember(Conversation::new().user(7))
        .await
        .unwrap();
    let id = first.conversation.unwrap();
    let second = agent
        .prompt("Who am I?")
        .remember(Conversation::resume(&id))
        .await
        .unwrap();

    assert_eq!(second.conversation.as_deref(), Some(id.as_str()));
    ai.assert_prompted(|prompt| {
        prompt.prompt == "Who am I?"
            && prompt.messages == [Message::user("I'm Taylor."), Message::assistant("Hi Taylor.")]
    });
}

#[laravel::test(app = support::anthropic)]
async fn the_latest_conversation_continues(app: Application) {
    memory(&app);
    app.swap(Ai::fake().respond("One").respond("Two").respond("Three"));
    let agent = ai::agent("");

    let mine = agent
        .prompt("First")
        .remember(Conversation::new().user(1))
        .await
        .unwrap();
    agent
        .prompt("Other")
        .remember(Conversation::new().user(2))
        .await
        .unwrap();

    let latest = Conversation::latest(1).await.unwrap();
    assert_eq!(latest.id(), mine.conversation.as_deref());
    assert_eq!(Conversation::latest(3).await.unwrap().id(), None);
}

#[laravel::test(app = support::anthropic)]
async fn only_the_latest_messages_are_sent(app: Application) {
    memory(&app);
    let ai = app.swap(Ai::fake().respond("A").respond("B").respond("C"));
    let agent = ai::agent("");

    let id = agent
        .prompt("1")
        .remember(Conversation::new())
        .await
        .unwrap()
        .conversation
        .unwrap();
    agent.prompt("2").remember(Conversation::resume(&id)).await.unwrap();
    agent
        .prompt("3")
        .remember(Conversation::resume(&id).limit(2))
        .await
        .unwrap();

    ai.assert_prompted(|prompt| {
        prompt.prompt == "3" && prompt.messages == [Message::user("2"), Message::assistant("B")]
    });
}

#[laravel::test(app = support::anthropic)]
async fn attachments_are_remembered(app: Application) {
    let store = memory(&app);
    app.swap(Ai::fake().respond("Noted."));
    let notes = Document::from_string("Buy milk", "text/plain").named("notes.txt");

    let id = ai::agent("")
        .prompt("Read this")
        .attachments([notes.clone()])
        .remember(Conversation::new())
        .await
        .unwrap()
        .conversation
        .unwrap();

    let messages = store.messages(&id, 10).await.unwrap();
    assert_eq!(messages[0].role, Role::User);
    assert_eq!(messages[0].attachments, [notes]);
}

#[laravel::test(app = support::anthropic)]
async fn an_unknown_conversation_fails(app: Application) {
    memory(&app);
    app.swap(Ai::fake().respond("Hi"));

    let error = ai::agent("")
        .prompt("Hi")
        .remember(Conversation::resume("missing"))
        .await
        .unwrap_err();

    assert!(matches!(support::ai_error(&error), ai::Error::UnknownConversation(id) if id == "missing"));
}
