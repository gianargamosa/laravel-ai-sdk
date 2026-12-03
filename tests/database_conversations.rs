#![cfg(feature = "database")]

mod support;

use ai::{Ai, AiServiceProvider, Conversation, ConversationStore, DatabaseConversationStore, Message};
use laravel::db::{self, col};
use laravel::testing::prelude::*;

fn app() -> Application {
    let database = std::env::temp_dir().join("laravel-ai-sdk-conversations.sqlite");

    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([
            ("AI_PROVIDER", "anthropic"),
            ("ANTHROPIC_API_KEY", "anthropic-key"),
            ("DATABASE_URL", &format!("sqlite://{}?mode=rwc", database.display())),
        ])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .refresh_database()
        .create()
}

#[laravel::test(app = app)]
async fn conversations_are_kept_in_the_database(app: Application) {
    let ai = app.swap(Ai::fake().respond("Hi Taylor.").respond("You're Taylor."));
    let agent = ai::agent("");

    let id = agent
        .prompt("I'm Taylor.")
        .remember(Conversation::new().user(7))
        .await
        .unwrap()
        .conversation
        .unwrap();
    agent
        .prompt("Who am I?")
        .remember(Conversation::latest(7).await.unwrap())
        .await
        .unwrap();

    ai.assert_prompted(|prompt| {
        prompt.prompt == "Who am I?"
            && prompt.messages == [Message::user("I'm Taylor."), Message::assistant("Hi Taylor.")]
    });
    let title: Option<String> = db::table("agent_conversations")
        .filter(col("id").eq(&id))
        .value("title")
        .await
        .unwrap();
    assert_eq!(title.as_deref(), Some("I'm Taylor."));
    assert_eq!(
        db::table("agent_conversation_messages")
            .filter(col("conversation_id").eq(&id))
            .count()
            .await
            .unwrap(),
        4
    );
    assert_eq!(
        DatabaseConversationStore.messages(&id, 1).await.unwrap(),
        [Message::assistant("You're Taylor.")]
    );
}
