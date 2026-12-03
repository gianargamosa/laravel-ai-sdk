use laravel::db::AnyTransaction;

/// The tables laravel/ai uses, so either can read the other's conversations.
pub async fn migrate(tx: &mut AnyTransaction<'_>) -> laravel::Result<()> {
    tx.schema()
        .create("agent_conversations", |table| {
            table.string("id").length(36).primary();
            table.foreign_id("user_id").nullable();
            table.string("title");
            table.timestamps();
            table.index(["user_id", "updated_at"]);
        })
        .await?;

    tx.schema()
        .create("agent_conversation_messages", |table| {
            table.string("id").length(36).primary();
            table.string("conversation_id").length(36).index();
            table.foreign_id("user_id").nullable().index();
            table.string("agent");
            table.string("role").length(25);
            table.text("content");
            table.text("attachments");
            table.text("tool_calls");
            table.text("tool_results");
            table.text("usage");
            table.text("meta");
            table.timestamps();
            table.index(["conversation_id", "user_id", "updated_at"]);
        })
        .await
}
