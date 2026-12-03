use laravel::config::{Config, Env};
use laravel::container::Registrar;
use laravel::foundation::ServiceProvider;

use crate::Ai;

/// Loads the AI configuration sections and registers the [`Ai`] service, and with the `database`
/// feature, the database conversation store and its migration.
///
/// ```ignore
/// .with_providers(|providers| {
///     providers.add(ai::AiServiceProvider);
/// })
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct AiServiceProvider;

impl ServiceProvider for AiServiceProvider {
    fn config(&self, config: &mut Config, env: &Env) {
        config.discover(env!("CARGO_CRATE_NAME"), env);
    }

    fn register(&self, app: &mut Registrar) {
        app.instance(Ai::new());
        app.discover(env!("CARGO_CRATE_NAME"));

        #[cfg(feature = "database")]
        {
            app.instance_as(
                std::sync::Arc::new(crate::DatabaseConversationStore) as std::sync::Arc<dyn crate::ConversationStore>
            );
            app.migrations().add(laravel::db::migrations!("database/migrations"));
        }
    }
}
