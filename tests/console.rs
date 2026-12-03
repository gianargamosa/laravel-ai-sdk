mod support;

use std::fs;
use std::path::{Path, PathBuf};

use ai::AiServiceProvider;
use laravel::testing::prelude::*;

/// An application whose base path is an empty folder of its own, with a `src/lib.rs`.
fn project(name: &str) -> (Application, PathBuf) {
    let base = std::env::temp_dir().join(format!("laravel-ai-sdk-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(base.join("src")).unwrap();
    fs::write(base.join("src/lib.rs"), "//! The app.\n\npub mod app;\nmod models;\n").unwrap();

    let app = Application::configure()
        .for_testing(&base)
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create();

    (app, base)
}

fn read(base: &Path, file: &str) -> String {
    fs::read_to_string(base.join(file)).unwrap_or_else(|_| panic!("{file} wasn't written"))
}

#[laravel::test]
async fn make_agent_writes_and_declares_an_agent() {
    let (app, base) = project("agent");

    app.command("make:agent SupportAgent")
        .await
        .assert_successful()
        .assert_error_output_contains("Created src/agents/support_agent.rs.");

    assert!(read(&base, "src/agents/support_agent.rs").contains("impl Agent for SupportAgent {"));
    assert_eq!(
        read(&base, "src/lib.rs"),
        "//! The app.\n\npub mod app;\nmod models;\npub mod agents;\n"
    );
    assert_eq!(read(&base, "src/agents.rs"), "pub mod support_agent;\n");
}

#[laravel::test]
async fn make_tool_and_middleware_nest_under_agents() {
    let (app, base) = project("tool");
    fs::write(base.join("src/agents.rs"), "//! Agents.\n\npub mod support_agent;\n").unwrap();
    fs::write(base.join("src/lib.rs"), "pub mod agents;\n").unwrap();

    app.command("make:tool get_weather").await.assert_successful();
    app.command("make:tool LookUpOrder").await.assert_successful();
    app.command("make:agent-middleware LogPrompts")
        .await
        .assert_successful();

    assert!(read(&base, "src/agents/tools/get_weather.rs").contains("impl Tool for GetWeather {"));
    assert!(read(&base, "src/agents/middleware/log_prompts.rs").contains("impl Middleware for LogPrompts {"));
    assert_eq!(
        read(&base, "src/agents.rs"),
        "//! Agents.\n\npub mod support_agent;\npub mod tools;\npub mod middleware;\n"
    );
    assert_eq!(
        read(&base, "src/agents/tools.rs"),
        "pub mod get_weather;\npub mod look_up_order;\n"
    );
    assert_eq!(read(&base, "src/lib.rs"), "pub mod agents;\n");
}

#[laravel::test]
async fn existing_files_and_bad_names_are_refused() {
    let (app, _base) = project("refused");

    app.command("make:agent SupportAgent").await.assert_successful();
    app.command("make:agent SupportAgent")
        .await
        .assert_failed()
        .assert_error_output_contains("src/agents/support_agent.rs already exists.");
    app.command("make:agent 9lives")
        .await
        .assert_failed()
        .assert_error_output_contains("isn't a valid name");
}
