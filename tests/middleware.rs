mod support;

use std::sync::{Arc, Mutex};

use ai::{Agent, AgentMiddleware, AgentPrompt, AgentResponse, Ai, Middleware, Next, StreamEvent};
use laravel::stream::TryStreamExt;
use laravel::testing::prelude::*;

/// Records the order middleware runs in.
#[derive(Clone, Default)]
struct Trace(Arc<Mutex<Vec<String>>>);

impl Trace {
    fn push(&self, entry: impl Into<String>) {
        self.0.lock().unwrap().push(entry.into());
    }

    fn entries(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

struct Named(&'static str, Trace);

impl Middleware for Named {
    async fn handle(&self, prompt: AgentPrompt, next: Next<'_>) -> laravel::Result<AgentResponse> {
        self.1.push(format!("{} before", self.0));
        let response = next.run(prompt).await;
        self.1.push(format!("{} after", self.0));
        response
    }
}

struct Shout;

impl Middleware for Shout {
    async fn handle(&self, mut prompt: AgentPrompt, next: Next<'_>) -> laravel::Result<AgentResponse> {
        prompt.set_prompt(prompt.prompt().to_uppercase());
        let mut response = next.run(prompt).await?;
        response.text.push('!');
        Ok(response)
    }
}

struct Cached;

impl Middleware for Cached {
    async fn handle(&self, prompt: AgentPrompt, next: Next<'_>) -> laravel::Result<AgentResponse> {
        if prompt.prompt() == "ping" {
            let mut response = next.run(prompt).await?;
            response.text = "pong".into();
            return Ok(response);
        }
        next.run(prompt).await
    }
}

#[laravel::test(app = support::anthropic)]
async fn middleware_runs_outermost_first(app: Application) {
    app.swap(Ai::fake().respond("Hi"));
    let trace = Trace::default();

    ai::agent("")
        .middleware(Named("outer", trace.clone()))
        .middleware(Named("inner", trace.clone()))
        .prompt("Hello")
        .await
        .unwrap();

    assert_eq!(
        trace.entries(),
        ["outer before", "inner before", "inner after", "outer after"]
    );
}

#[laravel::test(app = support::anthropic)]
async fn middleware_changes_the_prompt_and_the_response(app: Application) {
    let ai = app.swap(Ai::fake().respond("Hi"));

    let response = ai::agent("").middleware(Shout).prompt("hello").await.unwrap();

    assert_eq!(response.text, "Hi!");
    ai.assert_prompted(|prompt| prompt.prompt == "HELLO");
}

#[laravel::test(app = support::anthropic)]
async fn streamed_prompts_finish_with_the_changed_response(app: Application) {
    app.swap(Ai::fake().respond("Hi"));

    let events: Vec<StreamEvent> = ai::agent("")
        .middleware(Shout)
        .prompt("hello")
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    assert_eq!(events.first(), Some(&StreamEvent::TextDelta("Hi".into())));
    assert!(matches!(events.last(), Some(StreamEvent::Finished(response)) if response.text == "Hi!"));
}

struct Pinger;

impl Agent for Pinger {
    fn instructions(&self) -> String {
        String::new()
    }

    fn middleware(&self) -> Vec<AgentMiddleware> {
        vec![Cached.into()]
    }
}

#[laravel::test(app = support::anthropic)]
async fn agents_declare_their_middleware(app: Application) {
    let ai = app.swap(Ai::fake().respond("Hello"));

    let response = Pinger.prompt("ping").await.unwrap();

    assert_eq!(response.text, "pong");
    ai.assert_prompted(|prompt| prompt.is::<Pinger>());
}
