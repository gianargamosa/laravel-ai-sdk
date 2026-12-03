#![allow(dead_code)]

use ai::{Agent, AiServiceProvider, StreamEvent, Tool, Tools};
use laravel::http::client::{self, FakeResponse};
use laravel::http::sse::EventStream;
use laravel::stream::TryStreamExt;
use laravel::testing::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

/// An application whose default provider is `provider`, with a key for every provider unless
/// `keys` is false.
fn create(provider: &'static str, keys: bool) -> Application {
    let key = |name: &'static str| if keys { name } else { "" };

    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([
            ("AI_PROVIDER", provider),
            ("ANTHROPIC_API_KEY", key("anthropic-key")),
            ("OPENAI_API_KEY", key("openai-key")),
            ("GEMINI_API_KEY", key("gemini-key")),
            ("DEEPSEEK_API_KEY", key("deepseek-key")),
        ])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .create()
}

/// An application with a `/chat` route that streams a reply as server-sent events.
pub fn chat() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([("AI_PROVIDER", "anthropic"), ("ANTHROPIC_API_KEY", "anthropic-key")])
        .with_providers(|providers| {
            providers.add(AiServiceProvider);
        })
        .with_routing(|routing, _| {
            routing.web(|route| {
                route.get("/chat", chat_handler);
            });
        })
        .create()
}

async fn chat_handler() -> laravel::Result<EventStream> {
    let mut reply = ai::agent("").prompt("Say hello").stream().await?;

    Ok(EventStream::channel(async move |sender| {
        while let Some(event) = reply.try_next().await? {
            if let StreamEvent::TextDelta(text) = event {
                sender.send(text).await?;
            }
        }

        Ok(())
    }))
}

pub fn anthropic() -> Application {
    create("anthropic", true)
}

pub fn openai() -> Application {
    create("openai", true)
}

pub fn gemini() -> Application {
    create("gemini", true)
}

pub fn deepseek() -> Application {
    create("deepseek", true)
}

pub fn without_keys() -> Application {
    create("anthropic", false)
}

pub fn unknown_provider() -> Application {
    create("skynet", true)
}

#[derive(Deserialize, JsonSchema)]
pub struct City {
    /// A city name.
    pub city: String,
}

pub struct GetWeather;

impl Tool for GetWeather {
    type Input = City;

    fn description(&self) -> &str {
        "Get the weather in a city."
    }

    async fn handle(&self, input: City) -> laravel::Result<String> {
        Ok(format!("Sunny in {}", input.city))
    }
}

pub struct BrokenWeather;

impl Tool for BrokenWeather {
    type Input = City;

    fn description(&self) -> &str {
        "Always fails."
    }

    async fn handle(&self, _: City) -> laravel::Result<String> {
        Err(laravel::Error::msg("the weather service is down"))
    }
}

pub struct WeatherAgent;

impl Agent for WeatherAgent {
    fn instructions(&self) -> String {
        "You report the weather.".into()
    }

    fn tools(&self) -> Tools {
        Tools::new().tool(GetWeather)
    }
}

/// The JSON schema of `City`, as providers receive it.
pub fn city_schema() -> Value {
    json!({
        "type": "object",
        "properties": { "city": { "type": "string", "description": "A city name." } },
        "required": ["city"],
    })
}

/// A server-sent events response with one `data:` line per event.
pub fn sse(events: &[Value]) -> FakeResponse {
    let body: String = events.iter().map(|event| format!("data: {event}\n\n")).collect();

    client::response()
        .header("content-type", "text/event-stream")
        .body(body)
}

/// The `ai::Error` inside a `laravel::Error`.
#[track_caller]
pub fn ai_error(error: &laravel::Error) -> &ai::Error {
    error
        .downcast_ref::<ai::Error>()
        .unwrap_or_else(|| panic!("expected an ai::Error, got: {error:?}"))
}
