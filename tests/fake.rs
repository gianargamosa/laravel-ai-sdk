mod support;

use std::panic::{AssertUnwindSafe, catch_unwind};

use ai::{Agent, Ai, AnonymousAgent, FinishReason, Message, Provider, StreamEvent};
use laravel::http::client;
use laravel::stream::TryStreamExt;
use laravel::testing::prelude::*;
use support::{WeatherAgent, ai_error};

#[laravel::test(app = support::anthropic)]
async fn replies_in_order_and_records_each_prompt(app: Application) {
    let http = client::fake();
    let ai = app.swap(Ai::fake().respond("Sunny.").respond("Hello!"));

    let first = WeatherAgent.prompt("Weather in Paris?").await.unwrap();
    let second = ai::agent("Be brief.")
        .messages([Message::user("Hi")])
        .prompt("Again")
        .provider(Provider::OpenAi)
        .model("gpt-6-luna")
        .await
        .unwrap();

    assert_eq!(first.text, "Sunny.");
    assert_eq!(first.provider, Provider::Anthropic);
    assert_eq!(first.model, "claude-opus-5-5");
    assert_eq!(first.finish_reason, FinishReason::Stop);
    assert_eq!(second.text, "Hello!");
    assert_eq!(second.provider, Provider::OpenAi);

    let prompts = ai.prompts();
    assert_eq!(prompts.len(), 2);
    assert!(prompts[0].is::<WeatherAgent>());
    assert_eq!(prompts[0].instructions, "You report the weather.");
    assert_eq!(prompts[0].tools, ["get_weather"]);
    assert!(prompts[1].is::<AnonymousAgent>());
    assert_eq!(prompts[1].messages, [Message::user("Hi")]);
    assert_eq!(prompts[1].model, "gpt-6-luna");

    ai.assert_prompted(|prompt| prompt.is::<WeatherAgent>() && prompt.prompt.contains("Paris"));
    ai.assert_not_prompted(|prompt| prompt.prompt == "Weather in Rome?");
    ai.assert_prompted_count(2);
    http.assert_nothing_sent();
}

#[laravel::test(app = support::anthropic)]
async fn falls_back_to_a_responder(app: Application) {
    let ai = app.swap(
        Ai::fake()
            .respond("Queued.")
            .respond_using(|prompt| format!("You said: {}", prompt.prompt)),
    );
    ai.assert_nothing_prompted();

    assert_eq!(ai::agent("").prompt("one").await.unwrap().text, "Queued.");
    assert_eq!(ai::agent("").prompt("two").await.unwrap().text, "You said: two");
    assert_eq!(ai::agent("").prompt("three").await.unwrap().text, "You said: three");
}

#[laravel::test(app = support::anthropic)]
async fn fails_when_no_reply_is_left(app: Application) {
    let ai = app.swap(Ai::fake().respond("Only one."));

    ai::agent("").prompt("first").await.unwrap();
    let error = ai::agent("").prompt("second").await.unwrap_err();

    assert!(matches!(ai_error(&error), ai::Error::NoFakeResponse(prompt) if prompt == "second"));
    ai.assert_prompted_count(2);
}

#[laravel::test(app = support::anthropic)]
async fn streams_fake_replies(app: Application) {
    let ai = app.swap(Ai::fake().respond("Streamed."));

    let events: Vec<StreamEvent> = ai::agent("")
        .prompt("Hi")
        .stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();

    assert_eq!(events[0], StreamEvent::TextDelta("Streamed.".into()));
    assert!(matches!(&events[1], StreamEvent::Finished(response) if response.text == "Streamed."));
    ai.assert_prompted(|prompt| prompt.prompt == "Hi");
}

#[laravel::test(app = support::without_keys)]
async fn fakes_need_no_api_keys(app: Application) {
    app.swap(Ai::fake().respond("Fine."));

    assert_eq!(ai::agent("").prompt("Hi").await.unwrap().text, "Fine.");
}

#[laravel::test(app = support::anthropic)]
async fn failed_assertions_panic(app: Application) {
    let ai = app.swap(Ai::fake().respond("Hi."));
    ai::agent("").prompt("Hello").await.unwrap();

    let panics = |assertion: &dyn Fn()| catch_unwind(AssertUnwindSafe(assertion)).is_err();

    assert!(panics(&|| ai.assert_prompted(|prompt| prompt.prompt == "Goodbye")));
    assert!(panics(&|| ai.assert_not_prompted(|prompt| prompt.prompt == "Hello")));
    assert!(panics(&|| ai.assert_prompted_count(3)));
    assert!(panics(&|| ai.assert_nothing_prompted()));
}

#[test]
fn the_live_service_has_no_fake() {
    let ai = Ai::new();

    assert!(!ai.is_fake());
    assert!(Ai::fake().is_fake());
    assert!(catch_unwind(|| Ai::new().prompts()).is_err());
    assert!(catch_unwind(|| Ai::new().respond("Hi")).is_err());
    assert_eq!(format!("{ai:?}"), "Ai { fake: false }");
    assert_eq!(
        format!("{:?}", Ai::fake().respond("Hi")),
        "Ai { queued_responses: 1, prompts: 0 }"
    );
}
