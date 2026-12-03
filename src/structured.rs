//! Replies parsed into your own types, from [`Prompt::structured`](crate::Prompt::structured).

use std::ops::Deref;

use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::tool::input_schema;
use crate::{AgentResponse, Error};

/// A reply parsed into a `T`. It dereferences to the `T`, and keeps the [`AgentResponse`] for its
/// usage and model.
#[derive(Debug, Clone)]
pub struct StructuredResponse<T> {
    pub data: T,
    pub response: AgentResponse,
}

impl<T: DeserializeOwned> StructuredResponse<T> {
    pub(crate) fn parse(response: AgentResponse) -> laravel::Result<Self> {
        let json = unfence(&response.text);
        let data = serde_json::from_str(json).map_err(|error| Error::InvalidStructuredOutput {
            provider: response.provider,
            detail: error.to_string(),
        })?;

        Ok(Self { data, response })
    }
}

impl<T> StructuredResponse<T> {
    pub fn into_inner(self) -> T {
        self.data
    }
}

impl<T> Deref for StructuredResponse<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.data
    }
}

/// `T`'s JSON schema, with every object closed to other properties, as Anthropic and OpenAI's
/// structured outputs require.
pub(crate) fn schema<T: JsonSchema>() -> Value {
    let mut schema = input_schema::<T>();
    close_objects(&mut schema);
    schema
}

fn close_objects(schema: &mut Value) {
    match schema {
        Value::Object(map) => {
            if map.get("type") == Some(&Value::from("object")) && !map.contains_key("additionalProperties") {
                map.insert("additionalProperties".into(), Value::Bool(false));
            }
            map.values_mut().for_each(close_objects);
        }
        Value::Array(items) => items.iter_mut().for_each(close_objects),
        _ => {}
    }
}

/// The JSON inside a Markdown code fence, which models sometimes add around it anyway.
fn unfence(text: &str) -> &str {
    let text = text.trim();

    text.strip_prefix("```")
        .and_then(|fenced| fenced.strip_suffix("```"))
        .map(|fenced| fenced.trim_start_matches("json").trim())
        .unwrap_or(text)
}
