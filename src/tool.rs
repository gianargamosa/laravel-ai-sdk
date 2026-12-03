use crate::ProviderTool;
use std::borrow::Cow;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;

use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// A function the model may call while answering.
///
/// The model sees the tool's [`name`](Tool::name), [`description`](Tool::description), and a JSON
/// schema generated from its `Input` type, so document the input's fields: their doc comments
/// become the schema's descriptions.
///
/// ```
/// use schemars::JsonSchema;
/// use serde::Deserialize;
///
/// /// The city to look up.
/// #[derive(Deserialize, JsonSchema)]
/// struct Forecast {
///     /// A city name, such as "Paris".
///     city: String,
/// }
///
/// struct GetWeather;
///
/// impl ai::Tool for GetWeather {
///     type Input = Forecast;
///
///     fn description(&self) -> &str {
///         "Get the current weather in a city."
///     }
///
///     async fn handle(&self, input: Forecast) -> laravel::Result<String> {
///         Ok(format!("It's sunny in {}.", input.city))
///     }
/// }
///
/// assert_eq!(ai::Tool::name(&GetWeather), "get_weather");
/// ```
///
/// When the model sends input that doesn't match the schema, or names a tool the agent doesn't
/// have, the model gets an error result and may try again. An error returned from
/// [`handle`](Tool::handle) ends the prompt with that error.
pub trait Tool: Send + Sync + 'static {
    /// The arguments the model passes, deserialized from its JSON.
    type Input: DeserializeOwned + JsonSchema + Send;

    /// The name the model calls the tool by. Defaults to the type's name in snake case, so
    /// `GetWeather` is `get_weather`.
    fn name(&self) -> Cow<'static, str> {
        Cow::Owned(snake_case(short_type_name::<Self>()))
    }

    /// What the tool does, and when the model should use it.
    fn description(&self) -> &str;

    /// Run the tool. The model reads the returned text.
    fn handle(&self, input: Self::Input) -> impl Future<Output = laravel::Result<String>> + Send;
}

/// A tool call the model made.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ToolCall {
    /// The provider's id for the call, which its result refers back to.
    pub id: String,
    pub name: String,
    /// The arguments as the model sent them.
    pub input: Value,
}

/// The outcome of a [`ToolCall`], as sent back to the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ToolResult {
    /// The id of the call this answers.
    pub id: String,
    pub name: String,
    pub output: String,
    /// Whether the call failed, because the input didn't match the schema or the tool doesn't exist.
    pub is_error: bool,
}

/// The tools an agent offers the model.
///
/// ```ignore
/// fn tools(&self) -> Tools {
///     Tools::new().tool(GetWeather).tool(LookUpOrder)
/// }
/// ```
#[derive(Clone, Default)]
pub struct Tools {
    tools: Vec<Arc<dyn ErasedTool>>,
    provider_tools: Vec<ProviderTool>,
}

impl Tools {
    pub fn new() -> Self {
        Self::default()
    }

    /// Offer one more tool.
    pub fn tool(mut self, tool: impl Tool) -> Self {
        self.tools.push(Arc::new(tool));
        self
    }

    /// Offer a tool the provider runs, such as [`WebSearch`](crate::WebSearch).
    pub fn provider_tool(mut self, tool: impl Into<ProviderTool>) -> Self {
        self.provider_tools.push(tool.into());
        self
    }

    /// How many tools there are, the provider's included.
    pub fn len(&self) -> usize {
        self.tools.len() + self.provider_tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The names of your tools, in the order they were added.
    pub fn names(&self) -> Vec<String> {
        self.tools.iter().map(|tool| tool.name()).collect()
    }

    pub fn provider_tools(&self) -> &[ProviderTool] {
        &self.provider_tools
    }

    pub(crate) fn definitions(&self) -> impl Iterator<Item = Definition> + '_ {
        self.tools.iter().map(|tool| Definition {
            name: tool.name(),
            description: tool.description().to_owned(),
            schema: tool.schema(),
        })
    }

    pub(crate) async fn call(&self, call: &ToolCall) -> laravel::Result<ToolResult> {
        let result = |output: String, is_error| ToolResult {
            id: call.id.clone(),
            name: call.name.clone(),
            output,
            is_error,
        };

        let Some(tool) = self.tools.iter().find(|tool| tool.name() == call.name) else {
            return Ok(result(format!("There is no tool named `{}`.", call.name), true));
        };

        Ok(match tool.call(call.input.clone()).await? {
            Ok(output) => result(output, false),
            Err(invalid) => result(invalid, true),
        })
    }
}

impl fmt::Debug for Tools {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Tools")
            .field("tools", &self.names())
            .field("provider_tools", &self.provider_tools)
            .finish()
    }
}

pub(crate) struct Definition {
    pub name: String,
    pub description: String,
    pub schema: Value,
}

/// [`Tool`] without its `Input` type, so tools of different types can share a list.
trait ErasedTool: Send + Sync {
    fn name(&self) -> String;
    fn description(&self) -> &str;
    fn schema(&self) -> Value;
    /// The tool's output, or `Err` with a message for the model when the input is invalid.
    fn call(&self, input: Value) -> BoxFuture<'_, laravel::Result<Result<String, String>>>;
}

impl<T: Tool> ErasedTool for T {
    fn name(&self) -> String {
        Tool::name(self).into_owned()
    }

    fn description(&self) -> &str {
        Tool::description(self)
    }

    fn schema(&self) -> Value {
        input_schema::<T::Input>()
    }

    fn call(&self, input: Value) -> BoxFuture<'_, laravel::Result<Result<String, String>>> {
        Box::pin(async move {
            match serde_json::from_value::<T::Input>(input) {
                Ok(input) => self.handle(input).await.map(Ok),
                Err(error) => Ok(Err(format!("The input doesn't match the tool's schema: {error}."))),
            }
        })
    }
}

/// The JSON schema of a tool's input, without the `$schema` and `title` keys that providers
/// don't need.
pub(crate) fn input_schema<T: JsonSchema>() -> Value {
    let mut schema = schemars::schema_for!(T).to_value();

    if let Value::Object(map) = &mut schema {
        map.remove("$schema");
        map.remove("title");
    }

    schema
}

fn short_type_name<T: ?Sized>() -> &'static str {
    let name = std::any::type_name::<T>();
    let name = name.split('<').next().unwrap_or(name);

    name.rsplit("::").next().unwrap_or(name)
}

pub(crate) fn snake_case(name: &str) -> String {
    let mut snake = String::with_capacity(name.len() + 4);

    for (index, character) in name.char_indices() {
        if character.is_uppercase() {
            let follows_lowercase = name[..index]
                .chars()
                .last()
                .is_some_and(|c| c.is_lowercase() || c.is_numeric());
            let starts_word = name[index + character.len_utf8()..]
                .chars()
                .next()
                .is_some_and(char::is_lowercase)
                && name[..index].chars().last().is_some_and(char::is_uppercase);

            if follows_lowercase || starts_word {
                snake.push('_');
            }

            snake.extend(character.to_lowercase());
        } else {
            snake.push(character);
        }
    }

    snake
}

#[cfg(test)]
mod tests {
    use super::snake_case;

    #[test]
    fn names_are_snake_case() {
        assert_eq!(snake_case("GetWeather"), "get_weather");
        assert_eq!(snake_case("Search"), "search");
        assert_eq!(snake_case("HTTPRequest"), "http_request");
        assert_eq!(snake_case("LookUpOrderV2"), "look_up_order_v2");
    }
}
