//! `make:agent`, `make:tool`, and `make:agent-middleware`, which write a new agent, tool, or
//! middleware into the application's `src/agents` module and declare it, so it compiles at once.

use std::fs;
use std::path::{Path, PathBuf};

use laravel::console::{Console, command};

use crate::tool::snake_case;

/// Create an AI agent in `src/agents`.
#[command("make:agent")]
async fn make_agent(
    /// The agent's name, such as `SupportAgent`.
    name: String,
    console: &mut Console,
) -> laravel::Result<u8> {
    make(console, &name, &[], |name| {
        format!(
            r#"use ai::{{Agent, Tools}};

pub struct {name};

impl Agent for {name} {{
    fn instructions(&self) -> String {{
        "You are a helpful assistant.".into()
    }}

    fn tools(&self) -> Tools {{
        Tools::new()
    }}
}}
"#
        )
    })
}

/// Create a tool for AI agents in `src/agents/tools`.
#[command("make:tool")]
async fn make_tool(
    /// The tool's name, such as `GetWeather`. The model calls it `get_weather`.
    name: String,
    console: &mut Console,
) -> laravel::Result<u8> {
    make(console, &name, &["tools"], |name| {
        format!(
            r#"use ai::Tool;
use schemars::JsonSchema;
use serde::Deserialize;

/// What the model passes to [`{name}`]. Doc comments describe each field to the model.
#[derive(Deserialize, JsonSchema)]
pub struct {name}Input {{
    /// What to look up.
    pub query: String,
}}

pub struct {name};

impl Tool for {name} {{
    type Input = {name}Input;

    fn description(&self) -> &str {{
        "What the tool does, and when the model should use it."
    }}

    async fn handle(&self, input: {name}Input) -> laravel::Result<String> {{
        Ok(format!("Nothing found for {{}}.", input.query))
    }}
}}
"#
        )
    })
}

/// Create middleware for AI agents' prompts in `src/agents/middleware`.
#[command("make:agent-middleware")]
async fn make_agent_middleware(
    /// The middleware's name, such as `LogPrompts`.
    name: String,
    console: &mut Console,
) -> laravel::Result<u8> {
    make(console, &name, &["middleware"], |name| {
        format!(
            r#"use ai::{{AgentPrompt, AgentResponse, Middleware, Next}};

pub struct {name};

impl Middleware for {name} {{
    async fn handle(&self, prompt: AgentPrompt, next: Next<'_>) -> laravel::Result<AgentResponse> {{
        next.run(prompt).await
    }}
}}
"#
        )
    })
}

/// Write `src/agents/{folders}/{name}.rs` from `stub`, and declare the modules on the way to it.
fn make(console: &mut Console, name: &str, folders: &[&str], stub: impl Fn(&str) -> String) -> laravel::Result<u8> {
    let Some(name) = type_name(name) else {
        console.error(format!(
            "`{name}` isn't a valid name. Use a Rust type name, such as `SupportAgent`."
        ));
        return Ok(1);
    };

    let src = laravel::config().app.base_path.join("src");
    let modules: Vec<String> = ["agents"]
        .iter()
        .chain(folders)
        .map(|module| module.to_string())
        .chain([snake_case(&name)])
        .collect();
    let file = src.join(modules.join("/")).with_extension("rs");
    let relative = format!("src/{}.rs", modules.join("/"));

    if file.exists() {
        console.error(format!("{relative} already exists."));
        return Ok(1);
    }

    let mut parent = root_module(&src);
    let mut directory = src.clone();
    for module in &modules {
        declare(&parent, module)?;
        parent = module_file(&directory, module);
        directory = directory.join(module);
    }

    if let Some(directory) = file.parent() {
        fs::create_dir_all(directory)?;
    }
    fs::write(&file, stub(&name))?;

    let path = modules.join("::");
    console.success(format!("Created {relative}."));
    console.line(format!("Use it as crate::{path}::{name}."));

    Ok(0)
}

/// `lib.rs`, or `main.rs` for a binary-only crate.
fn root_module(src: &Path) -> PathBuf {
    let lib = src.join("lib.rs");

    if lib.exists() { lib } else { src.join("main.rs") }
}

/// The file that holds `module`, as `{module}.rs` or `{module}/mod.rs`. A new module gets the
/// first.
fn module_file(directory: &Path, module: &str) -> PathBuf {
    let nested = directory.join(module).join("mod.rs");

    if nested.exists() {
        nested
    } else {
        directory.join(module).with_extension("rs")
    }
}

/// Add `pub mod {module};` to `file`, after its other `mod` lines, unless it's declared already.
fn declare(file: &Path, module: &str) -> laravel::Result<()> {
    let source = fs::read_to_string(file).unwrap_or_default();
    let declared = source.lines().any(|line| {
        let line = line.trim_start_matches("pub ").trim_start_matches("pub(crate) ");
        line == format!("mod {module};")
    });

    if declared {
        return Ok(());
    }

    let mut lines: Vec<&str> = source.lines().collect();
    let declaration = format!("pub mod {module};");
    let last_module = lines.iter().rposition(|line| {
        line.starts_with("mod ") || line.starts_with("pub mod ") || line.starts_with("pub(crate) mod ")
    });

    match last_module {
        Some(index) => lines.insert(index + 1, &declaration),
        None => {
            if lines.last().is_some_and(|line| !line.is_empty()) {
                lines.push("");
            }
            lines.push(&declaration);
        }
    }

    let mut source = lines.join("\n");
    source.push('\n');
    if let Some(directory) = file.parent() {
        fs::create_dir_all(directory)?;
    }
    fs::write(file, source)?;

    Ok(())
}

/// `name` as a Rust type name: `support_agent` and `supportAgent` become `SupportAgent`.
fn type_name(name: &str) -> Option<String> {
    let name: String = name
        .split(['_', '-'])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            chars.next().map_or(String::new(), |first| {
                first.to_ascii_uppercase().to_string() + chars.as_str()
            })
        })
        .collect();
    let valid = name.starts_with(|first: char| first.is_ascii_uppercase())
        && name.chars().all(|char| char.is_ascii_alphanumeric());

    valid.then_some(name)
}
