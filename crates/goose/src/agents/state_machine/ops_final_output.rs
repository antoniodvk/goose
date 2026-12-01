use std::sync::Arc;

use oi_kit_agent::final_output::FinalOutputSchemaSource;
use serde_json::Value;

use crate::agents::subagent_plain_output::answers_in_plain_text;
use crate::providers::base::Provider;
use crate::session::Session;

pub(crate) fn recipe_unsupported_message(provider_name: &str) -> String {
    format!(
        "This recipe declares a structured `response`, but provider `{provider_name}` can't \
         support it because it never receives goose's built-in `final_output` tool, so the \
         model can never satisfy this recipe. Remove the entire `response` block from the recipe \
         or run it with a different provider."
    )
}

pub(crate) struct GooseFinalOutputSchemaSource {
    provider: Arc<dyn Provider>,
}

impl GooseFinalOutputSchemaSource {
    pub(crate) fn new(provider: Arc<dyn Provider>) -> Self {
        Self { provider }
    }
}

impl FinalOutputSchemaSource<Session> for GooseFinalOutputSchemaSource {
    fn json_schema(&self, session: &Session) -> Option<Value> {
        // A helper whose provider brings its own tools answers in plain text (C407):
        // without a schema the final-output step stays out of its turn.
        if answers_in_plain_text(self.provider.as_ref(), session) {
            return None;
        }
        session
            .recipe
            .as_ref()?
            .response
            .as_ref()
            .map(|response| response.json_schema.clone())
    }
}
