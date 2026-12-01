//! Fork (C385): remembers which `ActionRequired` messages already reached the client live.
//!
//! A provider that asks for permission inside its own stream (claude-acp, claude-code) yields the
//! request as an `ActionRequired` message. `InferenceRunner` emits it at once, so the client can
//! answer while the stream waits, and later returns the same message as an `AppendMessage` effect.
//! The session layer publishes confirmation requests only after persisting them, which is right for
//! `ToolApprovalOperation` (it never emits live) but would show a live request a second time: the
//! client then answers an already answered request and the finished turn ends as cancelled.

use std::collections::HashSet;
use std::sync::Mutex;

use oi_kit_provider_types::conversation::message::{Message, MessageContent};

#[derive(Default)]
pub(crate) struct LiveActionRequired(Mutex<HashSet<String>>);

impl LiveActionRequired {
    /// Records a message the emitter just sent, if it carries an `ActionRequired` block.
    pub(crate) fn record(&self, message: &Message) {
        let Some(id) = message.id.as_ref() else {
            return;
        };
        if message
            .content
            .iter()
            .any(|content| matches!(content, MessageContent::ActionRequired(_)))
        {
            self.0.lock().unwrap().insert(id.clone());
        }
    }

    pub(crate) fn contains(&self, message: &Message) -> bool {
        message
            .id
            .as_ref()
            .is_some_and(|id| self.0.lock().unwrap().contains(id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmcp::model::JsonObject;

    #[test]
    fn records_only_action_required_messages_with_an_id() {
        let live = LiveActionRequired::default();
        let confirmation = Message::assistant()
            .with_generated_id()
            .with_action_required("call", "Bash".to_string(), JsonObject::new(), None);
        let text = Message::assistant().with_generated_id().with_text("done");
        let without_id = Message::assistant().with_action_required(
            "call",
            "Bash".to_string(),
            JsonObject::new(),
            None,
        );

        live.record(&confirmation);
        live.record(&text);
        live.record(&without_id);

        assert!(live.contains(&confirmation));
        assert!(!live.contains(&text));
        assert!(!live.contains(&without_id));
    }
}
