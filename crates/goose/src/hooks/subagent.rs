//! Subagent identity in hook payloads (Goose App C392).
//!
//! A subagent started with `delegate` runs the hooks of its parent session. Claude Code
//! tells such hooks apart by giving them the parent's `session_id` plus `agent_id` and
//! `agent_type` (code.claude.com/docs/en/hooks, "Common input fields"). goose keeps its
//! own `session_id` and adds the parent session and the `source` the subagent was
//! delegated from, so a hook (or a translator to Claude's form) can do the same.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{HookContext, HookManager};
use crate::session::extension_data::{ExtensionData, ExtensionState};
use crate::session::{Session, SessionType};

/// The `source` a subagent session was delegated from, saved with the session so a
/// resumed subagent keeps its name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DelegateSource {
    pub source: String,
}

impl ExtensionState for DelegateSource {
    const EXTENSION_NAME: &'static str = "delegate_source";
    const VERSION: &'static str = "v0";
}

impl DelegateSource {
    /// Saves a non-empty `source` into the subagent's extension data.
    pub fn save(source: Option<&str>, extension_data: &mut ExtensionData) -> anyhow::Result<()> {
        match source.map(str::trim).filter(|source| !source.is_empty()) {
            Some(source) => Self {
                source: source.to_string(),
            }
            .to_extension_data(extension_data),
            None => Ok(()),
        }
    }
}

/// Parent session and name of the subagent a hook manager emits for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SubagentIdentity {
    parent_session_id: String,
    name: Option<String>,
}

impl SubagentIdentity {
    fn of(session: &Session) -> Option<Self> {
        if session.session_type != SessionType::SubAgent {
            return None;
        }
        let parent_session_id = session.parent_session_id.clone()?;
        Some(Self {
            parent_session_id,
            name: DelegateSource::from_extension_data(&session.extension_data)
                .map(|source| source.source),
        })
    }
}

impl HookManager {
    /// The manager for hooks fired by `session`: a subagent's hooks carry its parent
    /// session and name, a top-level session's hooks stay as they are.
    pub(crate) fn for_session(mut self, session: &Session) -> Self {
        self.subagent = SubagentIdentity::of(session).map(Arc::new);
        self
    }

    pub(super) fn stamp(&self, mut ctx: HookContext) -> HookContext {
        if let Some(identity) = &self.subagent {
            ctx.parent_session_id = Some(identity.parent_session_id.clone());
            ctx.subagent_name = identity.name.clone();
        }
        ctx
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::GooseMode;
    use crate::hooks::HookEvent;
    use crate::session::SessionManager;
    use serde_json::Value;
    use tempfile::TempDir;

    async fn sessions() -> anyhow::Result<(TempDir, SessionManager, Session)> {
        let temp_dir = TempDir::new()?;
        let manager = SessionManager::new(temp_dir.path().to_path_buf());
        let parent = manager
            .create_session(
                temp_dir.path().to_path_buf(),
                "parent".to_string(),
                SessionType::User,
                GooseMode::Auto,
            )
            .await?;
        Ok((temp_dir, manager, parent))
    }

    async fn subagent(
        manager: &SessionManager,
        parent: &Session,
        source: Option<&str>,
    ) -> anyhow::Result<Session> {
        let child = manager
            .create_session(
                parent.working_dir.clone(),
                "helper".to_string(),
                SessionType::SubAgent,
                GooseMode::Auto,
            )
            .await?;
        let mut extension_data = ExtensionData::default();
        DelegateSource::save(source, &mut extension_data)?;
        manager
            .update(&child.id)
            .parent_session_id(Some(parent.id.clone()))
            .extension_data(extension_data)
            .apply()
            .await?;
        manager.get_session(&child.id, false).await
    }

    fn payload(manager: &HookManager, session_id: &str) -> Value {
        let ctx = HookContext::new(HookEvent::PreToolUse, session_id)
            .with_tool("edit", Some(serde_json::json!({ "path": "probe.txt" })));
        serde_json::to_value(manager.stamp(ctx)).unwrap()
    }

    #[tokio::test]
    async fn a_subagents_hook_payload_names_its_parent_and_source() -> anyhow::Result<()> {
        let (_dir, manager, parent) = sessions().await?;
        let child = subagent(&manager, &parent, Some("reviewer")).await?;

        let value = payload(&HookManager::default().for_session(&child), &child.id);

        assert_eq!(value["session_id"], child.id.as_str());
        assert_eq!(value["parent_session_id"], parent.id.as_str());
        assert_eq!(value["subagent_name"], "reviewer");
        assert_eq!(value["tool_name"], "edit");
        Ok(())
    }

    #[tokio::test]
    async fn a_subagent_without_source_has_no_name() -> anyhow::Result<()> {
        let (_dir, manager, parent) = sessions().await?;
        let child = subagent(&manager, &parent, None).await?;

        let value = payload(&HookManager::default().for_session(&child), &child.id);

        assert_eq!(value["parent_session_id"], parent.id.as_str());
        assert!(value.get("subagent_name").is_none());
        Ok(())
    }

    #[tokio::test]
    async fn a_top_level_session_payload_stays_unchanged() -> anyhow::Result<()> {
        let (_dir, _manager, parent) = sessions().await?;

        let value = payload(&HookManager::default().for_session(&parent), &parent.id);

        assert_eq!(value["session_id"], parent.id.as_str());
        assert!(value.get("parent_session_id").is_none());
        assert!(value.get("subagent_name").is_none());
        Ok(())
    }
}
