use std::path::Path;

use anyhow::Result;
use async_trait::async_trait;
use goose_acp_types::custom_requests::SourceEntry;
use oi_kit_agent::skills::SkillSource;

use super::skill_listing::{self, ListingRules};
use crate::session::{Session, SkillsState};

pub(crate) const NO_SKILLS_HELP: &str = "No skills installed.\n\n\
    Skills are loaded from SKILL.md files in:\n  \
    - ~/.agents/skills/ (global)\n  \
    - ~/.agents/plugins/*/skills/ (installed plugins)\n  \
    - .agents/skills/ (in current project)\n";

pub(crate) struct GooseSkillSource;

#[async_trait]
impl SkillSource<Session> for GooseSkillSource {
    fn is_enabled(&self, session: &Session) -> bool {
        SkillsState::enabled_for(session) && !skill_listing::skill_list_disabled()
    }

    async fn skills(&self, session: &Session) -> Result<Vec<SourceEntry>> {
        if !self.is_enabled(session) {
            return Ok(Vec::new());
        }
        let mut skills = crate::skills::skills_for_session(&session.working_dir)?;
        // Claude Code's `skillOverrides: off` (Goose Code): the skill does not exist for this chat.
        if let Some(rules) = ListingRules::for_working_dir(&session.working_dir) {
            skills.retain(|skill| !rules.is_off(&skill.name));
        }
        Ok(skills)
    }

    fn prompt_instructions(&self, session: &Session, skills: &[SourceEntry]) -> Option<String> {
        skill_listing::skill_instructions(session, skills)
    }

    async fn read_supporting_file(
        &self,
        skill: &SourceEntry,
        relative_path: &Path,
    ) -> Result<String> {
        let skill_dir = Path::new(&skill.path).canonicalize()?;
        let name = format!(
            "{}/{}",
            skill.name,
            relative_path.to_string_lossy().replace('\\', "/")
        );
        Ok(crate::skills::load_supporting_file(
            &skill_dir,
            relative_path,
            &name,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use goose_acp_types::custom_requests::SourceType;
    use std::collections::HashMap;

    fn skill_at(skill_dir: &Path, file: &Path) -> SourceEntry {
        SourceEntry {
            source_type: SourceType::Skill,
            name: "test-skill".to_string(),
            description: String::new(),
            content: String::new(),
            path: skill_dir.to_string_lossy().into_owned(),
            global: false,
            writable: true,
            supporting_files: vec![file.to_string_lossy().into_owned()],
            properties: HashMap::new(),
        }
    }

    #[tokio::test]
    async fn reads_nested_supporting_file() {
        let root = tempfile::tempdir().unwrap();
        let skill_dir = std::fs::canonicalize(root.path()).unwrap();
        std::fs::create_dir(skill_dir.join("nested")).unwrap();
        let file = skill_dir.join("nested/guide.md");
        std::fs::write(&file, "Nested guidance.").unwrap();

        let content = GooseSkillSource
            .read_supporting_file(&skill_at(&skill_dir, &file), Path::new("nested/guide.md"))
            .await
            .unwrap();

        assert!(content.contains("Nested guidance."));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn reads_supporting_file_under_symlinked_directory() {
        let tempdir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(tempdir.path()).unwrap();
        let references = root.join("real-skills/test-skill/references");
        std::fs::create_dir_all(&references).unwrap();
        std::fs::write(references.join("guide.md"), "Symlinked guidance.").unwrap();
        std::os::unix::fs::symlink(root.join("real-skills"), root.join("linked-skills")).unwrap();
        let linked_skill_dir = root.join("linked-skills/test-skill");

        let content = GooseSkillSource
            .read_supporting_file(
                &skill_at(
                    &linked_skill_dir,
                    &linked_skill_dir.join("references/guide.md"),
                ),
                Path::new("references/guide.md"),
            )
            .await
            .unwrap();

        assert!(content.contains("Symlinked guidance."));
    }

    fn session_with_skill(skills_enabled: Option<bool>) -> (tempfile::TempDir, Session) {
        use crate::session::ExtensionState;

        let dir = tempfile::tempdir().unwrap();
        // Both project locations: the Claude profile (`GOOSE_SKILL_LISTING`) reads only `.claude/skills`.
        for root in [".agents/skills", ".claude/skills"] {
            let skill_dir = dir.path().join(root).join("review-gate-test");
            std::fs::create_dir_all(&skill_dir).unwrap();
            std::fs::write(
                skill_dir.join("SKILL.md"),
                "---\nname: review-gate-test\ndescription: Review helper\n---\nBody\n",
            )
            .unwrap();
        }
        let mut session = Session {
            working_dir: dir.path().to_path_buf(),
            ..Session::default()
        };
        if let Some(enabled) = skills_enabled {
            SkillsState { enabled }
                .to_extension_data(&mut session.extension_data)
                .unwrap();
        }
        (dir, session)
    }

    async fn offered(session: &Session) -> (usize, usize, usize) {
        use crate::conversation::Conversation;
        use oi_kit_agent::operation::{ConversationEffect, Operation};
        use oi_kit_agent::skills::SkillOperation;
        use std::sync::Arc;

        let op = SkillOperation::new(Arc::new(GooseSkillSource));
        let conversation = Conversation::empty();
        let prompt =
            Operation::<Session, ConversationEffect>::prompt_parts(&op, session, &conversation)
                .await
                .unwrap();
        let tools = Operation::<Session, ConversationEffect>::inference_tools(&op, session)
            .await
            .unwrap();
        let commands = Operation::<Session, ConversationEffect>::commands(&op, session)
            .await
            .unwrap();
        (prompt.len(), tools.len(), commands.len())
    }

    #[tokio::test]
    async fn skills_off_session_offers_no_skills_prompt_tool_or_commands() {
        let (_dir, mut session) = session_with_skill(Some(false));

        assert!(GooseSkillSource.skills(&session).await.unwrap().is_empty());
        assert_eq!(offered(&session).await, (0, 0, 0));

        // The live toggle (`_goose/unstable/session/skills/set`) takes effect in the same chat.
        {
            use crate::session::ExtensionState;
            SkillsState { enabled: true }
                .to_extension_data(&mut session.extension_data)
                .unwrap();
        }
        let skills = GooseSkillSource.skills(&session).await.unwrap();
        assert!(skills.iter().any(|skill| skill.name == "review-gate-test"));
        let (prompt, tools, commands) = offered(&session).await;
        assert_eq!((prompt, tools), (1, 1));
        assert!(commands >= 2, "/skills plus the skill commands");
    }

    /// Project skills `names` (each described as "Description of <name>") in both locations.
    fn session_with_named_skills(names: &[&str]) -> (tempfile::TempDir, Session) {
        let dir = tempfile::tempdir().unwrap();
        for root in [".agents/skills", ".claude/skills"] {
            for name in names {
                let skill_dir = dir.path().join(root).join(name);
                std::fs::create_dir_all(&skill_dir).unwrap();
                std::fs::write(
                    skill_dir.join("SKILL.md"),
                    format!("---\nname: {name}\ndescription: Description of {name}\n---\nBody\n"),
                )
                .unwrap();
            }
        }
        let session = Session {
            working_dir: dir.path().to_path_buf(),
            ..Session::default()
        };
        (dir, session)
    }

    #[test]
    fn skill_overrides_off_and_name_only_apply_to_prompt_list_and_loading() {
        use crate::conversation::Conversation;
        use oi_kit_agent::operation::{ConversationEffect, Operation};
        use oi_kit_agent::skills::SkillOperation;
        use std::sync::Arc;

        let (_dir, session) =
            session_with_named_skills(&["hidden-skill", "short-skill", "plain-skill"]);
        // The rules apply to this thread only (no process-wide `GOOSE_SKILL_LISTING`).
        skill_listing::TEST_RULES.with(|rules| {
            *rules.borrow_mut() = serde_json::from_str(
                r#"{"overrides":{"hidden-skill":"off","short-skill":"name-only"}}"#,
            )
            .unwrap();
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();

        runtime.block_on(async {
            // `load_skill`, `/skills` and the skill commands all read `skills()`.
            let names: Vec<String> = GooseSkillSource
                .skills(&session)
                .await
                .unwrap()
                .into_iter()
                .map(|skill| skill.name)
                .collect();
            assert!(!names.contains(&"hidden-skill".to_string()), "{names:?}");
            assert!(
                names.contains(&"short-skill".to_string()),
                "name-only stays loadable"
            );
            assert!(names.contains(&"plain-skill".to_string()));

            let op = SkillOperation::new(Arc::new(GooseSkillSource));
            let prompt = Operation::<Session, ConversationEffect>::prompt_parts(
                &op,
                &session,
                &Conversation::empty(),
            )
            .await
            .unwrap();
            let text = &prompt[0].1;
            assert!(!text.contains("hidden-skill"), "{text}");
            assert!(text.contains("\n- short-skill"), "{text}");
            assert!(!text.contains("Description of short-skill"), "{text}");
            assert!(
                text.contains("- plain-skill: Description of plain-skill"),
                "{text}"
            );

            let commands = Operation::<Session, ConversationEffect>::commands(&op, &session)
                .await
                .unwrap();
            assert!(commands
                .iter()
                .all(|command| command.name != "hidden-skill"));
            assert!(commands.iter().any(|command| command.name == "short-skill"));
        });
    }

    #[tokio::test]
    async fn session_without_skills_state_keeps_skills_on() {
        let (_dir, session) = session_with_skill(None);

        assert!(GooseSkillSource.is_enabled(&session));
        let (prompt, tools, commands) = offered(&session).await;
        assert_eq!((prompt, tools), (1, 1));
        assert!(commands >= 2);
    }
}
