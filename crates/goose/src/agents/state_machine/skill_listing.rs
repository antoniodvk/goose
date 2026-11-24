//! Skill listing rules of Claude Code for Goose Code (C152, C246, N1067).
//!
//! Switched on by `GOOSE_SKILL_LISTING` (JSON), which the Goose App server fills from Claude
//! Code's settings for Goose Code; the rules of a chat folder are in that folder's
//! `skill-listing.json` (`Paths::config_dir_for`) and win over the variable. Claude Code
//! (2.x, `aun`/`lun`/`oVt` in its bundle): the listing gets `window * 4 * budgetFraction`
//! characters (default 1 %, window 200,000 when unknown), each description at most
//! `maxDescChars` (default 1,536); over budget, names stay and descriptions are dropped
//! starting with the least used skill (score from `skillUsage`); bundled skills and
//! `name-only` overrides are never ranked; `off` skills are not offered at all and
//! `user-invocable-only` skills are not listed for the model. Without the variable nothing
//! changes (upstream's list). `GOOSE_NO_SKILL_LIST` leaves skills out completely.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use goose_sdk_types::custom_requests::{SourceEntry, SourceType};
use serde::Deserialize;

use crate::config::paths::Paths;
use crate::session::Session;

#[derive(Deserialize, Default, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ListingRules {
    #[serde(default)]
    overrides: HashMap<String, String>,
    #[serde(default)]
    usage: HashMap<String, f64>,
    budget_fraction: Option<f64>,
    max_desc_chars: Option<usize>,
}

// Tests give the rules to their own thread instead of setting `GOOSE_SKILL_LISTING`, which also
// switches the skill folders for every other test of the process.
#[cfg(test)]
thread_local! {
    pub(crate) static TEST_RULES: std::cell::RefCell<Option<ListingRules>> = const { std::cell::RefCell::new(None) };
}

const CLAUDE_BUDGET_FRACTION: f64 = 0.01;
const CLAUDE_CHARS_PER_TOKEN: f64 = 4.0;
const CLAUDE_FALLBACK_WINDOW: usize = 200_000;
const CLAUDE_MAX_DESC_CHARS: usize = 1536;

const SKILLS_HEADER: &str = "# Skills\n\nYou have these skills at your disposal. Load one when it can help with the task or when the user asks for it:";

/// `GOOSE_NO_SKILL_LIST` set and not empty: skills stay out of the prompt, the tool list and
/// the commands (saves the list's input tokens on every turn of runs that use no skills).
pub(crate) fn skill_list_disabled() -> bool {
    skill_list_disabled_by(std::env::var_os("GOOSE_NO_SKILL_LIST"))
}

fn skill_list_disabled_by(value: Option<std::ffi::OsString>) -> bool {
    value.is_some_and(|value| !value.is_empty())
}

impl ListingRules {
    /// `skill-listing.json` of the chat folder if there is one, else `GOOSE_SKILL_LISTING`;
    /// `None` when the variable is not set (not Goose Code) or the JSON is unusable.
    pub(crate) fn for_working_dir(working_dir: &Path) -> Option<Self> {
        #[cfg(test)]
        if let Some(rules) = TEST_RULES.with(|rules| rules.borrow().clone()) {
            return Some(rules);
        }
        Self::from_sources(
            std::env::var("GOOSE_SKILL_LISTING").ok(),
            &Paths::config_dir_for(Some(working_dir)),
        )
    }

    fn from_sources(variable: Option<String>, config_dir: &Path) -> Option<Self> {
        let mut raw = variable?;
        let file = config_dir.join("skill-listing.json");
        match std::fs::read_to_string(&file) {
            Ok(text) => raw = text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => tracing::warn!("{} unreadable: {error}", file.display()),
        }
        match serde_json::from_str(&raw) {
            Ok(rules) => Some(rules),
            Err(error) => {
                tracing::warn!(
                    "skill listing rules are not valid JSON, listing all skills: {error}"
                );
                None
            }
        }
    }

    fn mode(&self, name: &str) -> &str {
        self.overrides.get(name).map(String::as_str).unwrap_or("on")
    }

    /// `off` skills do not exist for this chat: no list entry, no `/skills`, no `load_skill`.
    pub(crate) fn is_off(&self, name: &str) -> bool {
        self.mode(name) == "off"
    }

    fn is_listed(&self, name: &str) -> bool {
        !matches!(self.mode(name), "off" | "user-invocable-only")
    }
}

/// Context window of the session's model: the size goose learned for this model, else the
/// configured limit, else Claude Code's fallback.
fn context_window(session: &Session) -> usize {
    use crate::session::{ContextWindowState, ExtensionState};
    let model = session.model_config.as_ref().map(|m| m.model_name.as_str());
    ContextWindowState::from_extension_data(&session.extension_data)
        .filter(|state| Some(state.model.as_str()) == model && state.size > 0)
        .map(|state| state.size)
        .or_else(|| session.model_config.as_ref().and_then(|m| m.context_limit))
        .unwrap_or(CLAUDE_FALLBACK_WINDOW)
}

struct ListingEntry<'a> {
    name: &'a str,
    description: &'a str,
    bundled: bool,
    name_only: bool,
}

fn listing_lines(entries: &[ListingEntry], rules: &ListingRules, window: usize) -> Vec<String> {
    let max_desc = rules.max_desc_chars.unwrap_or(CLAUDE_MAX_DESC_CHARS).max(1);
    let fraction = rules.budget_fraction.unwrap_or(CLAUDE_BUDGET_FRACTION);
    let budget = ((window as f64 * CLAUDE_CHARS_PER_TOKEN * fraction).floor() as i64).max(1);
    let name_len = |e: &ListingEntry| e.name.chars().count() as i64;
    let entry_len = |e: &ListingEntry| {
        if e.name_only {
            name_len(e) + 2
        } else {
            name_len(e) + 4 + e.description.chars().count().min(max_desc) as i64
        }
    };
    let separators = entries.len().saturating_sub(1) as i64;
    let total: i64 = entries.iter().map(entry_len).sum::<i64>() + separators;
    let mut without_description = HashSet::new();
    if total > budget {
        let fixed = |e: &ListingEntry| e.bundled || e.name_only;
        let base: i64 = entries
            .iter()
            .map(|e| {
                if fixed(e) {
                    entry_len(e)
                } else {
                    name_len(e) + 2
                }
            })
            .sum::<i64>()
            + separators;
        let mut left = budget - base;
        let score = |e: &ListingEntry| rules.usage.get(e.name).copied().unwrap_or(0.0);
        let mut ranked: Vec<&ListingEntry> = entries.iter().filter(|e| !fixed(e)).collect();
        ranked.sort_by(|a, b| score(b).total_cmp(&score(a)));
        for e in ranked {
            let extra = entry_len(e) - (name_len(e) + 2);
            if extra <= left {
                left -= extra;
            } else {
                without_description.insert(e.name);
            }
        }
    }
    entries
        .iter()
        .map(|e| {
            if e.name_only || without_description.contains(e.name) {
                format!("- {}", e.name)
            } else if e.description.chars().count() > max_desc {
                let cut: String = e.description.chars().take(max_desc - 1).collect();
                format!("- {}: {cut}\u{2026}", e.name)
            } else {
                format!("- {}: {}", e.name, e.description)
            }
        })
        .collect()
}

/// The skills section of the system prompt under Claude Code's rules. `None` when the
/// session has no rules (upstream's list applies); an empty string when no skill is left to list.
pub(crate) fn skill_instructions(session: &Session, skills: &[SourceEntry]) -> Option<String> {
    let rules = ListingRules::for_working_dir(&session.working_dir)?;
    Some(format_instructions(&rules, skills, context_window(session)))
}

fn format_instructions(rules: &ListingRules, skills: &[SourceEntry], window: usize) -> String {
    let entries: Vec<ListingEntry> = skills
        .iter()
        .filter(|s| rules.is_listed(&s.name))
        .map(|s| ListingEntry {
            name: &s.name,
            description: &s.description,
            bundled: s.source_type == SourceType::BuiltinSkill,
            name_only: rules.mode(&s.name) == "name-only",
        })
        .collect();
    if entries.is_empty() {
        return String::new();
    }
    let mut instructions = String::from(SKILLS_HEADER);
    for line in listing_lines(&entries, rules, window) {
        instructions.push('\n');
        instructions.push_str(&line);
    }
    instructions
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rules(json: &str) -> ListingRules {
        serde_json::from_str(json).unwrap()
    }

    fn skill(name: &str, description: &str, source_type: SourceType) -> SourceEntry {
        SourceEntry {
            source_type,
            name: name.to_string(),
            description: description.to_string(),
            content: String::new(),
            path: String::new(),
            global: false,
            writable: false,
            supporting_files: Vec::new(),
            properties: HashMap::new(),
        }
    }

    fn plain(name: &str, description: &str) -> SourceEntry {
        skill(name, description, SourceType::Skill)
    }

    #[test]
    fn off_and_user_invocable_only_are_not_listed_and_name_only_has_no_description() {
        let rules = rules(
            r#"{"overrides":{
                "anthropic-skills:aufgaben-vertrag":"off",
                "expo:expo-overview":"name-only",
                "apple-design-skill:apple-design-skill":"name-only",
                "slash-only":"user-invocable-only"}}"#,
        );
        let skills = vec![
            plain("anthropic-skills:aufgaben-vertrag", "Contract text"),
            plain(
                "apple-design-skill:apple-design-skill",
                "Apple HIG guidance",
            ),
            plain("expo:expo-overview", "Entry point for Expo"),
            plain("slash-only", "Only for the user"),
            plain("plain-skill", "Does things"),
        ];
        let text = format_instructions(&rules, &skills, CLAUDE_FALLBACK_WINDOW);
        let lines: Vec<&str> = text.lines().skip(3).collect();
        assert_eq!(
            lines,
            [
                "- apple-design-skill:apple-design-skill",
                "- expo:expo-overview",
                "- plain-skill: Does things",
            ]
        );
        assert!(rules.is_off("anthropic-skills:aufgaben-vertrag"));
        assert!(!rules.is_off("expo:expo-overview"));
        assert!(!rules.is_off("slash-only"));
    }

    #[test]
    fn nothing_left_to_list_gives_an_empty_text() {
        let rules = rules(r#"{"overrides":{"only":"off"}}"#);
        assert_eq!(
            format_instructions(&rules, &[plain("only", "x")], CLAUDE_FALLBACK_WINDOW),
            ""
        );
    }

    #[test]
    fn over_budget_the_least_used_skills_keep_only_their_name() {
        // window 1,000 tokens * 4 chars * 1 % = 40 characters; bundled and name-only stay fixed.
        let rules = rules(r#"{"usage":{"busy":9.0,"idle":1.0},"overrides":{"fixed":"name-only"}}"#);
        let skills = vec![
            skill("builtin", "Bundled description", SourceType::BuiltinSkill),
            plain("busy", "Used a lot"),
            plain("fixed", "Never ranked"),
            plain("idle", "Used rarely"),
        ];
        let text = format_instructions(&rules, &skills, 1_000);
        let lines: Vec<&str> = text.lines().skip(3).collect();
        assert_eq!(
            lines,
            [
                "- builtin: Bundled description",
                "- busy",
                "- fixed",
                "- idle",
            ]
        );
        // A window big enough for everything keeps all descriptions.
        let text = format_instructions(&rules, &skills, 200_000);
        assert!(text.contains("- busy: Used a lot"));
        assert!(text.contains("- idle: Used rarely"));
        assert!(text.lines().any(|line| line == "- fixed"));
        assert!(!text.contains("Never ranked"));
    }

    #[test]
    fn budget_keeps_the_description_of_the_most_used_skill_first() {
        // Window 700 gives 28 characters: the two names alone take 13, busy's description
        // 12 more (fits), idle's 13 more (does not).
        let rules = rules(r#"{"usage":{"busy":9.0,"idle":1.0}}"#);
        let skills = vec![plain("busy", "Used a lot"), plain("idle", "Used rarely")];
        let text = format_instructions(&rules, &skills, 700);
        assert!(text.contains("- busy: Used a lot"), "{text}");
        assert!(text.lines().any(|line| line == "- idle"), "{text}");
    }

    #[test]
    fn long_descriptions_are_cut_at_max_desc_chars() {
        let rules = rules(r#"{"maxDescChars":10}"#);
        let text = format_instructions(
            &rules,
            &[plain("a", "0123456789ABCDEF")],
            CLAUDE_FALLBACK_WINDOW,
        );
        assert!(text.ends_with("- a: 012345678\u{2026}"), "{text}");
    }

    #[test]
    fn folder_file_wins_over_the_variable_and_no_variable_means_no_rules() {
        let dir = tempfile::tempdir().unwrap();
        let variable = r#"{"overrides":{"x":"off"}}"#.to_string();

        // Without a file the variable applies.
        let rules = ListingRules::from_sources(Some(variable.clone()), dir.path()).unwrap();
        assert!(rules.is_off("x"));

        // The folder's file replaces it completely.
        std::fs::write(
            dir.path().join("skill-listing.json"),
            r#"{"overrides":{"y":"off"}}"#,
        )
        .unwrap();
        let rules = ListingRules::from_sources(Some(variable.clone()), dir.path()).unwrap();
        assert!(!rules.is_off("x"));
        assert!(rules.is_off("y"));

        // Not Goose Code (no variable): the file is ignored, upstream's list applies.
        assert!(ListingRules::from_sources(None, dir.path()).is_none());

        // Broken JSON: upstream's list applies.
        std::fs::write(dir.path().join("skill-listing.json"), "{nope").unwrap();
        assert!(ListingRules::from_sources(Some(variable), dir.path()).is_none());
    }

    #[test]
    fn no_skill_list_switch_needs_a_non_empty_value() {
        assert!(!skill_list_disabled_by(None));
        assert!(!skill_list_disabled_by(Some("".into())));
        assert!(skill_list_disabled_by(Some("1".into())));
    }
}
