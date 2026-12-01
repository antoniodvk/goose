use super::{canonicalize_or_original, SkillDirectory};
use crate::config::paths::Paths;
use oi_kit_agent::skills::SkillNaming;
use std::path::{Path, PathBuf};

/// The chat-only skill folders when `GOOSE_CHAT_SKILLS_ONLY` is set (the App server sets it for the
/// normal chat process only); `None` leaves the regular discovery untouched.
pub(super) fn skill_dirs(
    home: Option<&Path>,
    working_dir: Option<&Path>,
) -> Option<Vec<SkillDirectory>> {
    let value = std::env::var("GOOSE_CHAT_SKILLS_ONLY").ok()?;
    chat_only_enabled(&value)
        .then(|| chat_dirs(Paths::config_dir().join("skills"), home, working_dir))
}

fn chat_only_enabled(value: &str) -> bool {
    value == "1" || value.eq_ignore_ascii_case("true")
}

fn chat_dirs(
    config_skills: PathBuf,
    home: Option<&Path>,
    working_dir: Option<&Path>,
) -> Vec<SkillDirectory> {
    let mut dirs = vec![frontmatter_dir(config_skills, true, true)];
    if let Some(home) = home {
        let synced = home.join(".claude/skills/synced");
        if let Ok(entries) = std::fs::read_dir(synced) {
            let mut accounts: Vec<_> = entries
                .flatten()
                .filter(|entry| !entry.file_name().to_string_lossy().starts_with('.'))
                .map(|entry| entry.path())
                .filter(|path| path.is_dir())
                .collect();
            accounts.sort();
            dirs.extend(
                accounts
                    .into_iter()
                    .map(|path| frontmatter_dir(path, true, false)),
            );
        }
    }
    if let Some(wd) = working_dir.filter(|wd| {
        home.is_none_or(|home| canonicalize_or_original(wd) != canonicalize_or_original(home))
    }) {
        dirs.push(frontmatter_dir(wd.join(".goose/skills"), false, true));
    }
    dirs
}

fn frontmatter_dir(path: PathBuf, is_global: bool, recursive: bool) -> SkillDirectory {
    SkillDirectory {
        path,
        is_global,
        writable: true,
        preserve_path: false,
        recursive,
        naming: SkillNaming::Frontmatter,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skills::discover_skills_in_dirs;
    use std::{collections::BTreeSet, fs};

    fn write_skill(path: &Path, name: &str) {
        fs::create_dir_all(path).unwrap();
        fs::write(
            path.join("SKILL.md"),
            format!("---\nname: {name}\ndescription: Test skill\n---\nSkill body\n"),
        )
        .unwrap();
    }

    #[test]
    fn switch_values() {
        assert!(chat_only_enabled("1") && chat_only_enabled("true") && chat_only_enabled("TRUE"));
        assert!(!chat_only_enabled("0") && !chat_only_enabled("") && !chat_only_enabled("no"));
    }

    // Pure function on purpose: no process-wide environment, other skill tests run in parallel.
    #[test]
    fn chat_dirs_exclude_developer_skills() {
        let root = tempfile::tempdir().unwrap();
        let home = root.path().join("home");
        let project = home.join("project");
        let config_skills = root.path().join("config/skills");
        write_skill(&config_skills.join("helpers/app-hilfe"), "app-hilfe");
        for (path, name) in [
            (".claude/skills/synced/konto/ablage", "ablage"),
            (".claude/skills/synced/zweites/dokumente", "dokumente"),
            (
                ".claude/skills/synced/konto/.staging/tmp",
                "account-staging",
            ),
            (".claude/skills/synced/.staging/tmp", "sync-staging"),
            (".claude/skills/synced/.hidden/tmp", "hidden-account"),
            (".claude/skills/plan-sitzung", "plan-sitzung"),
            (".agents/skills/dev", "dev"),
            (".config/agents/skills/config-dev", "config-dev"),
            (".goose/skills/home-goose", "home-goose"),
            ("project/.claude/skills/goose-native", "goose-native"),
            ("project/.agents/skills/project-dev", "project-dev"),
            ("project/.goose/skills/project-goose", "project-goose"),
        ] {
            write_skill(&home.join(path), name);
        }
        let names = |wd: &Path| -> BTreeSet<String> {
            discover_skills_in_dirs(chat_dirs(config_skills.clone(), Some(&home), Some(wd)))
                .into_iter()
                .map(|skill| skill.name)
                .collect()
        };
        let expected = |names: &[&str]| {
            names
                .iter()
                .map(|name| name.to_string())
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(
            names(&project),
            expected(&["ablage", "app-hilfe", "dokumente", "project-goose"])
        );
        assert_eq!(
            names(&home),
            expected(&["ablage", "app-hilfe", "dokumente"])
        );
    }
}
