use super::{canonicalize_or_original, SkillDirectory};
use crate::config::paths::Paths;
use goose_agent::skills::SkillNaming;
use std::path::{Path, PathBuf};

pub(super) fn skill_dirs(
    home: Option<&Path>,
    working_dir: Option<&Path>,
) -> Option<Vec<SkillDirectory>> {
    let enabled = std::env::var("GOOSE_CHAT_SKILLS_ONLY")
        .is_ok_and(|value| value == "1" || value.eq_ignore_ascii_case("true"));
    if !enabled {
        return None;
    }

    let mut dirs = vec![frontmatter_dir(
        Paths::config_dir().join("skills"),
        true,
        true,
    )];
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
    Some(dirs)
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
    use crate::config::Config;
    use crate::skills::{claude_code_profile, discover_skills_in_dirs, skill_dirs_with_config};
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
    fn chat_skills_by_profile() {
        let root = tempfile::tempdir().unwrap();
        let home = root.path().join("home");
        let project = home.join("project");
        let config = Config::new(root.path().join("test.yaml"), "chat-skills-test").unwrap();
        let _guard = env_lock::lock_env([
            ("GOOSE_PATH_ROOT", root.path().to_str()),
            ("GOOSE_CHAT_SKILLS_ONLY", Some("1")),
            ("GOOSE_SKILL_LISTING", None),
        ]);
        let config_dir = Paths::config_dir();
        write_skill(&config_dir.join("skills/helpers/app-hilfe"), "app-hilfe");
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
            discover_skills_in_dirs(skill_dirs_with_config(
                claude_code_profile(),
                Some(&home),
                Some(wd),
                &config,
            ))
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

        std::env::remove_var("GOOSE_CHAT_SKILLS_ONLY");
        let regular = names(&project);
        for name in [
            "plan-sitzung",
            "goose-native",
            "dev",
            "config-dev",
            "project-dev",
            "project-goose",
            "app-hilfe",
            "ablage",
        ] {
            assert!(regular.contains(name), "missing {name}");
        }
        std::env::set_var("GOOSE_SKILL_LISTING", "{}");
        let code = names(&project);
        for name in ["plan-sitzung", "goose-native"] {
            assert!(code.contains(name), "missing {name}");
        }
        std::env::set_var("GOOSE_CHAT_SKILLS_ONLY", "1");
        assert_eq!(names(&project), code);
    }
}
