use std::fs;
use std::path::{Path, PathBuf};

use super::encoding::Bom;
use rmcp::model::{Annotations, CallToolResult, ContentBlock, TextContent};
use schemars::JsonSchema;
use serde::Deserialize;

const NO_MATCH_PREVIEW_LINES: usize = 20;

#[derive(Debug, Deserialize, JsonSchema)]
pub struct FileWriteParams {
    pub path: String,
    pub content: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct FileEditParams {
    pub path: String,
    pub before: String,
    pub after: String,
    /// Replace every occurrence of `before` instead of requiring a unique match.
    #[serde(default)]
    pub replace_all: bool,
}

pub struct EditTools;

fn visible_text(text: impl Into<String>) -> ContentBlock {
    ContentBlock::Text(
        TextContent::new(text).with_annotations(Annotations::default().with_priority(0.0)),
    )
}

impl EditTools {
    pub fn new() -> Self {
        Self
    }

    #[cfg(test)]
    fn file_write(&self, params: FileWriteParams) -> CallToolResult {
        self.file_write_with_cwd(params, None)
    }

    pub fn file_write_with_cwd(
        &self,
        params: FileWriteParams,
        working_dir: Option<&Path>,
    ) -> CallToolResult {
        let path = resolve_path(&params.path, working_dir);

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                if let Err(error) = fs::create_dir_all(parent) {
                    return CallToolResult::error(vec![visible_text(format!(
                        "Failed to create directory {}: {}",
                        parent.display(),
                        error
                    ))]);
                }
            }
        }

        let is_new = !path.exists();
        // An existing file keeps its encoding; a new file is UTF-8.
        let bom = Bom::detect_in_file(&path);

        match fs::write(&path, bom.encode(&params.content)) {
            Ok(()) => {
                let line_count = params.content.lines().count();
                let action = if is_new { "Created" } else { "Wrote" };
                let encoding = bom
                    .label()
                    .map(|label| format!(", {label} kept"))
                    .unwrap_or_default();
                CallToolResult::success(vec![visible_text(format!(
                    "{} {} ({} lines{})",
                    action, params.path, line_count, encoding
                ))])
            }
            Err(error) => CallToolResult::error(vec![visible_text(format!(
                "Failed to write {}: {}",
                params.path, error
            ))]),
        }
    }

    #[cfg(test)]
    fn file_edit(&self, params: FileEditParams) -> CallToolResult {
        self.file_edit_with_cwd(params, None)
    }

    pub fn file_edit_with_cwd(
        &self,
        params: FileEditParams,
        working_dir: Option<&Path>,
    ) -> CallToolResult {
        let path = resolve_path(&params.path, working_dir);

        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) => {
                return CallToolResult::error(vec![visible_text(format!(
                    "Failed to read {}: {}",
                    params.path, error
                ))]);
            }
        };
        let (bom, body) = Bom::detect(&bytes);
        let content = match bom.decode_strict(body) {
            Ok(text) => text,
            Err(reason) => {
                return CallToolResult::error(vec![visible_text(format!(
                    "Failed to read {}: {}. edit would corrupt it.",
                    params.path, reason
                ))]);
            }
        };

        let new_content =
            match string_replace(&content, &params.before, &params.after, params.replace_all) {
                Ok(c) => c,
                Err(msg) => {
                    return CallToolResult::error(vec![visible_text(msg)]);
                }
            };
        match fs::write(&path, bom.encode(&new_content)) {
            Ok(()) => {
                if params.replace_all {
                    let count = content
                        .matches(&match_text(&content, &params.before))
                        .count();
                    return CallToolResult::success(vec![visible_text(format!(
                        "Edited {} ({} replacements)",
                        params.path, count
                    ))]);
                }
                let old_lines = params.before.lines().count();
                let new_lines = params.after.lines().count();
                let before = if content.contains("\r\n") && !params.before.contains("\r\n") {
                    to_crlf(&params.before)
                } else {
                    params.before.clone()
                };
                let start_line = content
                    .find(&before)
                    .map(|pos| count_lines_before(&content, pos))
                    .unwrap_or(1);
                CallToolResult::success(vec![visible_text(format!(
                    "Edited {} ({} lines -> {} lines) at line {}",
                    params.path, old_lines, new_lines, start_line
                ))])
            }
            Err(error) => CallToolResult::error(vec![visible_text(format!(
                "Failed to write {}: {}",
                params.path, error
            ))]),
        }
    }
}

impl Default for EditTools {
    fn default() -> Self {
        Self::new()
    }
}

fn to_crlf(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\n', "\r\n")
}

/// `before` in the file's own line endings (models send LF; CRLF files are matched as CRLF).
fn match_text(content: &str, before: &str) -> String {
    if content.contains("\r\n") && !before.contains("\r\n") {
        to_crlf(before)
    } else {
        before.to_string()
    }
}

pub fn string_replace(
    content: &str,
    before: &str,
    after: &str,
    replace_all: bool,
) -> Result<String, String> {
    // Models send LF; match CRLF files (e.g. git autocrlf on Windows) in their own line endings.
    let (before, after) = if content.contains("\r\n") && !before.contains("\r\n") {
        (to_crlf(before), to_crlf(after))
    } else {
        (before.to_string(), after.to_string())
    };
    let (before, after) = (before.as_str(), after.as_str());
    let matches: Vec<_> = content.match_indices(before).collect();

    match matches.len() {
        0 => {
            let suggestion = find_similar_context(content, before);
            let mut msg = "No match found for the specified text.".to_string();
            if let Some(hint) = suggestion {
                msg.push_str(&format!("\n\nDid you mean:\n```\n{}\n```", hint));
            }
            let preview = build_file_preview(content, NO_MATCH_PREVIEW_LINES);
            msg.push_str(&format!("\n\nFile preview:\n```\n{}\n```", preview));
            Err(msg)
        }
        // A unique match, or every match with replace_all (for one match both are the same).
        n if n == 1 || replace_all => {
            if before == after {
                return Err(
                    "No change made: the replacement text is identical to the matched text."
                        .to_string(),
                );
            }
            Ok(content.replace(before, after))
        }
        n => {
            let mut msg = format!(
                "Found {} matches. Please provide more context to identify a unique match, or set replace_all to replace every occurrence:\n",
                n
            );

            for (i, (pos, _)) in matches.iter().enumerate().take(2) {
                let line_num = count_lines_before(content, *pos);
                let context = get_line_context(content, line_num, 1);
                msg.push_str(&format!(
                    "\nMatch {} (line {}):\n```\n{}\n```",
                    i + 1,
                    line_num,
                    context
                ));
            }

            if n > 2 {
                msg.push_str(&format!("\n\n...and {} more", n - 2));
            }

            Err(msg)
        }
    }
}

pub(super) fn resolve_path(path: &str, working_dir: Option<&Path>) -> PathBuf {
    let path = PathBuf::from(path);
    if path.is_absolute() {
        path
    } else {
        working_dir
            .map(Path::to_path_buf)
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("."))
            .join(path)
    }
}

fn count_lines_before(content: &str, byte_pos: usize) -> usize {
    content
        .char_indices()
        .take_while(|(i, _)| *i < byte_pos)
        .filter(|(_, c)| *c == '\n')
        .count()
        + 1
}

fn get_line_context(content: &str, target_line: usize, context: usize) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let start = target_line.saturating_sub(context + 1);
    let end = (target_line + context).min(lines.len());

    lines[start..end].join("\n")
}

fn find_similar_context(content: &str, search: &str) -> Option<String> {
    let first_line = search.lines().next()?.trim();
    if first_line.is_empty() {
        return None;
    }

    for (i, line) in content.lines().enumerate() {
        if line.contains(first_line) || first_line.contains(line.trim()) {
            return Some(get_line_context(content, i + 1, 2));
        }
    }

    None
}

fn build_file_preview(content: &str, max_lines: usize) -> String {
    if content.is_empty() {
        return "(file is empty)".to_string();
    }

    let lines: Vec<&str> = content.lines().collect();
    let preview_end = lines.len().min(max_lines);
    let mut preview = lines[..preview_end]
        .iter()
        .enumerate()
        .map(|(index, line)| format!("{:>4}: {}", index + 1, line))
        .collect::<Vec<_>>()
        .join("\n");

    if lines.len() > preview_end {
        preview.push_str(&format!("\n... ({} more lines)", lines.len() - preview_end));
    }

    preview
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmcp::model::ContentBlock;
    use std::fs;
    use tempfile::TempDir;

    fn setup() -> TempDir {
        tempfile::tempdir().unwrap()
    }

    fn extract_text(result: &CallToolResult) -> &str {
        match &result.content[0] {
            ContentBlock::Text(text) => &text.text,
            _ => panic!("expected text"),
        }
    }

    #[test]
    fn test_file_write_new() {
        let dir = setup();
        let path = dir.path().join("new_file.txt");
        let tools = EditTools::new();

        let result = tools.file_write(FileWriteParams {
            path: path.to_string_lossy().to_string(),
            content: "Hello, world!\nLine 2".to_string(),
        });

        assert!(!result.is_error.unwrap_or(false));
        assert!(path.exists());
        assert_eq!(fs::read_to_string(&path).unwrap(), "Hello, world!\nLine 2");
    }

    #[test]
    fn test_file_write_overwrite() {
        let dir = setup();
        let path = dir.path().join("existing.txt");
        fs::write(&path, "old content").unwrap();
        let tools = EditTools::new();

        let result = tools.file_write(FileWriteParams {
            path: path.to_string_lossy().to_string(),
            content: "new content".to_string(),
        });

        assert!(!result.is_error.unwrap_or(false));
        assert_eq!(fs::read_to_string(&path).unwrap(), "new content");
    }

    #[test]
    fn test_file_write_creates_dirs() {
        let dir = setup();
        let path = dir.path().join("a/b/c/file.txt");
        let tools = EditTools::new();

        let result = tools.file_write(FileWriteParams {
            path: path.to_string_lossy().to_string(),
            content: "nested".to_string(),
        });

        assert!(!result.is_error.unwrap_or(false));
        assert!(path.exists());
    }

    #[test]
    fn test_file_edit_single_match() {
        let dir = setup();
        let path = dir.path().join("edit.txt");
        fs::write(&path, "fn foo() {\n    println!(\"hello\");\n}").unwrap();
        let tools = EditTools::new();

        let result = tools.file_edit(FileEditParams {
            path: path.to_string_lossy().to_string(),
            before: "println!(\"hello\");".to_string(),
            after: "println!(\"world\");".to_string(),
            replace_all: false,
        });

        assert!(!result.is_error.unwrap_or(false));
        assert!(extract_text(&result).ends_with("(1 lines -> 1 lines) at line 2"));
        let content = fs::read_to_string(&path).unwrap();
        assert!(content.contains("println!(\"world\");"));
        assert!(!content.contains("println!(\"hello\");"));
    }

    #[test]
    fn test_file_edit_multiline_in_crlf_file() {
        let dir = setup();
        let path = dir.path().join("edit.txt");
        fs::write(&path, "a\r\nb\r\nc\r\n").unwrap();
        let tools = EditTools::new();

        let result = tools.file_edit(FileEditParams {
            path: path.to_string_lossy().to_string(),
            before: "a\nb".to_string(),
            after: "x\ny".to_string(),
            replace_all: false,
        });

        assert!(!result.is_error.unwrap_or(false));
        assert_eq!(fs::read_to_string(&path).unwrap(), "x\r\ny\r\nc\r\n");
    }

    #[test]
    fn test_file_edit_no_match() {
        let dir = setup();
        let path = dir.path().join("edit.txt");
        fs::write(&path, "some content").unwrap();
        let tools = EditTools::new();

        let result = tools.file_edit(FileEditParams {
            path: path.to_string_lossy().to_string(),
            before: "nonexistent".to_string(),
            after: "replacement".to_string(),
            replace_all: false,
        });

        assert!(result.is_error.unwrap_or(false));
        let text = extract_text(&result);
        assert!(text.contains("No match found"));
        assert!(text.contains("File preview:"));
        assert!(text.contains("some content"));
    }

    #[test]
    fn test_file_edit_multiple_matches() {
        let dir = setup();
        let path = dir.path().join("edit.txt");
        fs::write(&path, "foo\nbar\nfoo\nbaz").unwrap();
        let tools = EditTools::new();

        let result = tools.file_edit(FileEditParams {
            path: path.to_string_lossy().to_string(),
            before: "foo".to_string(),
            after: "qux".to_string(),
            replace_all: false,
        });

        assert!(result.is_error.unwrap_or(false));
        assert_eq!(fs::read_to_string(&path).unwrap(), "foo\nbar\nfoo\nbaz");
    }

    #[test]
    fn test_file_edit_replace_all() {
        let dir = setup();
        let path = dir.path().join("edit.txt");
        fs::write(&path, "foo\nbar\nfoo\nbaz").unwrap();
        let tools = EditTools::new();

        let result = tools.file_edit(FileEditParams {
            path: path.to_string_lossy().to_string(),
            before: "foo".to_string(),
            after: "qux".to_string(),
            replace_all: true,
        });

        assert!(!result.is_error.unwrap_or(false));
        assert!(extract_text(&result).ends_with("(2 replacements)"));
        assert_eq!(fs::read_to_string(&path).unwrap(), "qux\nbar\nqux\nbaz");
    }

    #[test]
    fn test_file_edit_replace_all_crlf() {
        let dir = setup();
        let path = dir.path().join("edit.txt");
        fs::write(&path, "a\r\nb\r\na\r\nb\r\n").unwrap();
        let tools = EditTools::new();

        let result = tools.file_edit(FileEditParams {
            path: path.to_string_lossy().to_string(),
            before: "a\nb".to_string(),
            after: "x".to_string(),
            replace_all: true,
        });

        assert!(!result.is_error.unwrap_or(false));
        assert_eq!(fs::read_to_string(&path).unwrap(), "x\r\nx\r\n");
    }

    #[test]
    fn test_file_edit_replace_all_no_match() {
        let dir = setup();
        let path = dir.path().join("edit.txt");
        fs::write(&path, "some content").unwrap();
        let tools = EditTools::new();

        let result = tools.file_edit(FileEditParams {
            path: path.to_string_lossy().to_string(),
            before: "nonexistent".to_string(),
            after: "x".to_string(),
            replace_all: true,
        });

        assert!(result.is_error.unwrap_or(false));
        assert_eq!(fs::read_to_string(&path).unwrap(), "some content");
    }

    #[test]
    fn test_file_edit_delete() {
        let dir = setup();
        let path = dir.path().join("edit.txt");
        fs::write(&path, "keep\ndelete me\nkeep").unwrap();
        let tools = EditTools::new();

        let result = tools.file_edit(FileEditParams {
            path: path.to_string_lossy().to_string(),
            before: "\ndelete me".to_string(),
            after: "".to_string(),
            replace_all: false,
        });

        assert!(!result.is_error.unwrap_or(false));
        assert_eq!(fs::read_to_string(&path).unwrap(), "keep\nkeep");
    }

    #[test]
    fn test_file_write_resolves_relative_paths_from_working_dir() {
        let dir = setup();
        let tools = EditTools::new();

        let result = tools.file_write_with_cwd(
            FileWriteParams {
                path: "relative.txt".to_string(),
                content: "relative write".to_string(),
            },
            Some(dir.path()),
        );

        assert!(!result.is_error.unwrap_or(false));
        assert_eq!(
            fs::read_to_string(dir.path().join("relative.txt")).unwrap(),
            "relative write"
        );
    }

    #[test]
    fn test_file_edit_identical_before_after_is_error() {
        let dir = setup();
        let path = dir.path().join("edit.txt");
        let original = "hello world\n";
        fs::write(&path, original).unwrap();
        let tools = EditTools::new();

        let result = tools.file_edit(FileEditParams {
            path: path.to_string_lossy().to_string(),
            before: "hello".to_string(),
            after: "hello".to_string(),
            replace_all: false,
        });

        assert!(
            result.is_error.unwrap_or(false),
            "expected an error for a no-op edit, got: {}",
            extract_text(&result)
        );
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            original,
            "a no-op edit must not rewrite the file"
        );
    }

    #[test]
    fn test_string_replace_identical_before_after_is_error() {
        // The no-op guard lives in the shared replacement path so that both
        // the developer `edit` tool and the ACP `edit` override reject it.
        let result = string_replace("hello world\n", "hello", "hello", false);
        assert!(
            result.is_err(),
            "expected an error for a no-op replacement, got: {result:?}"
        );
        let result = string_replace("hello hello\n", "hello", "hello", true);
        assert!(
            result.is_err(),
            "expected an error for a no-op replace_all, got: {result:?}"
        );
    }

    #[test]
    fn test_string_replace_normal_edit_still_succeeds() {
        let result = string_replace("hello world\n", "hello", "goodbye", false);
        assert_eq!(result, Ok("goodbye world\n".to_string()));
    }

    #[test]
    fn test_file_edit_resolves_relative_paths_from_working_dir() {
        let dir = setup();
        fs::write(dir.path().join("relative-edit.txt"), "before").unwrap();
        let tools = EditTools::new();

        let result = tools.file_edit_with_cwd(
            FileEditParams {
                path: "relative-edit.txt".to_string(),
                before: "before".to_string(),
                after: "after".to_string(),
                replace_all: false,
            },
            Some(dir.path()),
        );

        assert!(!result.is_error.unwrap_or(false));
        assert_eq!(
            fs::read_to_string(dir.path().join("relative-edit.txt")).unwrap(),
            "after"
        );
    }

    fn edit_params(path: &std::path::Path, before: &str, after: &str, all: bool) -> FileEditParams {
        FileEditParams {
            path: path.to_string_lossy().to_string(),
            before: before.to_string(),
            after: after.to_string(),
            replace_all: all,
        }
    }

    #[test]
    fn test_file_edit_keeps_utf16_encoding() {
        let dir = setup();
        let tools = EditTools::new();
        for bom in [Bom::Utf16Le, Bom::Utf16Be] {
            let path = dir.path().join(format!("{bom:?}.txt"));
            fs::write(&path, bom.encode("grün\r\nzwei\r\ndrei\r\n")).unwrap();

            let result = tools.file_edit(edit_params(&path, "grün\nzwei", "blau\n😀", false));

            assert!(
                !result.is_error.unwrap_or(false),
                "{}",
                extract_text(&result)
            );
            assert!(extract_text(&result).ends_with("(2 lines -> 2 lines) at line 1"));
            assert_eq!(
                fs::read(&path).unwrap(),
                bom.encode("blau\r\n😀\r\ndrei\r\n"),
                "{bom:?}"
            );
        }
    }

    #[test]
    fn test_file_edit_replace_all_in_utf16() {
        let dir = setup();
        let path = dir.path().join("all.txt");
        fs::write(&path, Bom::Utf16Le.encode("foo\nbar\nfoo\n")).unwrap();

        let result = EditTools::new().file_edit(edit_params(&path, "foo", "qux", true));

        assert!(extract_text(&result).ends_with("(2 replacements)"));
        assert_eq!(
            fs::read(&path).unwrap(),
            Bom::Utf16Le.encode("qux\nbar\nqux\n")
        );
    }

    #[test]
    fn test_file_edit_keeps_utf8_bom() {
        let dir = setup();
        let path = dir.path().join("bom.txt");
        fs::write(&path, Bom::Utf8.encode("alpha\nbeta")).unwrap();

        let result = EditTools::new().file_edit(edit_params(&path, "alpha", "gamma", false));

        assert!(!result.is_error.unwrap_or(false));
        assert_eq!(fs::read(&path).unwrap(), Bom::Utf8.encode("gamma\nbeta"));
    }

    #[test]
    fn test_file_edit_refuses_files_it_cannot_decode_exactly() {
        let dir = setup();
        let tools = EditTools::new();
        let latin = dir.path().join("latin.txt");
        fs::write(&latin, b"caf\xE9 a").unwrap();
        let odd = dir.path().join("odd.txt");
        let odd_bytes = [0xFF, 0xFE, b'a', 0, b'b'];
        fs::write(&odd, odd_bytes).unwrap();

        for path in [&latin, &odd] {
            let before = fs::read(path).unwrap();
            let result = tools.file_edit(edit_params(path, "a", "b", false));
            assert!(result.is_error.unwrap_or(false));
            assert!(extract_text(&result).contains("would corrupt it"));
            assert_eq!(fs::read(path).unwrap(), before);
        }
    }

    #[test]
    fn test_file_write_keeps_existing_encoding() {
        let dir = setup();
        let tools = EditTools::new();
        for bom in [Bom::Utf16Le, Bom::Utf16Be, Bom::Utf8] {
            let path = dir.path().join(format!("{bom:?}.txt"));
            fs::write(&path, bom.encode("old")).unwrap();

            let result = tools.file_write(FileWriteParams {
                path: path.to_string_lossy().to_string(),
                content: "neu ü\nzwei".to_string(),
            });

            assert!(!result.is_error.unwrap_or(false));
            assert!(extract_text(&result).contains(&format!("{} kept", bom.label().unwrap())));
            assert_eq!(
                fs::read(&path).unwrap(),
                bom.encode("neu ü\nzwei"),
                "{bom:?}"
            );
        }
    }

    #[test]
    fn test_file_write_new_and_plain_files_stay_utf8_without_mark() {
        let dir = setup();
        let tools = EditTools::new();
        let existing = dir.path().join("plain.txt");
        fs::write(&existing, "old").unwrap();
        let fresh = dir.path().join("fresh.txt");

        for path in [&existing, &fresh] {
            let result = tools.file_write(FileWriteParams {
                path: path.to_string_lossy().to_string(),
                content: "ü".to_string(),
            });
            assert!(!extract_text(&result).contains("kept"));
            assert_eq!(fs::read(path).unwrap(), "ü".as_bytes());
        }
    }
}
