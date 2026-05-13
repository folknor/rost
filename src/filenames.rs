use std::path::Path;

use tracing::debug;

use crate::commands::levenshtein;

/// Directories to skip when scanning.
const SKIP_DIRS: &[&str] = &[
    ".git",
    ".cargo",
    ".vscode",
    ".idea",
    "target",
    "node_modules",
    "__pycache__",
    ".venv",
    "dist",
    "build",
    ".next",
];

/// Maximum directory depth to scan.
const MAX_DEPTH: usize = 4;

/// Maximum number of files to index.
const MAX_FILES: usize = 1000;

/// Natural language words that map to file extensions.
const EXTENSION_WORDS: &[(&str, &str)] = &[
    ("markdown", "md"),
    ("rust", "rs"),
    ("python", "py"),
    ("javascript", "js"),
    ("typescript", "ts"),
    ("shell", "sh"),
    ("bash", "sh"),
    ("text", "txt"),
];

/// Words that don't contribute to filename matching.
const NOISE_WORDS: &[&str] = &[
    "the", "a", "an", "this", "that", "my", "our", "its", "file", "document", "doc", "folder",
    "directory", "dir", "please", "can", "could", "would", "you", "read", "open", "edit", "look",
    "at", "check", "show", "me", "in", "from", "of", "and", "or", "with", "fil", "dokument",
    "mappe", "les", "åpne", "se", "på", "i", "fra", "og", "eller", "med",
];

/// Minimum score for scored resolution to accept a match.
/// Requires at least stem match (3) + one other signal (2) = 5.
const MIN_SCORE: u32 = 5;

struct FileEntry {
    /// Relative path: "research/foobbqplz.md"
    path: String,
    /// Stem (lowercase): "foobbqplz"
    stem: String,
    /// Extension (lowercase): "md"
    ext: String,
    /// Parent directory name (lowercase): "research"
    parent: String,
}

/// Resolves spoken filename/folder references against actual project files.
///
/// Two-pronged approach:
/// 1. **Preprocessing**: replace confident matches in the transcribed text
/// 2. **Context**: provide a file listing for Claude to resolve ambiguous cases
pub struct FilenameResolver {
    files: Vec<FileEntry>,
    dirs: Vec<String>,
}

impl FilenameResolver {
    /// Scan a project directory and build the file index.
    pub fn scan(root: &Path) -> Self {
        let mut files = Vec::new();
        let mut dirs = Vec::new();
        collect_entries(root, root, 0, &mut files, &mut dirs);

        Self { files, dirs }
    }

    /// Resolve filename references in transcribed speech.
    ///
    /// Handles patterns like:
    /// - "cargo dot toml" → `./Cargo.toml`
    /// - "cargo toml" → `./Cargo.toml`
    /// - "TODO" → `./TODO.md` (unique stem)
    /// - "foobbqplz markdown research document" → `./research/foobbqplz.md`
    pub fn resolve_in_text(&self, text: &str) -> String {
        let words: Vec<&str> = text.split_whitespace().collect();
        if words.is_empty() {
            return text.to_string();
        }

        let lower_words: Vec<String> = words.iter().map(|w| strip_punct(w)).collect();
        let mut result_words: Vec<String> = words.iter().map(|&w| w.to_string()).collect();
        let mut used = vec![false; words.len()];

        // Phase 1: "X dot Y" → exact file match
        self.resolve_dot_patterns(&lower_words, &mut result_words, &mut used);

        // Phase 2: "X Y" where X.Y is a known file
        self.resolve_adjacent_patterns(&lower_words, &mut result_words, &mut used);

        // Phase 3: Scored multi-word resolution (dir + ext + stem clues)
        self.resolve_scored(&lower_words, &mut result_words, &mut used);

        // Phase 4: Single words matching unique file stems
        self.resolve_unique_stems(&lower_words, &mut result_words, &mut used);

        // Rebuild text, skipping emptied slots
        result_words
            .iter()
            .filter(|w| !w.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Generate a compact file listing to prepend to Claude prompts.
    pub fn context_prefix(&self) -> String {
        if self.files.is_empty() && self.dirs.is_empty() {
            return String::new();
        }

        let mut entries: Vec<String> = self.dirs.iter().map(|d| format!("{d}/")).collect();
        entries.extend(self.files.iter().map(|f| f.path.clone()));
        entries.sort();

        format!("[Project files: {}]\n\n", entries.join(", "))
    }

    /// Phase 1: Match "X dot Y" patterns against known files.
    fn resolve_dot_patterns(
        &self,
        words: &[String],
        result: &mut [String],
        used: &mut [bool],
    ) {
        let len = words.len();
        for i in 0..len.saturating_sub(2) {
            if used[i] || used[i + 1] || used[i + 2] {
                continue;
            }
            if words[i + 1] != "dot" {
                continue;
            }
            let candidate = format!("{}.{}", words[i], words[i + 2]);
            if let Some(entry) = self.find_by_name(&candidate) {
                debug!(pattern = %candidate, resolved = %entry.path, "Resolved dot pattern");
                result[i] = format!("./{}", entry.path);
                result[i + 1] = String::new();
                result[i + 2] = String::new();
                used[i] = true;
                used[i + 1] = true;
                used[i + 2] = true;
            }
        }
    }

    /// Phase 2: Match "X Y" where file X.Y exists (e.g., "cargo toml").
    fn resolve_adjacent_patterns(
        &self,
        words: &[String],
        result: &mut [String],
        used: &mut [bool],
    ) {
        let len = words.len();
        for i in 0..len.saturating_sub(1) {
            if used[i] || used[i + 1] {
                continue;
            }
            // Skip noise words - "the toml" shouldn't match
            if is_noise_word(&words[i]) || is_noise_word(&words[i + 1]) {
                continue;
            }
            let candidate = format!("{}.{}", words[i], words[i + 1]);
            if let Some(entry) = self.find_by_name(&candidate) {
                debug!(pattern = %candidate, resolved = %entry.path, "Resolved adjacent pattern");
                result[i] = format!("./{}", entry.path);
                result[i + 1] = String::new();
                used[i] = true;
                used[i + 1] = true;
            }
        }
    }

    /// Phase 3: Score files against remaining clue words (dir, ext, stem).
    fn resolve_scored(
        &self,
        words: &[String],
        result: &mut [String],
        used: &mut [bool],
    ) {
        let clue_indices: Vec<usize> = (0..words.len())
            .filter(|&i| !used[i] && !is_noise_word(&words[i]) && words[i].len() >= 2)
            .collect();

        if clue_indices.is_empty() {
            return;
        }

        let ext_clue = find_extension_clue(&clue_indices, words);
        let dir_clues = self.find_dir_clues(&clue_indices, words);

        let mut best: Option<(&FileEntry, Vec<usize>, u32)> = None;

        for file in &self.files {
            let (score, indices) =
                self.score_file(file, &clue_indices, words, &ext_clue, &dir_clues);

            if score >= MIN_SCORE && best.as_ref().is_none_or(|(_, _, s)| score > *s) {
                best = Some((file, indices, score));
            }
        }

        if let Some((file, indices, score)) = best {
            debug!(
                path = %file.path,
                score,
                "Scored resolution match"
            );
            let mut first = true;
            for idx in indices {
                if first {
                    result[idx] = format!("./{}", file.path);
                    first = false;
                } else {
                    result[idx] = String::new();
                }
                used[idx] = true;
            }
        }
    }

    /// Phase 4: Match single words against unique file stems.
    fn resolve_unique_stems(
        &self,
        words: &[String],
        result: &mut [String],
        used: &mut [bool],
    ) {
        for i in 0..words.len() {
            if used[i] || is_noise_word(&words[i]) || words[i].len() < 3 {
                continue;
            }

            let matches: Vec<&FileEntry> =
                self.files.iter().filter(|f| f.stem == words[i]).collect();

            if matches.len() == 1 {
                debug!(
                    word = %words[i],
                    resolved = %matches[0].path,
                    "Resolved unique stem"
                );
                result[i] = format!("./{}", matches[0].path);
                used[i] = true;
            }
        }
    }

    /// Find a file by its full filename (case-insensitive).
    fn find_by_name(&self, name: &str) -> Option<&FileEntry> {
        let lower = name.to_lowercase();
        self.files.iter().find(|f| {
            let fname = Path::new(&f.path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");
            fname.to_lowercase() == lower
        })
    }

    /// Find which clue words match known directory names.
    fn find_dir_clues(&self, clue_indices: &[usize], words: &[String]) -> Vec<(String, usize)> {
        clue_indices
            .iter()
            .filter_map(|&i| {
                if self.dirs.contains(&words[i]) {
                    Some((words[i].clone(), i))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Score a single file against extracted clues.
    /// Returns (score, matched word indices).
    fn score_file(
        &self,
        file: &FileEntry,
        clue_indices: &[usize],
        words: &[String],
        ext_clue: &Option<(&str, usize)>,
        dir_clues: &[(String, usize)],
    ) -> (u32, Vec<usize>) {
        let mut score: u32 = 0;
        let mut matched: Vec<usize> = Vec::new();

        // Stem match (exact or fuzzy)
        for &i in clue_indices {
            if words[i] == file.stem {
                score += 3;
                matched.push(i);
            } else if words[i].len() >= 3
                && levenshtein(&words[i], &file.stem) <= (file.stem.len() / 3).max(1)
            {
                score += 2;
                matched.push(i);
            }
        }

        // Directory match
        for (dir, idx) in dir_clues {
            if *dir == file.parent {
                score += 2;
                matched.push(*idx);
            }
        }

        // Extension match
        if let Some((ext, idx)) = ext_clue
            && *ext == file.ext
        {
            score += 2;
            matched.push(*idx);
        }

        matched.sort_unstable();
        matched.dedup();
        (score, matched)
    }
}

/// Strip punctuation from edges of a word, then lowercase.
fn strip_punct(s: &str) -> String {
    s.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .to_lowercase()
}

fn is_noise_word(word: &str) -> bool {
    NOISE_WORDS.contains(&word)
}

/// Check if a word is a natural language extension name.
/// Returns the canonical extension string.
fn resolve_extension_word(word: &str) -> Option<&'static str> {
    for &(natural, ext) in EXTENSION_WORDS {
        if word == natural {
            return Some(ext);
        }
    }
    // Literal extension names (only common ones to avoid false positives)
    match word {
        "md" => Some("md"),
        "rs" => Some("rs"),
        "py" => Some("py"),
        "js" => Some("js"),
        "ts" => Some("ts"),
        "toml" => Some("toml"),
        "json" => Some("json"),
        "yaml" | "yml" => Some("yaml"),
        "html" => Some("html"),
        "css" => Some("css"),
        "sh" => Some("sh"),
        "txt" => Some("txt"),
        _ => None,
    }
}

/// Find an extension clue among the unused words.
fn find_extension_clue<'a>(
    clue_indices: &[usize],
    words: &'a [String],
) -> Option<(&'a str, usize)> {
    clue_indices
        .iter()
        .find_map(|&i| resolve_extension_word(&words[i]).map(|ext| (ext, i)))
}

fn collect_entries(
    root: &Path,
    current: &Path,
    depth: usize,
    files: &mut Vec<FileEntry>,
    dirs: &mut Vec<String>,
) {
    if depth > MAX_DEPTH || files.len() >= MAX_FILES {
        return;
    }

    let entries = match std::fs::read_dir(current) {
        Ok(e) => e,
        Err(_) => return,
    };

    let root_canon = std::fs::canonicalize(root).ok();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') || SKIP_DIRS.contains(&name.as_str()) {
            continue;
        }

        let path = entry.path();

        // Refuse symlinks (and any path whose canonical form escapes `root`).
        // Without this a symlinked dir under the project pulls arbitrary
        // file paths into the Claude context window.
        if let Ok(ft) = entry.file_type()
            && ft.is_symlink()
        {
            continue;
        }
        if let Some(root_canon) = root_canon.as_ref() {
            match std::fs::canonicalize(&path) {
                Ok(canon) if !canon.starts_with(root_canon) => continue,
                Err(_) => continue,
                _ => {}
            }
        }

        let rel = path.strip_prefix(root).unwrap_or(&path);
        let rel_str = rel.to_string_lossy().to_string();

        if path.is_dir() {
            dirs.push(name.to_lowercase());
            collect_entries(root, &path, depth + 1, files, dirs);
        } else {
            let stem = rel
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_lowercase();
            let ext = rel
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_lowercase();
            let parent = rel
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_lowercase();

            files.push(FileEntry {
                path: rel_str,
                stem,
                ext,
                parent,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// Create a temporary project structure for testing.
    fn setup_test_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("failed to create temp dir");
        let root = dir.path();

        // Create files
        fs::write(root.join("TODO.md"), "todo").expect("write");
        fs::write(root.join("README.md"), "readme").expect("write");
        fs::write(root.join("Cargo.toml"), "[package]").expect("write");
        fs::write(root.join("SPEC.md"), "spec").expect("write");
        fs::write(root.join("config.toml"), "").expect("write");

        // Create directories with files
        fs::create_dir_all(root.join("src")).expect("mkdir");
        fs::write(root.join("src/main.rs"), "fn main() {}").expect("write");
        fs::write(root.join("src/config.rs"), "").expect("write");
        fs::write(root.join("src/pipeline.rs"), "").expect("write");

        fs::create_dir_all(root.join("research")).expect("mkdir");
        fs::write(root.join("research/foobbqplz.md"), "").expect("write");
        fs::write(root.join("research/analysis.md"), "").expect("write");

        fs::create_dir_all(root.join("docs")).expect("mkdir");
        fs::write(root.join("docs/setup.md"), "").expect("write");

        dir
    }

    #[test]
    fn resolve_unique_stem() {
        let dir = setup_test_dir();
        let resolver = FilenameResolver::scan(dir.path());

        let result = resolver.resolve_in_text("please read TODO");
        assert!(result.contains("./TODO.md"), "got: {result}");
    }

    #[test]
    fn resolve_dot_pattern() {
        let dir = setup_test_dir();
        let resolver = FilenameResolver::scan(dir.path());

        let result = resolver.resolve_in_text("open cargo dot toml");
        assert!(result.contains("./Cargo.toml"), "got: {result}");
    }

    #[test]
    fn resolve_adjacent_words() {
        let dir = setup_test_dir();
        let resolver = FilenameResolver::scan(dir.path());

        let result = resolver.resolve_in_text("edit cargo toml");
        assert!(result.contains("./Cargo.toml"), "got: {result}");
    }

    #[test]
    fn resolve_with_dir_and_ext_clues() {
        let dir = setup_test_dir();
        let resolver = FilenameResolver::scan(dir.path());

        let result =
            resolver.resolve_in_text("please read the foobbqplz markdown research document");
        assert!(
            result.contains("./research/foobbqplz.md"),
            "got: {result}"
        );
    }

    #[test]
    fn no_false_positives_on_common_words() {
        let dir = setup_test_dir();
        let resolver = FilenameResolver::scan(dir.path());

        // "the" and "please" should not trigger matches
        let result = resolver.resolve_in_text("please look at the code");
        assert_eq!(result, "please look at the code");
    }

    #[test]
    fn context_prefix_lists_files() {
        let dir = setup_test_dir();
        let resolver = FilenameResolver::scan(dir.path());

        let prefix = resolver.context_prefix();
        assert!(prefix.contains("TODO.md"), "got: {prefix}");
        assert!(prefix.contains("Cargo.toml"), "got: {prefix}");
        assert!(prefix.contains("research/"), "got: {prefix}");
    }

    #[test]
    fn resolve_stem_in_subdirectory() {
        let dir = setup_test_dir();
        let resolver = FilenameResolver::scan(dir.path());

        // "setup" is a unique stem in docs/
        let result = resolver.resolve_in_text("read the setup document");
        assert!(result.contains("./docs/setup.md"), "got: {result}");
    }

    #[test]
    fn resolve_main_rs_adjacent() {
        let dir = setup_test_dir();
        let resolver = FilenameResolver::scan(dir.path());

        let result = resolver.resolve_in_text("open main rs");
        assert!(result.contains("./src/main.rs"), "got: {result}");
    }

    #[test]
    fn empty_text_unchanged() {
        let dir = setup_test_dir();
        let resolver = FilenameResolver::scan(dir.path());

        assert_eq!(resolver.resolve_in_text(""), "");
    }
}
