use crate::config::Config;
use tracing::info;

/// Result of matching user speech against command patterns.
#[derive(Debug)]
pub enum MatchResult {
    /// Switch to a project (fuzzy-matched name, resolved path)
    SwitchProject { name: String },
    /// Start a new session for the active project
    NewSession,
    /// Return to lobby mode
    Lobby,
    /// List available projects
    ListProjects,
    /// Report current project
    CurrentProject,
    /// Shut down the assistant
    Shutdown,
    /// Run a shell command (from user-defined commands).
    /// `text` is the transcribed speech with the trigger pattern stripped.
    Run { command: String, response: Option<String>, text: String },
    /// No command matched - forward to Claude
    NoMatch,
}

/// Filler words to strip before matching.
const FILLER_WORDS: &[&str] = &[
    "please", "could you", "can you", "would you",
    "uh", "um", "eh", "like", "just", "vær så snill",
    "kan du", "kunne du",
];

/// Normalize text for matching: lowercase, strip filler words, collapse whitespace.
fn normalize(text: &str) -> String {
    let s = text.to_lowercase();
    let words: Vec<&str> = s.split_whitespace().collect();

    // Remove filler words/phrases by matching whole words only
    let mut result_words: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let mut matched = false;
        // Try multi-word fillers first (longest match)
        for filler in FILLER_WORDS {
            let filler_words: Vec<&str> = filler.split_whitespace().collect();
            if i + filler_words.len() <= words.len()
                && words[i..i + filler_words.len()] == filler_words[..]
            {
                i += filler_words.len();
                matched = true;
                break;
            }
        }
        if !matched {
            result_words.push(words[i]);
            i += 1;
        }
    }

    result_words.join(" ")
}

/// Simple Levenshtein distance for fuzzy matching.
#[allow(clippy::needless_range_loop)]
pub(crate) fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let (m, n) = (a.len(), b.len());
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in 0..=m { dp[i][0] = i; }
    for j in 0..=n { dp[0][j] = j; }
    for i in 1..=m {
        for j in 1..=n {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    dp[m][n]
}

/// Try to fuzzy-match a word against known project names.
/// Returns the project name if distance is within threshold.
fn fuzzy_match_project<'a>(word: &str, project_names: &'a [String]) -> Option<&'a str> {
    let word = word.to_lowercase();
    // Exact substring match first
    for name in project_names {
        let name_lower = name.to_lowercase();
        if word.contains(&name_lower) || name_lower.contains(&word) {
            return Some(name);
        }
    }
    // Levenshtein fallback - allow distance up to 30% of name length (min 2)
    let mut best: Option<(&str, usize)> = None;
    for name in project_names {
        let name_lower = name.to_lowercase();
        let dist = levenshtein(&word, &name_lower);
        let threshold = (name_lower.len() / 3).max(2);
        if dist <= threshold && best.is_none_or(|(_, d)| dist < d) {
            best = Some((name, dist));
        }
    }
    best.map(|(name, _)| name)
}

/// Match transcribed text against built-in and user-defined commands.
pub fn match_command(text: &str, config: &Config, project_names: &[String]) -> MatchResult {
    let normalized = normalize(text);
    let n = &normalized;

    // Built-in: switch project
    let switch_patterns = ["switch to", "talk to", "open", "snakk med", "bytt til"];
    for pat in &switch_patterns {
        if let Some(rest) = n.strip_prefix(pat).or_else(|| {
            // Also check if pattern appears anywhere in the string
            n.find(pat).map(|i| &n[i + pat.len()..])
        }) {
            let rest = rest.trim();
            if let Some(project) = fuzzy_match_project(rest, project_names) {
                info!(project, "Command: switch project");
                return MatchResult::SwitchProject { name: project.to_string() };
            }
        }
    }

    // Built-in: new session
    if contains_any(n, &["new session", "fresh start", "start over", "ny økt"]) {
        info!("Command: new session");
        return MatchResult::NewSession;
    }

    // Built-in: lobby
    if contains_any(n, &["go back", "exit project", "lobby", "tilbake"]) {
        info!("Command: lobby");
        return MatchResult::Lobby;
    }

    // Built-in: list projects
    if contains_any(n, &["list projects", "what projects", "which projects"]) {
        info!("Command: list projects");
        return MatchResult::ListProjects;
    }

    // Built-in: current project
    if contains_any(n, &["what project", "which project", "current project"]) {
        info!("Command: current project");
        return MatchResult::CurrentProject;
    }

    // Built-in: shutdown
    if contains_any(n, &["shut down", "go to sleep", "stop listening"]) {
        info!("Command: shutdown");
        return MatchResult::Shutdown;
    }

    // User-defined commands
    for cmd in &config.commands {
        for pattern in &cmd.patterns {
            let pattern_normalized = normalize(pattern);
            if let Some(pos) = find_whole_word(n, &pattern_normalized)
                && cmd.action == "run"
            {
                info!(action = %cmd.action, "Command: user-defined");
                if let Some(run_cmd) = &cmd.run {
                    // Extract text with the trigger pattern removed
                    let remaining = format!(
                        "{} {}",
                        &n[..pos],
                        &n[pos + pattern_normalized.len()..]
                    );
                    let remaining = remaining.trim().to_string();
                    return MatchResult::Run {
                        command: run_cmd.clone(),
                        response: cmd.response.clone(),
                        text: remaining,
                    };
                }
            }
        }
    }

    MatchResult::NoMatch
}

fn contains_any(text: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|p| text.contains(p))
}

/// Find `pattern` in `text` with whole-word matching: the char preceding the
/// match must be absent or non-alphanumeric, and same for the char following.
/// Prevents `"to"` matching inside `"tomorrow"`.
fn find_whole_word(text: &str, pattern: &str) -> Option<usize> {
    if pattern.is_empty() {
        return None;
    }
    let mut search_start = 0;
    while let Some(rel) = text[search_start..].find(pattern) {
        let pos = search_start + rel;
        let end = pos + pattern.len();
        let before_ok = text[..pos]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let after_ok = text[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if before_ok && after_ok {
            return Some(pos);
        }
        // Advance past this byte and try again. Step by char width so we keep
        // landing on UTF-8 boundaries.
        let step = text[pos..].chars().next().map(char::len_utf8).unwrap_or(1);
        search_start = pos + step;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize() {
        assert_eq!(normalize("Could you please switch to Røst"), "switch to røst");
        assert_eq!(normalize("uh um like deploy"), "deploy");
    }

    #[test]
    fn test_normalize_preserves_substrings() {
        // "um" inside "summary" should not be stripped
        assert_eq!(normalize("summary of project"), "summary of project");
        // "eh" inside "rehab" should not be stripped
        assert_eq!(normalize("unlikely rehab"), "unlikely rehab");
        // "just" as a standalone word should be stripped
        assert_eq!(normalize("just deploy it"), "deploy it");
    }

    #[test]
    fn test_levenshtein() {
        assert_eq!(levenshtein("røst", "røst"), 0);
        assert_eq!(levenshtein("roost", "røst"), 2);
        assert_eq!(levenshtein("rost", "røst"), 1);
    }

    #[test]
    fn test_fuzzy_match_project() {
        let projects = vec!["røst".to_string(), "dotfiles".to_string(), "website".to_string()];
        assert_eq!(fuzzy_match_project("røst", &projects), Some("røst"));
        assert_eq!(fuzzy_match_project("rost", &projects), Some("røst"));
        assert_eq!(fuzzy_match_project("dotfiles", &projects), Some("dotfiles"));
        assert_eq!(fuzzy_match_project("banana", &projects), None);
    }
}
