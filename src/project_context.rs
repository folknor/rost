use std::path::Path;

use tracing::debug;

use crate::filenames::FilenameResolver;

/// Detectable package manager / toolchain.
#[derive(Debug)]
struct Toolchain {
    /// Display name: "pnpm", "cargo", "uv"
    name: &'static str,
    /// Category: "node", "rust", "python", "go", etc.
    category: &'static str,
}

/// Lock file → toolchain mapping, checked in priority order.
/// First match per category wins (e.g., pnpm-lock.yaml before package-lock.json).
const LOCKFILE_TOOLCHAINS: &[(&str, Toolchain)] = &[
    (
        "pnpm-lock.yaml",
        Toolchain {
            name: "pnpm",
            category: "node",
        },
    ),
    (
        "yarn.lock",
        Toolchain {
            name: "yarn",
            category: "node",
        },
    ),
    (
        "bun.lockb",
        Toolchain {
            name: "bun",
            category: "node",
        },
    ),
    (
        "bun.lock",
        Toolchain {
            name: "bun",
            category: "node",
        },
    ),
    (
        "package-lock.json",
        Toolchain {
            name: "npm",
            category: "node",
        },
    ),
    (
        "Cargo.lock",
        Toolchain {
            name: "cargo",
            category: "rust",
        },
    ),
    (
        "Cargo.toml",
        Toolchain {
            name: "cargo",
            category: "rust",
        },
    ),
    (
        "uv.lock",
        Toolchain {
            name: "uv",
            category: "python",
        },
    ),
    (
        "poetry.lock",
        Toolchain {
            name: "poetry",
            category: "python",
        },
    ),
    (
        "Pipfile.lock",
        Toolchain {
            name: "pipenv",
            category: "python",
        },
    ),
    (
        "requirements.txt",
        Toolchain {
            name: "pip",
            category: "python",
        },
    ),
    (
        "go.sum",
        Toolchain {
            name: "go",
            category: "go",
        },
    ),
    (
        "Gemfile.lock",
        Toolchain {
            name: "bundler",
            category: "ruby",
        },
    ),
    (
        "composer.lock",
        Toolchain {
            name: "composer",
            category: "php",
        },
    ),
    (
        "deno.lock",
        Toolchain {
            name: "deno",
            category: "node",
        },
    ),
];

/// Build full project context: toolchains, scripts, and file listing.
///
/// Returns a context string to prepend to Claude prompts, e.g.:
/// ```text
/// [Project: pnpm (node), cargo (rust)]
/// [Scripts: build, test, lint, dev, type-check]
/// [Project files: src/, package.json, Cargo.toml, ...]
/// ```
pub fn build_context(root: &Path, resolver: &FilenameResolver) -> String {
    let mut sections = Vec::new();

    // Toolchain detection
    let toolchains = detect_toolchains(root);
    if !toolchains.is_empty() {
        let items: Vec<String> = toolchains
            .iter()
            .map(|(name, cat)| format!("{name} ({cat})"))
            .collect();
        sections.push(format!("[Project: {}]", items.join(", ")));
    }

    // Script/task extraction
    let scripts = extract_scripts(root);
    if !scripts.is_empty() {
        sections.push(format!("[Scripts: {}]", scripts.join(", ")));
    }

    // File listing from resolver
    let file_listing = resolver.context_prefix();
    if !file_listing.is_empty() {
        // context_prefix() already includes brackets and newlines
        sections.push(file_listing.trim().to_string());
    }

    if sections.is_empty() {
        return String::new();
    }

    format!("{}\n\n", sections.join("\n"))
}

/// Detect toolchains by checking for lock/manifest files.
/// Returns (name, category) pairs, one per category.
fn detect_toolchains(root: &Path) -> Vec<(&'static str, &'static str)> {
    let mut found: Vec<(&str, &str)> = Vec::new();

    for (lockfile, toolchain) in LOCKFILE_TOOLCHAINS {
        if root.join(lockfile).exists() {
            // Only one toolchain per category (first match wins)
            if !found.iter().any(|(_, cat)| *cat == toolchain.category) {
                debug!(
                    toolchain = toolchain.name,
                    lockfile, "Detected toolchain"
                );
                found.push((toolchain.name, toolchain.category));
            }
        }
    }

    found
}

/// Extract available scripts/tasks from manifest files.
fn extract_scripts(root: &Path) -> Vec<String> {
    let mut scripts = Vec::new();

    // package.json scripts
    let pkg_json = root.join("package.json");
    if pkg_json.exists() {
        scripts.extend(extract_package_json_scripts(&pkg_json));
    }

    // Makefile targets
    let makefile = root.join("Makefile");
    if makefile.exists() {
        scripts.extend(extract_makefile_targets(&makefile));
    }

    // justfile recipes
    let justfile = root.join("justfile");
    if justfile.exists() {
        scripts.extend(extract_justfile_recipes(&justfile));
    }

    scripts
}

/// Parse scripts from package.json.
fn extract_package_json_scripts(path: &Path) -> Vec<String> {
    let contents = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return Vec::new(),
    };

    let json: serde_json::Value = match serde_json::from_str(&contents) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };

    let Some(scripts) = json.get("scripts").and_then(serde_json::Value::as_object) else {
        return Vec::new();
    };

    let mut names: Vec<String> = scripts.keys().cloned().collect();
    names.sort();
    debug!(count = names.len(), "Extracted package.json scripts");
    names
}

/// Parse target names from a Makefile.
/// Looks for lines matching `target_name:` (not starting with whitespace or dot).
fn extract_makefile_targets(path: &Path) -> Vec<String> {
    let contents = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return Vec::new(),
    };

    let mut targets = Vec::new();
    for line in contents.lines() {
        // Skip indented lines, comments, variable assignments
        if line.starts_with('\t')
            || line.starts_with(' ')
            || line.starts_with('#')
            || line.starts_with('.')
        {
            continue;
        }
        if let Some(target) = line.split(':').next() {
            let target = target.trim();
            // Skip empty, variable refs, and multi-target lines
            if !target.is_empty()
                && !target.contains('$')
                && !target.contains(' ')
                && !target.contains('=')
            {
                targets.push(target.to_string());
            }
        }
    }

    targets.sort();
    targets.dedup();
    debug!(count = targets.len(), "Extracted Makefile targets");
    targets
}

/// Parse recipe names from a justfile.
/// Looks for lines starting with a recipe name (no leading whitespace).
fn extract_justfile_recipes(path: &Path) -> Vec<String> {
    let contents = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return Vec::new(),
    };

    let mut recipes = Vec::new();
    for line in contents.lines() {
        // Skip indented lines, comments, empty lines, settings, aliases
        if line.is_empty()
            || line.starts_with(' ')
            || line.starts_with('\t')
            || line.starts_with('#')
            || line.starts_with("set ")
            || line.starts_with("alias ")
            || line.starts_with("export ")
        {
            continue;
        }
        // Recipe lines look like: recipe_name arg1 arg2:
        if let Some(before_colon) = line.split(':').next() {
            // First word is the recipe name
            if let Some(name) = before_colon.split_whitespace().next() {
                if !name.contains('=') && !name.contains('$') {
                    recipes.push(name.to_string());
                }
            }
        }
    }

    recipes.sort();
    recipes.dedup();
    debug!(count = recipes.len(), "Extracted justfile recipes");
    recipes
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn detect_pnpm_over_npm() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();

        // Both files exist — pnpm should win (checked first)
        fs::write(root.join("pnpm-lock.yaml"), "").expect("write");
        fs::write(root.join("package-lock.json"), "").expect("write");

        let toolchains = detect_toolchains(root);
        assert_eq!(toolchains.len(), 1);
        assert_eq!(toolchains[0], ("pnpm", "node"));
    }

    #[test]
    fn detect_multiple_categories() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();

        fs::write(root.join("pnpm-lock.yaml"), "").expect("write");
        fs::write(root.join("Cargo.toml"), "").expect("write");

        let toolchains = detect_toolchains(root);
        assert_eq!(toolchains.len(), 2);
        assert!(toolchains.contains(&("pnpm", "node")));
        assert!(toolchains.contains(&("cargo", "rust")));
    }

    #[test]
    fn extract_scripts_from_package_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();

        fs::write(
            root.join("package.json"),
            r#"{"scripts":{"build":"tsc","test":"vitest","lint":"eslint .","dev":"next dev"}}"#,
        )
        .expect("write");

        let scripts = extract_package_json_scripts(&root.join("package.json"));
        assert_eq!(scripts, vec!["build", "dev", "lint", "test"]);
    }

    #[test]
    fn extract_targets_from_makefile() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();

        fs::write(
            root.join("Makefile"),
            "build:\n\tcargo build\n\ntest:\n\tcargo test\n\n.PHONY: build test\n",
        )
        .expect("write");

        let targets = extract_makefile_targets(&root.join("Makefile"));
        assert!(targets.contains(&"build".to_string()));
        assert!(targets.contains(&"test".to_string()));
        // .PHONY should be excluded (starts with .)
        assert!(!targets.contains(&".PHONY".to_string()));
    }

    #[test]
    fn extract_recipes_from_justfile() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();

        fs::write(
            root.join("justfile"),
            "set shell := [\"bash\"]\n\nbuild:\n  cargo build\n\ntest *args:\n  cargo test {{args}}\n",
        )
        .expect("write");

        let recipes = extract_justfile_recipes(&root.join("justfile"));
        assert!(recipes.contains(&"build".to_string()));
        assert!(recipes.contains(&"test".to_string()));
    }

    #[test]
    fn build_context_produces_all_sections() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();

        fs::write(root.join("pnpm-lock.yaml"), "").expect("write");
        fs::write(
            root.join("package.json"),
            r#"{"scripts":{"build":"tsc","test":"vitest"}}"#,
        )
        .expect("write");
        fs::write(root.join("README.md"), "# Hello").expect("write");

        let resolver = FilenameResolver::scan(root);
        let context = build_context(root, &resolver);

        assert!(context.contains("[Project: pnpm (node)]"), "got: {context}");
        assert!(
            context.contains("[Scripts: build, test]"),
            "got: {context}"
        );
        assert!(context.contains("README.md"), "got: {context}");
    }

    #[test]
    fn empty_project_produces_no_context() {
        let dir = tempfile::tempdir().expect("tempdir");
        let resolver = FilenameResolver::scan(dir.path());
        let context = build_context(dir.path(), &resolver);
        assert!(context.is_empty());
    }

    #[test]
    fn detect_uv_python() {
        let dir = tempfile::tempdir().expect("tempdir");
        fs::write(dir.path().join("uv.lock"), "").expect("write");

        let toolchains = detect_toolchains(dir.path());
        assert_eq!(toolchains, vec![("uv", "python")]);
    }
}
