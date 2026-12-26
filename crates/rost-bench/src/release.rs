//! What has to agree before a release and that no compiler checks: the workflows, the versions in the
//! manifests and those in the readmes, and the values in the lists of tunables. It is here because this
//! crate is never published and always has the repository around it. Cargo itself checks the packages
//! when it builds them.

use std::path::{Path, PathBuf};

use toml::{Table, Value};

const PUBLISHED: [&str; 3] = ["roest-whisper", "roest", "roest-dictation"];

#[test]
fn only_the_comparison_enables_whisper_cpp() {
    let bench = manifest("crates/rost-bench/Cargo.toml");
    let native = &bench["dependencies"]["whisper-rs"];
    assert_eq!(native["optional"].as_bool(), Some(true));
    let features = bench["features"].as_table().expect("bench features");
    let comparison = features["comparison"]
        .as_array()
        .expect("comparison feature");
    assert!(
        comparison
            .iter()
            .any(|dep| dep.as_str() == Some("dep:whisper-rs"))
    );
    assert!(!features.contains_key("default"));
    let config = manifest("brokkr.d/bench.toml");
    for (name, recipe) in config["bench"].as_table().expect("bench recipes") {
        let comparison = recipe
            .get("features")
            .and_then(Value::as_array)
            .is_some_and(|list| list.iter().any(|item| item.as_str() == Some("comparison")));
        assert_eq!(comparison, name == "transcribe", "{name}");
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: impl AsRef<Path>) -> String {
    let path = root().join(path);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn manifest(path: &str) -> Table {
    read(path).parse().expect("a manifest")
}

/// The name and text of every workflow, in order.
fn workflows() -> Vec<(String, String)> {
    let folder = root().join(".github/workflows");
    let mut all: Vec<_> = std::fs::read_dir(folder)
        .expect("workflows")
        .map(|entry| {
            let path = entry.expect("a workflow").path();
            let name = path.file_name().expect("a name").to_string_lossy();
            (name.into_owned(), read(&path))
        })
        .collect();
    all.sort();
    all
}

/// What follows `key:` on the lines that have it, as a step or as a job.
fn values<'a>(yaml: &'a str, key: &'a str) -> impl Iterator<Item = &'a str> {
    yaml.lines().filter_map(move |line| {
        let line = line.trim();
        let value = line
            .strip_prefix("- ")
            .unwrap_or(line)
            .strip_prefix(key)?
            .strip_prefix(':')?;
        value.split_whitespace().next()
    })
}

#[test]
fn the_release_check_calls_every_platform_once() {
    let all = workflows();
    let release = &all
        .iter()
        .find(|(name, _)| name == "release.yml")
        .expect("release.yml")
        .1;
    let mut called: Vec<_> = values(release, "uses")
        .filter_map(|uses| uses.strip_prefix("./.github/workflows/"))
        .collect();
    called.sort_unstable();
    // The platforms share libraries.yml, which nobody starts alone.
    let platforms: Vec<_> = all
        .iter()
        .map(|(name, _)| name.as_str())
        .filter(|name| !["release.yml", "libraries.yml"].contains(name))
        .collect();
    assert_eq!(called, platforms);
}

#[test]
fn every_workflow_pins_the_same_checkout() {
    let all = workflows();
    let mut pins: Vec<_> = all
        .iter()
        .flat_map(|(_, yaml)| values(yaml, "uses"))
        .filter_map(|uses| uses.strip_prefix("actions/checkout@"))
        .collect();
    pins.sort_unstable();
    pins.dedup();
    let [pin] = pins[..] else {
        panic!("one revision everywhere, not {pins:?}");
    };
    assert!(
        pin.len() == 40 && pin.bytes().all(|b| b.is_ascii_hexdigit()),
        "a full commit, not {pin}"
    );
}

#[test]
fn the_crates_pin_each_other_and_the_readmes_say_the_same_versions() {
    let root = manifest("Cargo.toml");
    let workspace = &root["workspace"];
    let of = |key: &str| workspace["package"][key].as_str().expect("a string");
    let (version, rust) = (of("version"), of("rust-version"));
    let exact = format!("={version}");
    for name in ["roest-whisper", "roest"] {
        let pin = workspace["dependencies"][name]["version"].as_str();
        assert_eq!(pin, Some(exact.as_str()), "{name}");
    }
    let inherited = |value: &Value| value.get("workspace").and_then(Value::as_bool) == Some(true);
    for name in PUBLISHED {
        let manifest = manifest(&format!("crates/{name}/Cargo.toml"));
        for key in ["version", "rust-version"] {
            assert!(inherited(&manifest["package"][key]), "{name}: {key}");
        }
        let empty = Table::new();
        let dependencies = manifest
            .get("dependencies")
            .and_then(Value::as_table)
            .unwrap_or(&empty);
        for (dependency, value) in dependencies {
            assert!(
                !PUBLISHED.contains(&dependency.as_str()) || inherited(value),
                "{name} has its own pin of {dependency}"
            );
        }
    }
    let library = read("crates/roest/README.md");
    let program = read("crates/roest-dictation/README.md");
    for readme in [&library, &program] {
        assert!(readme.contains(&format!("Rust {rust} or newer")));
    }
    assert!(library.contains(&format!("roest = \"{exact}\"")));
}

#[test]
fn every_member_has_workspace_lints_and_a_dependency_rule() {
    let rules = manifest("brokkr.toml");
    let mut members = PUBLISHED.to_vec();
    members.push("rost-bench");
    for entry in std::fs::read_dir(root().join("crates")).expect("workspace crates") {
        let path = entry.expect("crate directory").path().join("Cargo.toml");
        if !path.exists() {
            continue;
        }
        let cargo: Table = read(&path).parse().expect("crate manifest");
        let package = &cargo["package"];
        let name = package["name"].as_str().expect("package name");
        assert!(members.contains(&name), "review release policy for {name}");
        assert_eq!(cargo["lints"]["workspace"].as_bool(), Some(true), "{name}");
        for key in ["autobins", "autoexamples", "autotests", "autobenches"] {
            assert_eq!(package[key].as_bool(), Some(false), "{name}: {key}");
        }
        assert!(
            rules["dependency_rule"]
                .as_array()
                .expect("dependency rules")
                .iter()
                .any(|rule| rule["from"].as_str() == Some(name)),
            "{name} has no dependency rule"
        );
    }
}

#[test]
fn each_library_feature_has_a_module_and_a_readme_row() {
    let cargo = manifest("crates/roest/Cargo.toml");
    let source = read("crates/roest/src/lib.rs");
    let readme = read("crates/roest/README.md");
    for feature in cargo["features"].as_table().expect("features").keys() {
        if feature == "default" {
            continue;
        }
        let module = format!("#[cfg(feature = \"{feature}\")]\npub mod {feature};");
        assert!(source.contains(&module), "{feature} in lib.rs");
        assert!(
            readme.contains(&format!("| `{feature}` |")),
            "{feature} in README"
        );
    }
}

fn without_spaces(text: &str) -> String {
    text.split_whitespace().collect()
}

/// The value of the constant `name` as `source` writes it, without white space. `A.b` is the field
/// `b` in the value of `A`. `None` if there is no such constant, or more than one.
fn declared(source: &str, name: &str) -> Option<String> {
    let (constant, field) = match name.split_once('.') {
        Some((constant, field)) => (constant, Some(field)),
        None => (name, None),
    };
    let code: Vec<_> = source
        .lines()
        .map(str::trim)
        .filter(|line| !line.starts_with("//"))
        .collect();
    let code = code.join("\n");
    let marker = format!("const {constant}:");
    let (_, declaration) = code.split_once(&marker)?;
    if declaration.contains(&marker) {
        return None;
    }
    // The type comes first, and an array's has a semicolon of its own.
    let (_, value) = declaration.split_once('=')?;
    let (value, _) = value.split_once(';')?;
    let value = match field {
        Some(field) => value
            .lines()
            .find_map(|line| line.strip_prefix(field)?.strip_prefix(':'))?
            .trim_end_matches(','),
        None => value,
    };
    Some(without_spaces(value))
}

/// Whether a constant is missing from the lists, only a reader can tell.
#[test]
fn the_lists_of_tunables_have_the_values_in_the_code() {
    for document in ["reference/tunables.md", "reference/whisper-tunables.md"] {
        let text = read(document);
        let rows: Vec<_> = text
            .lines()
            .skip_while(|line| !line.starts_with("| Constant |"))
            .skip(2)
            .take_while(|line| line.starts_with('|'))
            .collect();
        assert!(!rows.is_empty(), "{document} has no table of constants");
        for row in rows {
            let cells: Vec<_> = row
                .trim_matches('|')
                .split('|')
                .map(|cell| cell.trim().trim_matches('`'))
                .collect();
            let [name, value, source, _] = cells[..] else {
                panic!("{document}: not four cells: {row}");
            };
            let found = declared(&read(format!("crates/{source}")), name);
            assert_eq!(
                found,
                Some(without_spaces(value)),
                "{document}: {name} in {source}"
            );
        }
    }
}

/// Cargo.lock includes optional and target-specific edges. Follow them all for the shipped
/// crates. The bench deliberately has the native comparison in its lock graph. A dependency
/// rule of brokkr sees only what one build on this machine compiles, and the workflows run
/// without brokkr.
#[test]
fn published_trees_stay_clear_of_native_build_tools() {
    let lock = manifest("Cargo.lock");
    let packages = lock["package"].as_array().expect("locked packages");
    let mut pending = PUBLISHED.to_vec();
    let mut seen = std::collections::BTreeSet::new();
    while let Some(edge) = pending.pop() {
        if !seen.insert(edge) {
            continue;
        }
        // A name, and its version only where the lock has several.
        let mut parts = edge.split_whitespace();
        let name = parts.next().expect("package name");
        let version = parts.next();
        assert!(
            ![
                "cc",
                "cmake",
                "bindgen",
                "pkg-config",
                "whisper-rs",
                "whisper-rs-sys",
            ]
            .contains(&name),
            "native dependency under a published crate: {name}"
        );
        let mut found = false;
        for package in packages {
            if package["name"].as_str() != Some(name)
                || version.is_some_and(|v| package["version"].as_str() != Some(v))
            {
                continue;
            }
            found = true;
            let deps = package.get("dependencies").and_then(Value::as_array);
            pending.extend(
                deps.into_iter()
                    .flatten()
                    .map(|dep| dep.as_str().expect("locked dependency")),
            );
        }
        assert!(found, "{edge} is not in Cargo.lock");
    }
}
