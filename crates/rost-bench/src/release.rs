//! What has to agree before a release and that no compiler checks: the workflows, the versions in the
//! manifests and those in the readmes. It is here because this crate is never published and always has
//! the repository around it. Cargo itself checks the packages when it builds them.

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
