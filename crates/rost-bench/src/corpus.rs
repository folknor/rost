use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, ensure};
use roest_whisper::Language;
use serde::Deserialize;

use crate::wav;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Key {
    pub language: String,
    pub clips: Vec<Clip>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Clip {
    pub file: PathBuf,
    pub digest: String,
    pub text: String,
    pub accept: Vec<Accept>,
    pub ignore: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Accept {
    pub span: String,
    pub forms: Vec<String>,
}

pub fn load_clip(folder: &Path, clip: &Clip) -> Result<Vec<f32>> {
    let name = clip.file.display();
    ensure!(
        matches!(
            clip.file.components().collect::<Vec<_>>().as_slice(),
            [Component::Normal(_)]
        ),
        "expected a WAV file name, got {name}"
    );
    let path = folder.join(&clip.file);
    let bytes = std::fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
    let actual = crate::digest::digest(bytes.iter().copied());
    ensure!(
        actual == clip.digest,
        "digest mismatch for {name}: expected {}, got {actual}",
        clip.digest
    );
    wav::parse(&bytes).with_context(|| format!("cannot use {}", path.display()))
}

pub fn load(folder: &Path) -> Result<(Key, Language)> {
    let key_path = folder.join("fasit.json");
    let bytes =
        std::fs::read(&key_path).with_context(|| format!("cannot read {}", key_path.display()))?;
    let key: Key = serde_json::from_slice(&bytes)
        .with_context(|| format!("cannot parse {}", key_path.display()))?;

    let language = key
        .language
        .parse::<Language>()
        .with_context(|| format!("invalid language in {}", key_path.display()))?;
    Ok((key, language))
}
