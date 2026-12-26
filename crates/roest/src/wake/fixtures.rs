use super::{ENCODER_FILE, FrontEnd, MEL_FILE};
use std::{
    env,
    path::{Path, PathBuf},
};

pub(crate) const JARVIS: &str = "hey_jarvis_v0.1.onnx";

// This crate is also used without the app environment helper.
#[allow(clippy::disallowed_methods)]
pub(crate) fn model_dir() -> PathBuf {
    env::var_os("ROST_TEST_WAKE_MODEL_DIR")
        .filter(|value| !value.is_empty())
        .map_or_else(
            || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/wake_word"),
            PathBuf::from,
        )
}

fn installed(dir: &Path, name: &str) -> Option<PathBuf> {
    let path = dir.join(name);
    if path.try_exists().expect("model path") {
        Some(path)
    } else {
        eprintln!("skipping: {path:?} is missing (set ROST_TEST_WAKE_MODEL_DIR)");
        None
    }
}

pub(crate) fn model(dir: &Path, name: &str) -> Option<Vec<u8>> {
    let path = installed(dir, name)?;
    Some(
        crate::input::read(&path, crate::onnx::MAX_BYTES)
            .unwrap_or_else(|err| panic!("{path:?}: {err}")),
    )
}

pub(crate) fn front_end(dir: &Path) -> Option<FrontEnd> {
    installed(dir, MEL_FILE)?;
    installed(dir, ENCODER_FILE)?;
    Some(FrontEnd::load(dir).expect("base models"))
}
