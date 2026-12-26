use super::FrontEnd;
use std::path::{Path, PathBuf};

pub(crate) const JARVIS: &str = "hey_jarvis_v0.1.onnx";

pub(crate) fn model_dir() -> PathBuf {
    crate::fixtures::model_dir("ROST_TEST_WAKE_MODEL_DIR", "wake_word")
}

pub(crate) fn model(dir: &Path, name: &str) -> Vec<u8> {
    let path = dir.join(name);
    crate::input::read(&path, crate::onnx::MAX_BYTES)
        .unwrap_or_else(|err| panic!("{path:?}: {err}"))
}

pub(crate) fn front_end(dir: &Path) -> FrontEnd {
    FrontEnd::load(dir).unwrap_or_else(|err| panic!("{dir:?}: {err}"))
}
