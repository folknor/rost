//! Process-wide ONNX Runtime environment.
//!
//! ort allows only one `Environment` per process and requires it to build
//! every `Session`, so all models share this lazily initialized instance.

use std::sync::OnceLock;

use anyhow::Result;
use ort::environment::Environment;

static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Return the shared environment, creating it on first use.
pub fn get() -> Result<&'static Environment> {
    ENV.get_or_init(|| {
        ort::init()
            .with_name("rost")
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(|e| anyhow::anyhow!("Failed to create ONNX Runtime environment: {e}"))
}
