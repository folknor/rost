use std::path::Path;

use anyhow::Result;
use roest::wake::FrontEnd;
use tracing::info;

pub fn load(models_dir: &Path) -> Result<FrontEnd> {
    info!(path = %models_dir.display(), "Loading embedding models");
    Ok(FrontEnd::load(models_dir)?)
}
