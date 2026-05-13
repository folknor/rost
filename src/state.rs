use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// Runtime state persisted across restarts.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct AppState {
    /// Currently active project name (None = lobby mode)
    pub active_project: Option<String>,
    /// Claude session IDs per project
    #[serde(default)]
    pub sessions: HashMap<String, String>,
}

impl AppState {
    /// Load state from file, or return default if it doesn't exist.
    pub fn load(path: &Path) -> Result<Self> {
        if path.exists() {
            let contents = std::fs::read_to_string(path)?;
            Ok(serde_json::from_str(&contents)?)
        } else {
            Ok(Self::default())
        }
    }

    /// Save state to file. Writes atomically via a `.tmp` sibling + rename so a
    /// crash mid-write cannot leave a truncated `state.json` on disk.
    pub fn save(&self, path: &Path) -> Result<()> {
        let contents = serde_json::to_string_pretty(self)?;
        let tmp = match path.file_name() {
            Some(name) => {
                let mut tmp_name = name.to_os_string();
                tmp_name.push(".tmp");
                path.with_file_name(tmp_name)
            }
            None => return Err(anyhow::anyhow!("state path has no filename: {path:?}")),
        };
        std::fs::write(&tmp, contents)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Get session ID for a project.
    pub fn session_id(&self, project: &str) -> Option<&str> {
        self.sessions.get(project).map(|s| &**s)
    }

    /// Store a session ID for a project.
    pub fn set_session_id(&mut self, project: String, session_id: String) {
        self.sessions.insert(project, session_id);
    }

    /// Clear session ID for a project (new session).
    pub fn clear_session(&mut self, project: &str) {
        self.sessions.remove(project);
    }

}
