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

    /// Save state to file.
    pub fn save(&self, path: &Path) -> Result<()> {
        let contents = serde_json::to_string_pretty(self)?;
        std::fs::write(path, contents)?;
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

    /// Whether we're in project mode.
    pub fn in_project_mode(&self) -> bool {
        self.active_project.is_some()
    }
}
