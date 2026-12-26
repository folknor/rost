use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use roest::{diagnostic, input};
use tracing::debug;

use crate::env;

pub(super) const COOKIE_LENGTH: usize = 256;

/// An ID has 32 digits and a line break.
const MACHINE_ID_LIMIT: usize = 1024;

pub(super) struct Server {
    pub(super) paths: Vec<PathBuf>,
    pub(super) cookie: Vec<u8>,
    pub(super) cookie_paths: Vec<PathBuf>,
}

impl Server {
    pub(super) fn discover() -> Result<Self> {
        // SAFETY: getuid takes no arguments and has no preconditions.
        let uid = unsafe { libc::getuid() };
        let machine_id = ["/etc/machine-id", "/var/lib/dbus/machine-id"]
            .into_iter()
            .find_map(|path| {
                let id = input::read(Path::new(path), MACHINE_ID_LIMIT).ok()?;
                let id = String::from_utf8(id).ok()?;
                let id = id.trim();
                (!id.is_empty()).then(|| id.to_owned())
            });
        let (cookie, cookie_paths) = cookie(env::var)?;
        Ok(Self {
            paths: socket_paths(env::var, uid, machine_id.as_deref())?,
            cookie,
            cookie_paths,
        })
    }
}

/// Where the sound server's socket can be, best first.
fn socket_paths(
    env: impl Fn(&str) -> Option<OsString>,
    uid: u32,
    machine_id: Option<&str>,
) -> Result<Vec<PathBuf>> {
    if let Some(servers) = env("PULSE_SERVER") {
        let servers = servers.to_str().context("PULSE_SERVER must be UTF-8")?;
        // Several can be given, each with the machine it counts for in braces.
        let paths: Vec<PathBuf> = servers
            .split_whitespace()
            .filter_map(|server| match server.strip_prefix('{') {
                Some(tagged) => {
                    let (id, address) = tagged.split_once('}')?;
                    (Some(id) == machine_id).then_some(address)
                }
                None => Some(server),
            })
            .filter_map(|s| s.strip_prefix("unix:").or(s.starts_with('/').then_some(s)))
            .map(PathBuf::from)
            .collect();
        ensure!(
            !paths.is_empty(),
            "PULSE_SERVER contains no Unix socket for this machine (unix:/path)"
        );
        return Ok(paths);
    }
    let in_folder = |name: &str, socket: &str| env(name).map(|f| PathBuf::from(f).join(socket));
    Ok([
        in_folder("PULSE_RUNTIME_PATH", "native"),
        in_folder("XDG_RUNTIME_DIR", "pulse/native"),
        Some(format!("/run/user/{uid}/pulse/native").into()),
        Some("/run/pulse/native".into()),
    ]
    .into_iter()
    .flatten()
    .collect())
}

/// What proves to the server that we are the same user, where it does not see
/// that by itself. Servers that do still want something of this length.
fn cookie(env: impl Fn(&str) -> Option<OsString>) -> Result<(Vec<u8>, Vec<PathBuf>)> {
    if let Some(path) = env("PULSE_COOKIE").map(PathBuf::from) {
        let bytes = input::read(&path, COOKIE_LENGTH)
            .with_context(|| format!("Cannot read PULSE_COOKIE at {}", diagnostic::path(&path)))?;
        ensure!(
            bytes.len() == COOKIE_LENGTH,
            "PULSE_COOKIE at {} has {} bytes, expected {COOKIE_LENGTH}",
            diagnostic::path(&path),
            bytes.len()
        );
        return Ok((bytes, vec![path]));
    }
    let in_folder = |name: &str, file: &str| env(name).map(|f| PathBuf::from(f).join(file));
    let mut tried = Vec::new();
    for path in [
        in_folder("XDG_CONFIG_HOME", "pulse/cookie"),
        in_folder("HOME", ".config/pulse/cookie"),
        in_folder("HOME", ".pulse-cookie"),
    ]
    .into_iter()
    .flatten()
    {
        let bytes = input::read(&path, COOKIE_LENGTH);
        tried.push(path);
        if let Ok(bytes) = bytes
            && bytes.len() == COOKIE_LENGTH
        {
            return Ok((bytes, tried));
        }
    }
    debug!(paths = ?tried, "No usable PulseAudio cookie found, using a zero cookie");
    Ok((vec![0; COOKIE_LENGTH], tried))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_socket_is_looked_for_in_order() -> Result<()> {
        let paths = |vars: &'static [(&str, &str)]| {
            let env = |name: &str| {
                let found = vars.iter().find(|(n, _)| *n == name);
                found.map(|(_, v)| OsString::from(*v))
            };
            socket_paths(env, 1000, Some("f00")).map(|paths| {
                let text = paths.iter().map(|p| p.display().to_string());
                text.collect::<Vec<_>>()
            })
        };
        assert_eq!(
            paths(&[("XDG_RUNTIME_DIR", "/a"), ("PULSE_RUNTIME_PATH", "/b")])?,
            [
                "/b/native",
                "/a/pulse/native",
                "/run/user/1000/pulse/native",
                "/run/pulse/native"
            ]
        );
        assert_eq!(
            paths(&[
                ("XDG_RUNTIME_DIR", "/a"),
                ("PULSE_SERVER", "{f00}unix:/x {bad}unix:/z tcp:host /y")
            ])?,
            ["/x", "/y"]
        );
        let error = paths(&[("PULSE_SERVER", "tcp:private.example")])
            .expect_err("TCP-only configuration is unsupported");
        let message = error.to_string();
        assert!(message.contains("PULSE_SERVER"));
        assert!(!message.contains("private.example"));
        Ok(())
    }

    #[test]
    fn an_explicit_cookie_read_error_preserves_its_path_and_cause() {
        let path = PathBuf::from("Cargo.toml").join("cookie");
        let error = cookie(|name| (name == "PULSE_COOKIE").then(|| path.clone().into_os_string()))
            .expect_err("cannot open a cookie inside a regular file");
        assert!(error.to_string().contains(&path.display().to_string()));
        assert!(error.downcast_ref::<std::io::Error>().is_some());
    }
}
