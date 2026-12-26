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

// Keep socket and cookie paths in local diagnostics to identify the server and
// authentication files involved in a failed connection.
struct Lookup {
    sockets: Vec<PathBuf>,
    cookies: Vec<PathBuf>,
    required: bool,
}

impl Server {
    pub(super) fn discover() -> Result<Self> {
        // Resolve on first audio use. File commands never need a sound server.
        static LOOKUP: std::sync::OnceLock<Lookup> = std::sync::OnceLock::new();
        let lookup = match LOOKUP.get() {
            Some(lookup) => lookup,
            None => LOOKUP.get_or_init({
                let resolved = Lookup::resolve(env::var)?;
                || resolved
            }),
        };
        let (cookie, cookie_paths) = cookie(&lookup.cookies, lookup.required)?;
        Ok(Self {
            paths: lookup.sockets.clone(),
            cookie,
            cookie_paths,
        })
    }
}

impl Lookup {
    fn resolve(env: impl Fn(&str) -> Option<OsString>) -> Result<Self> {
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
        let sockets = socket_paths(&env, uid, machine_id.as_deref())?;
        let (cookies, required) = pulse_cookie_paths(env)?;
        Ok(Self {
            sockets,
            cookies,
            required,
        })
    }
}

fn unique(paths: impl Iterator<Item = PathBuf>) -> Vec<PathBuf> {
    let mut seen = std::collections::HashSet::new();
    paths.filter(|path| seen.insert(path.clone())).collect()
}

fn pulse_cookie_paths(env: impl Fn(&str) -> Option<OsString>) -> Result<(Vec<PathBuf>, bool)> {
    if let Some(path) = env("PULSE_COOKIE").map(PathBuf::from) {
        ensure!(path.is_absolute(), "PULSE_COOKIE must be absolute");
        return Ok((vec![path], true));
    }
    // Pulse also checks the home cookies when XDG points elsewhere.
    let mut paths = Vec::new();
    if let Some(root) = env("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        paths.push(root.join("pulse/cookie"));
    }
    if let Some(home) = env("HOME").map(PathBuf::from).filter(|p| p.is_absolute()) {
        paths.push(home.join(".config/pulse/cookie"));
        paths.push(home.join(".pulse-cookie"));
    }
    Ok((unique(paths.into_iter()), false))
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
            .filter(|path| path.is_absolute())
            .collect();
        ensure!(
            !paths.is_empty(),
            "PULSE_SERVER contains no Unix socket for this machine (unix:/path)"
        );
        return Ok(unique(paths.into_iter()));
    }
    let in_folder = |name: &str, socket: &str| env(name).map(|f| PathBuf::from(f).join(socket));
    let candidates = [
        in_folder("PULSE_RUNTIME_PATH", "native"),
        in_folder("XDG_RUNTIME_DIR", "pulse/native"),
        Some(format!("/run/user/{uid}/pulse/native").into()),
        Some("/run/pulse/native".into()),
    ];
    Ok(unique(
        candidates.into_iter().flatten().filter(|p| p.is_absolute()),
    ))
}

/// What proves to the server that we are the same user, where it does not see
/// that by itself. Servers that do still want something of this length.
fn cookie(paths: &[PathBuf], required: bool) -> Result<(Vec<u8>, Vec<PathBuf>)> {
    let mut tried = Vec::new();
    for path in paths {
        tried.push(path.clone());
        let read = || -> Result<Vec<u8>> {
            let bytes = input::read(path, COOKIE_LENGTH)?;
            ensure!(
                bytes.len() == COOKIE_LENGTH,
                "Got {} bytes, expected {COOKIE_LENGTH}",
                bytes.len()
            );
            Ok(bytes)
        };
        match read() {
            Ok(bytes) => return Ok((bytes, tried)),
            Err(error) if required => {
                return Err(error).with_context(|| {
                    format!("Cannot read PULSE_COOKIE at {}", diagnostic::path(path))
                });
            }
            Err(error) => debug!(
                path = %diagnostic::path(path),
                cause = %diagnostic::chain(error.as_ref()),
                "Skipping PulseAudio cookie"
            ),
        }
    }
    debug!("No usable PulseAudio cookie found, using a zero cookie");
    Ok((vec![0; COOKIE_LENGTH], tried))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pulse_checks_home_even_with_an_xdg_cookie() -> Result<()> {
        for (xdg, expected) in [
            (
                "/other",
                vec![
                    "/other/pulse/cookie",
                    "/h/.config/pulse/cookie",
                    "/h/.pulse-cookie",
                ],
            ),
            (
                "/h/.config",
                vec!["/h/.config/pulse/cookie", "/h/.pulse-cookie"],
            ),
            (
                "relative",
                vec!["/h/.config/pulse/cookie", "/h/.pulse-cookie"],
            ),
        ] {
            let (paths, required) = pulse_cookie_paths(|name| match name {
                "HOME" => Some("/h".into()),
                "XDG_CONFIG_HOME" => Some(xdg.into()),
                _ => None,
            })?;
            assert!(!required);
            assert_eq!(
                paths,
                expected.into_iter().map(PathBuf::from).collect::<Vec<_>>()
            );
        }
        assert!(pulse_cookie_paths(|_| Some("relative".into())).is_err());
        Ok(())
    }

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
        assert_eq!(
            paths(&[("PULSE_SERVER", "unix: unix:relative /x unix:/x")])?,
            ["/x"]
        );
        assert_eq!(
            paths(&[
                ("XDG_RUNTIME_DIR", "/run/user/1000"),
                ("PULSE_RUNTIME_PATH", "rel")
            ])?,
            ["/run/user/1000/pulse/native", "/run/pulse/native"]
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
        let path = PathBuf::from("/dev/null").join("cookie");
        let error = cookie(std::slice::from_ref(&path), true)
            .expect_err("cannot open a cookie below what is no folder");
        assert!(error.to_string().contains(&path.display().to_string()));
        assert!(error.downcast_ref::<std::io::Error>().is_some());
    }
}
