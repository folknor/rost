//! Resolve the configured choice on the connection that will use it.

use anyhow::Result;
use std::sync::Arc;
use tracing::warn;

use crate::config::{DeviceChoice, DevicePattern};
use crate::pulse::{self, Connection, Device, DeviceName, Direction, Target};

#[derive(Clone, Debug)]
pub(crate) enum OpenError {
    NotFound { wanted: String, available: String },
    Setup(Arc<pulse::SetupError>),
}

impl From<pulse::SetupError> for OpenError {
    fn from(error: pulse::SetupError) -> Self {
        Self::Setup(Arc::new(error))
    }
}

impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound { wanted, available } => {
                write!(f, "No device matches {wanted:?}. There are: {available}")
            }
            Self::Setup(error) => std::fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for OpenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NotFound { .. } => None,
            Self::Setup(error) => error.source(),
        }
    }
}

impl OpenError {
    pub fn same_cause(&self, previous: &Self) -> bool {
        use pulse::{Refusal, SetupCause};
        match (self, previous) {
            (Self::NotFound { .. }, Self::NotFound { .. }) => true,
            // The server can report the same missing device after local selection.
            (Self::NotFound { .. }, Self::Setup(error))
            | (Self::Setup(error), Self::NotFound { .. }) => {
                error.cause == Some(SetupCause::Refused(Refusal::NoSuchEntity))
            }
            (Self::Setup(current), Self::Setup(previous)) => {
                current.cause.is_some() && current.cause == previous.cause
            }
        }
    }
}

/// List microphones and speakers for choosing input and output devices.
pub fn list_devices() -> Result<Vec<String>> {
    let mut connection = Connection::open()?;
    let mut listing = Vec::new();
    for device in connection.devices(Direction::Capture)? {
        listing.push(format!("Microphone: {device}"));
    }
    for device in connection.devices(Direction::Playback)? {
        listing.push(format!("Speaker: {device}"));
    }
    Ok(listing)
}

/// An exact internal name wins. Otherwise reuse the previous match if possible,
/// then take the first match in server order.
/// Defaults are always left to the server, even after a successful open.
pub fn choose(
    connection: &mut Connection,
    direction: Direction,
    choice: &DeviceChoice,
    previous: Option<&DeviceName>,
) -> Result<Target, OpenError> {
    let DeviceChoice::Named(pattern) = choice else {
        return Ok(Target::Default);
    };
    let devices = connection.devices(direction)?;
    let found = matching(&devices, pattern, previous);
    let wanted = pattern.as_str();
    let Some(device) = found.first() else {
        return Err(OpenError::NotFound {
            wanted: wanted.to_owned(),
            available: names(&devices),
        });
    };
    if found.len() > 1 && previous != Some(&device.name) {
        warn!(
            "Several devices match {wanted:?}: {}. Using the first",
            names(&found)
        );
    }
    Ok(Target::Named(device.name.clone()))
}

// Keep device names in the local log so a failed match shows which pattern to use.
fn names(devices: &[impl std::fmt::Display]) -> String {
    devices
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn matching<'d>(
    devices: &'d [Device],
    pattern: &DevicePattern,
    previous: Option<&DeviceName>,
) -> Vec<&'d Device> {
    let wanted = pattern.as_str();
    if let Some(exact) = devices.iter().find(|d| d.name.as_str() == wanted) {
        return vec![exact];
    }
    let mut found: Vec<_> = devices
        .iter()
        .filter(|d| d.description.contains(wanted) || d.name.as_str().contains(wanted))
        .collect();
    found.sort_by_key(|d| Some(&d.name) != previous);
    found
}

/// The device a hardware test may use. A broad test filter must not open the server default by
/// accident. These tests are ignored, so one that runs was asked for, and passing without a device
/// would say that the hardware works.
#[cfg(test)]
pub(crate) fn test_device(setting: &str) -> Result<DeviceChoice> {
    let Some(value) = crate::env::var(setting) else {
        anyhow::bail!(
            "No device was opened. Set {setting} to a device name, or to \"default\", to run this test"
        );
    };
    let name = value
        .into_string()
        .map_err(|_| anyhow::anyhow!("{setting} must be UTF-8"))?;
    anyhow::ensure!(!name.trim().is_empty(), "Blank device in {setting}");
    Ok(DeviceChoice::from(name))
}
