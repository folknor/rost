use std::fmt;
use std::time::Instant;

use anyhow::{Context, Result};
use roest::diagnostic;
use tracing::debug;

use super::dispatch::Phase;
use super::wire::{Command, Reader};
use super::{Connection, SERVER_LIMIT, SetupCause, SetupError};

/// Stable internal name returned by the server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceName(pub(super) String);

impl DeviceName {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for DeviceName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&diagnostic::name(&self.0))
    }
}

#[derive(Debug, Clone, Default)]
pub enum Target {
    #[default]
    Default,
    Named(DeviceName),
}

impl Target {
    pub fn name(&self) -> Option<&DeviceName> {
        match self {
            Self::Default => None,
            Self::Named(name) => Some(name),
        }
    }

    pub(super) fn pinned(&self) -> bool {
        matches!(self, Self::Named(_))
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Default => f.write_str("server default"),
            Self::Named(name) => name.fmt(f),
        }
    }
}

/// A microphone or a speaker, as the server knows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Device {
    /// Unique, and stable over a restart, but not meant for people.
    pub name: DeviceName,
    pub description: String,
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let description = diagnostic::name(&self.description);
        write!(f, "\"{description}\" ({})", self.name)
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Direction {
    Capture,
    Playback,
}

// Only the server's actual route can require a monitor diagnostic. The
// selectable list, shared by listing and matching, never exposes monitors.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Listed {
    Usable(Device),
    Monitor(Device),
}

impl Connection {
    pub fn devices(&mut self, direction: Direction) -> Result<Vec<Device>, SetupError> {
        let command = match direction {
            Direction::Capture => Command::GetSourceInfoList,
            Direction::Playback => Command::GetSinkInfoList,
        };
        let reply = self.request(Instant::now() + SERVER_LIMIT, command, Ok)?;
        Ok(parse_devices(&reply, direction)?
            .into_iter()
            .filter_map(|entry| match entry {
                Listed::Usable(device) => Some(device),
                Listed::Monitor(_) => None,
            })
            .collect())
    }

    /// Check the route even for a default chosen by the server. A monitor
    /// would feed the computer's own output to the wake detector.
    pub(super) fn microphone(
        &mut self,
        deadline: Instant,
        source: &Target,
        actual: Option<String>,
    ) -> Result<Device, SetupError> {
        let name = DeviceName(actual.context("The sound server has no device to use")?);
        let seq = self.send_command(deadline, Command::GetSourceInfoList, Ok)?;
        let reply = self.wait_reply(deadline, Phase::Verify(seq))?;
        let devices = parse_devices(&reply, Direction::Capture)?;
        if let Target::Named(requested) = source
            && requested != &name
        {
            return Err(anyhow::anyhow!(
                "The sound server recorded from {name} instead of {source}"
            )
            .into());
        }
        for entry in devices {
            match entry {
                Listed::Usable(device) if device.name == name => return Ok(device),
                Listed::Monitor(device) if device.name == name => {
                    return Err(SetupError::new(
                        SetupCause::NotAMicrophone,
                        anyhow::anyhow!(
                            "The sound server's default is not a microphone but \"{}\", which records what the \
                             computer plays. Connect a microphone, or name one as input_device",
                            diagnostic::name(&device.description)
                        ),
                    ));
                }
                _ => {}
            }
        }
        Err(anyhow::anyhow!("{name} disappeared while it was being opened").into())
    }
}

pub(super) fn parse_devices(reply: &[u8], direction: Direction) -> Result<Vec<Listed>> {
    let mut values = Reader(reply);
    let mut devices = Vec::new();
    while !values.is_empty() {
        values.u32()?; // index
        let name = values.lossy_string()?;
        // Only shown and searched in. Drivers cut long ones off, even inside a character.
        let description = values.lossy_string()?;
        values.skip_format()?;
        values.u32()?; // module
        values.skip_volume()?;
        values.bool()?; // muted
        // A microphone names the speaker it monitors, if any. A speaker names
        // its own monitor here.
        let related = values.index()?;
        values.skip_string()?;
        values.skip_time()?;
        values.skip_string()?; // driver
        values.u32()?; // flags
        values.skip_properties()?;
        values.skip_time()?;
        // Names are compared and sent back, so a damaged one could stand for
        // two devices. One odd device must not hide the others.
        let Some(name) = name.filter(|name| !name.contains(char::REPLACEMENT_CHARACTER)) else {
            debug!("Skipped a device without a usable name");
            continue;
        };
        let device = Device {
            description: description.unwrap_or_else(|| name.clone()),
            name: DeviceName(name),
        };
        devices.push(
            if matches!(direction, Direction::Capture) && related.is_some() {
                Listed::Monitor(device)
            } else {
                Listed::Usable(device)
            },
        );
    }
    Ok(devices)
}
