//! One stream per connection. Only a reply to the outstanding request
//! can complete it. Stream notifications have their own channel number.

use anyhow::{Result, bail, ensure};
use roest::diagnostic;

use super::wire::{Channel, Command, Message, Reader, Sequence};
use super::{SetupError, refusal};

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Setup(Command, Sequence),
    Verify(Sequence),
    Uncork(Channel, Sequence),
    Record(Channel),
    Play(Channel, Option<Sequence>),
}

pub(super) enum Event {
    Reply(Vec<u8>),
    Audio(Vec<u8>),
    Credit(u32),
}

impl Phase {
    pub fn setting_up(self) -> bool {
        matches!(self, Self::Setup(..) | Self::Verify(_) | Self::Uncork(..))
    }

    fn expected(self) -> Option<Sequence> {
        match self {
            Self::Setup(_, seq) | Self::Verify(seq) | Self::Uncork(_, seq) => Some(seq),
            Self::Play(_, drain) => drain,
            Self::Record(_) => None,
        }
    }

    /// Defer events until we know the stream channel and have verified
    /// the route. Only audio following the uncork request can be ours.
    pub fn defer(self, message: &Message) -> bool {
        match message {
            Message::Audio { channel, .. } => {
                matches!(self, Self::Uncork(expected, _) if expected == *channel)
            }
            Message::Command { command, .. } => match self {
                Self::Setup(Command::CreateRecordStream, _)
                | Self::Verify(_)
                | Self::Uncork(..) => matches!(
                    command,
                    Command::RecordStreamKilled
                        | Command::RecordStreamMoved
                        | Command::RecordStreamSuspended
                ),
                Self::Setup(Command::CreatePlaybackStream, _) => matches!(
                    command,
                    Command::Request | Command::PlaybackStreamKilled | Command::Overflow
                ),
                _ => false,
            },
        }
    }

    pub fn dispatch(self, message: Message) -> Result<Option<Event>, SetupError> {
        match message {
            Message::Audio { channel, bytes } => match self {
                Self::Record(expected) if expected == channel => {
                    return Ok(Some(Event::Audio(bytes)));
                }
                Self::Record(_) | Self::Uncork(..) => {
                    return Err(anyhow::anyhow!("Audio for the wrong recording channel").into());
                }
                _ => {}
            },
            Message::Command {
                command,
                sequence,
                body,
            } => match command {
                Command::Reply if Some(sequence) == self.expected() => {
                    return Ok(Some(Event::Reply(body)));
                }
                Command::Error if Some(sequence) == self.expected() => {
                    return Err(refusal(&body));
                }
                _ => return Ok(self.notification(command, Reader(&body))?),
            },
        }
        Ok(None)
    }

    fn notification(self, command: Command, mut values: Reader<'_>) -> Result<Option<Event>> {
        match (self, command) {
            (Self::Record(channel), Command::RecordStreamKilled)
                if values.channel()? == channel =>
            {
                values.finish()?;
                bail!("The sound server ended the recording");
            }
            (Self::Record(channel), Command::RecordStreamMoved) if values.channel()? == channel => {
                values.index()?;
                let name = values.lossy_string()?.map_or_else(
                    || "another device".to_owned(),
                    |name| diagnostic::name(&name),
                );
                values.bool()?;
                values.u32()?;
                values.u32()?;
                values.skip_time()?;
                values.finish()?;
                bail!("The sound server moved the recording to {name}");
            }
            (Self::Record(channel), Command::RecordStreamSuspended)
                if values.channel()? == channel =>
            {
                let suspended = values.bool()?;
                values.finish()?;
                ensure!(!suspended, "The sound server suspended the microphone");
            }
            (Self::Play(channel, _), Command::PlaybackStreamKilled)
                if values.channel()? == channel =>
            {
                values.finish()?;
                bail!("The sound server ended the sound");
            }
            // PulseAudio reports overflow on playback streams only. A server
            // that silently drops captured samples gives us no gap to detect.
            (Self::Play(channel, _), Command::Overflow) if values.channel()? == channel => {
                values.finish()?;
                bail!("The sound server overflowed the playback buffer");
            }
            (Self::Play(channel, None), Command::Request) if values.channel()? == channel => {
                return Ok(Some(Event::Credit(values.only_u32()?)));
            }
            _ => {}
        }
        Ok(None)
    }
}
