//! The encoding of the PulseAudio protocol: frames, and the tagged values in
//! their bodies.
//!
//! The tags, the command numbers and the order of the fields are adapted from
//! the crate `pulseaudio`, see `THIRD-PARTY-NOTICES.md`.

use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};

/// The protocol version røst speaks. Servers answer in the layouts of the
/// version they are told, so nothing here depends on theirs. This one has
/// everything needed, and device lists without ports and formats.
pub const VERSION: u32 = 14;

pub const FRAME_HEADER: usize = 20;

/// Far above anything a server sends, which keeps its queues below 4 MiB.
const MAX_FRAME: usize = 16 * 1024 * 1024;

/// The channel of frames that hold a command instead of audio.
const CONTROL: u32 = u32::MAX;

/// Stands for no index, and for a buffer size that the server may choose.
pub const UNSET: u32 = u32::MAX;

const FLOAT32_LE: u8 = 5;
const FULL_VOLUME: u32 = 0x10000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sequence(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Channel(pub u32);

// Keep the two directions of the wire mapping in one table.
macro_rules! commands {
    ($($name:ident = $code:literal),* $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Command {
            $($name,)*
            Unknown(u32),
        }

        impl Command {
            fn decode(code: u32) -> Self {
                match code {
                    $($code => Self::$name,)*
                    other => Self::Unknown(other),
                }
            }

            fn code(self) -> u32 {
                match self {
                    $(Self::$name => $code,)*
                    Self::Unknown(other) => other,
                }
            }
        }
    };
}

commands! {
    Error = 0,
    Reply = 2,
    CreatePlaybackStream = 3,
    CreateRecordStream = 5,
    Auth = 8,
    SetClientName = 9,
    DrainPlaybackStream = 12,
    GetSinkInfoList = 22,
    GetSourceInfoList = 24,
    CorkRecordStream = 58,
    Request = 61,
    Overflow = 62,
    PlaybackStreamKilled = 64,
    RecordStreamKilled = 65,
    RecordStreamSuspended = 77,
    RecordStreamMoved = 79,
}

pub const SAMPLE_BYTES: usize = size_of::<f32>();

/// Device lists can contain any server format. For streams we request and
/// verify mono little-endian f32 before interpreting the first sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleSpec {
    format: u8,
    channels: u8,
    rate: u32,
}

impl SampleSpec {
    pub fn mono_float(rate: u32) -> Self {
        Self {
            format: FLOAT32_LE,
            channels: 1,
            rate,
        }
    }

    /// Round down to whole sample frames, even at rates like 22050 Hz.
    pub fn bytes_in(self, time: Duration) -> Result<u32> {
        let frames = u128::from(self.rate) * time.as_nanos() / 1_000_000_000;
        Ok(u32::try_from(
            frames * u128::from(self.channels) * SAMPLE_BYTES as u128,
        )?)
    }
}

/// What one frame holds.
#[derive(PartialEq, Eq)]
pub enum Message {
    Command {
        command: Command,
        sequence: Sequence,
        /// The rest of the values.
        body: Vec<u8>,
    },
    Audio {
        channel: Channel,
        bytes: Vec<u8>,
    },
}

/// Only the size of what it carries, which can be sound or the login cookie.
impl std::fmt::Debug for Message {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Command {
                command,
                sequence,
                body,
            } => f
                .debug_struct("Command")
                .field("command", command)
                .field("sequence", sequence)
                .field("body_bytes", &body.len())
                .finish(),
            Self::Audio { channel, bytes } => f
                .debug_struct("Audio")
                .field("channel", channel)
                .field("bytes", &bytes.len())
                .finish(),
        }
    }
}

/// Take the first frame out of `buffer`, if all of it is there.
#[cfg(test)]
pub fn take_frame(buffer: &mut Vec<u8>) -> Result<Option<Message>> {
    let mut cursor = 0;
    let message = read_frame(buffer, &mut cursor)?;
    buffer.drain(..cursor);
    Ok(message)
}

/// Advance only past a complete frame. Leave compaction to the next read.
pub fn read_frame(buffer: &[u8], cursor: &mut usize) -> Result<Option<Message>> {
    let buffer = &buffer[*cursor..];
    let Some(header) = buffer.first_chunk::<FRAME_HEADER>() else {
        return Ok(None);
    };
    let length = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let channel = u32::from_be_bytes([header[4], header[5], header[6], header[7]]);
    ensure!(
        length <= MAX_FRAME,
        "The sound server sent a frame of {length} bytes"
    );
    // We negotiate inline data only, with no seeks. A nonzero relative
    // offset could otherwise join parts of two samples across a gap.
    ensure!(
        header[8..16] == [0; 8],
        "The sound server sent a nonzero stream offset"
    );
    ensure!(
        header[16..] == [0; 4],
        "The sound server sent unsupported frame flags"
    );
    let Some(payload) = buffer.get(FRAME_HEADER..FRAME_HEADER + length) else {
        return Ok(None);
    };
    let message = if channel == CONTROL {
        let mut values = Reader(payload);
        Message::Command {
            command: Command::decode(values.u32()?),
            sequence: Sequence(values.u32()?),
            body: values.0.to_vec(),
        }
    } else {
        Message::Audio {
            channel: Channel(channel),
            bytes: payload.to_vec(),
        }
    };
    *cursor += FRAME_HEADER + length;
    Ok(Some(message))
}

fn frame(channel: u32, payload: &[u8]) -> Result<Vec<u8>> {
    let length = u32::try_from(payload.len()).context("Too much data for one frame")?;
    let mut frame = Vec::with_capacity(FRAME_HEADER + payload.len());
    frame.extend(length.to_be_bytes());
    frame.extend(channel.to_be_bytes());
    // An offset of 0 bytes from the end of the queue, and no flags.
    frame.extend([0; 12]);
    frame.extend(payload);
    Ok(frame)
}

pub fn audio_frame(channel: Channel, bytes: &[u8]) -> Result<Vec<u8>> {
    frame(channel.0, bytes)
}

/// Builds a command and its values.
pub struct Writer(Vec<u8>);

impl Writer {
    pub fn new(command: Command, sequence: Sequence) -> Self {
        Self(Vec::new()).u32(command.code()).u32(sequence.0)
    }

    pub fn into_frame(self) -> Result<Vec<u8>> {
        frame(CONTROL, &self.0)
    }

    fn tagged(mut self, tag: u8, bytes: &[u8]) -> Self {
        self.0.push(tag);
        self.0.extend(bytes);
        self
    }

    pub fn u32(self, value: u32) -> Self {
        self.tagged(b'L', &value.to_be_bytes())
    }

    pub fn unset(self) -> Self {
        self.u32(UNSET)
    }

    pub fn channel(self, channel: Channel) -> Self {
        self.u32(channel.0)
    }

    pub fn bool(self, value: bool) -> Self {
        self.tagged(if value { b'1' } else { b'0' }, &[])
    }

    pub fn bools(self, values: &[bool]) -> Self {
        values.iter().fold(self, |w, &v| w.bool(v))
    }

    /// Text ends at a zero byte, so one inside it would end it early.
    pub fn string(self, value: Option<&str>) -> Self {
        match value {
            Some(text) => {
                let bytes = text.bytes().take_while(|&b| b != 0).chain([0]);
                self.tagged(b't', &bytes.collect::<Vec<u8>>())
            }
            None => self.tagged(b'N', &[]),
        }
    }

    pub fn blob(self, bytes: &[u8]) -> Result<Self> {
        let length = u32::try_from(bytes.len()).context("Too much data for one value")?;
        let mut writer = self.tagged(b'x', &length.to_be_bytes());
        writer.0.extend(bytes);
        Ok(writer)
    }

    pub fn properties(self, properties: &[(&str, &str)]) -> Result<Self> {
        let mut writer = self.tagged(b'P', &[]);
        for (key, value) in properties {
            let value: Vec<u8> = value.bytes().chain([0]).collect();
            writer = writer
                .string(Some(key))
                .u32(u32::try_from(value.len())?)
                .blob(&value)?;
        }
        Ok(writer.string(None))
    }

    pub fn format(self, spec: SampleSpec) -> Self {
        let mut bytes = vec![spec.format, spec.channels];
        bytes.extend(spec.rate.to_be_bytes());
        // The one channel in a stream is mono.
        self.tagged(b'a', &bytes).tagged(b'm', &[1, 0])
    }

    #[cfg(test)]
    pub fn no_time(self) -> Self {
        self.tagged(b'U', &[0; 8])
    }

    /// Full volume for one channel.
    pub fn full_volume(self) -> Self {
        let mut volume = vec![1];
        volume.extend(FULL_VOLUME.to_be_bytes());
        self.tagged(b'v', &volume)
    }
}

/// Reads the values of a command in order.
pub struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn finish(self) -> Result<()> {
        ensure!(self.is_empty(), "Trailing data from the sound server");
        Ok(())
    }

    pub fn only_u32(mut self) -> Result<u32> {
        let value = self.u32()?;
        self.finish()?;
        Ok(value)
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let (taken, rest) = self
            .0
            .split_at_checked(count)
            .context("The sound server sent a message that ends early")?;
        self.0 = rest;
        Ok(taken)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn raw_u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn tag(&mut self, expected: u8) -> Result<()> {
        let tag = self.byte()?;
        ensure!(
            tag == expected,
            "The sound server sent a value of type {:?} where {:?} belongs",
            char::from(tag),
            char::from(expected)
        );
        Ok(())
    }

    pub fn u32(&mut self) -> Result<u32> {
        self.tag(b'L')?;
        self.raw_u32()
    }

    pub fn channel(&mut self) -> Result<Channel> {
        self.index()?.map(Channel).context("Invalid stream channel")
    }

    pub fn index(&mut self) -> Result<Option<u32>> {
        Ok(Some(self.u32()?).filter(|&i| i != UNSET))
    }

    pub fn bool(&mut self) -> Result<bool> {
        match self.byte()? {
            b'1' => Ok(true),
            b'0' => Ok(false),
            tag => bail!(
                "The sound server sent a value of type {:?} where a yes or no belongs",
                char::from(tag)
            ),
        }
    }

    /// Text that must come through exactly, such as the name of a device,
    /// which is compared and sent back.
    pub fn string(&mut self) -> Result<Option<String>> {
        self.text()?
            .map(|text| Ok(std::str::from_utf8(text)?.to_owned()))
            .transpose()
    }

    /// Text for people. One damaged description must not cost the whole list.
    pub fn lossy_string(&mut self) -> Result<Option<String>> {
        Ok(self
            .text()?
            .map(|text| String::from_utf8_lossy(text).into_owned()))
    }

    pub fn skip_string(&mut self) -> Result<()> {
        self.text().map(drop)
    }

    fn text(&mut self) -> Result<Option<&'a [u8]>> {
        match self.byte()? {
            b'N' => Ok(None),
            b't' => {
                let length = self
                    .0
                    .iter()
                    .position(|&b| b == 0)
                    .context("The sound server sent text without an end")?;
                let text = self.take(length)?;
                self.take(1)?;
                Ok(Some(text))
            }
            tag => bail!(
                "The sound server sent a value of type {:?} where text belongs",
                char::from(tag)
            ),
        }
    }

    pub fn skip_time(&mut self) -> Result<()> {
        self.tag(b'U')?;
        self.take(8).map(drop)
    }

    pub fn skip_properties(&mut self) -> Result<()> {
        self.tag(b'P')?;
        while self.text()?.is_some() {
            let declared = self.u32()? as usize;
            self.tag(b'x')?;
            let length = self.raw_u32()? as usize;
            ensure!(length == declared, "Inconsistent sound property length");
            self.take(length)?;
        }
        Ok(())
    }

    /// The sample format as number, channels and rate, and the channel map.
    /// The map has its own length, and its positions decide nothing here: a
    /// device can have any, and the one channel of a stream is what we get.
    pub fn skip_format(&mut self) -> Result<()> {
        self.format().map(drop)
    }

    fn format(&mut self) -> Result<SampleSpec> {
        self.tag(b'a')?;
        let format = SampleSpec {
            format: self.byte()?,
            channels: self.byte()?,
            rate: self.raw_u32()?,
        };
        self.tag(b'm')?;
        let channels = usize::from(self.byte()?);
        self.take(channels)?;
        Ok(format)
    }

    pub fn expect_format(&mut self, expected: SampleSpec) -> Result<()> {
        let format = self.format()?;
        ensure!(
            format == expected,
            "The sound server chose another sample format than it was asked for: {format:?}"
        );
        Ok(())
    }

    /// The device a new stream is connected to. PipeWire can answer before
    /// there is one, with no index and no name.
    pub fn stream_device(mut self, spec: SampleSpec) -> Result<Option<String>> {
        self.expect_format(spec)?;
        self.index()?;
        let name = self.string()?;
        self.bool()?; // A corked or idle device may still be suspended.
        self.skip_time()?; // configured latency
        self.finish()?;
        Ok(name)
    }

    pub fn skip_volume(&mut self) -> Result<()> {
        self.tag(b'v')?;
        let channels = usize::from(self.byte()?);
        self.take(4 * channels).map(drop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmless_differences_between_servers_are_accepted() -> Result<()> {
        assert_eq!(
            Reader(b"tcut \xc3\0").lossy_string()?.as_deref(),
            Some("cut \u{fffd}")
        );
        // Another position for the one channel, and a map shorter than the format.
        Reader(b"a\x05\x01\0\0\x3e\x80m\x01\x01").expect_format(SampleSpec::mono_float(16_000))?;
        Reader(b"a\x05\x02\0\0\x3e\x80m\x01\0").skip_format()
    }

    #[test]
    fn values_have_the_bytes_of_the_protocol() -> Result<()> {
        let frame = Writer::new(Command::Auth, Sequence(7))
            .string(Some("ø"))
            .string(None)
            .bools(&[true, false])
            .properties(&[("k", "v")])?
            .format(SampleSpec::mono_float(16_000))
            .full_volume()
            .into_frame()?;
        let mut expected = vec![0, 0, 0, 50, 255, 255, 255, 255];
        expected.extend([0; 12]);
        expected.extend(b"L\0\0\0\x08L\0\0\0\x07t\xc3\xb8\0N10");
        expected.extend(b"Ptk\0L\0\0\0\x02x\0\0\0\x02v\0N");
        expected.extend(b"a\x05\x01\0\0\x3e\x80m\x01\0v\x01\0\x01\0\0");
        assert_eq!(frame, expected);
        Ok(())
    }

    #[test]
    fn frames_are_taken_only_when_whole() -> Result<()> {
        let mut sent = audio_frame(Channel(3), &[1, 2, 3, 4])?;
        sent.extend(
            Writer::new(Command::Reply, Sequence(9))
                .u32(5)
                .into_frame()?,
        );
        let mut cursor = 0;
        let mut messages = Vec::new();
        for end in 1..=sent.len() {
            messages.extend(read_frame(&sent[..end], &mut cursor)?);
        }
        assert_eq!(cursor, sent.len());
        assert_eq!(
            messages,
            [
                Message::Audio {
                    channel: Channel(3),
                    bytes: vec![1, 2, 3, 4]
                },
                Message::Command {
                    command: Command::Reply,
                    sequence: Sequence(9),
                    body: vec![b'L', 0, 0, 0, 5]
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn durations_count_complete_samples_at_the_requested_rate() -> Result<()> {
        assert_eq!(
            SampleSpec::mono_float(22_050).bytes_in(Duration::from_millis(50))?,
            1102 * 4
        );
        assert_eq!(
            SampleSpec::mono_float(800).bytes_in(Duration::from_millis(50))?,
            40 * 4
        );
        assert_eq!(
            SampleSpec::mono_float(16_000).bytes_in(Duration::from_millis(32))?,
            2048
        );
        Ok(())
    }

    #[test]
    fn unknown_commands_keep_their_number() -> Result<()> {
        let mut frame = Writer::new(Command::Unknown(1234), Sequence(8)).into_frame()?;
        assert!(matches!(
            take_frame(&mut frame)?,
            Some(Message::Command {
                command: Command::Unknown(1234),
                sequence: Sequence(8),
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn damaged_messages_are_errors() {
        assert!(take_frame(&mut vec![255; FRAME_HEADER]).is_err());
        assert!(Reader(b"L\0\0").u32().is_err());
        assert!(Reader(b"t no end").string().is_err());
        assert!(Reader(b"t\xff\0").string().is_err());
        assert!(
            Reader(b"a\x05\x02\0\0\x3e\x80m\x02\x01\x02")
                .expect_format(SampleSpec::mono_float(16_000))
                .is_err()
        );
        assert!(
            Reader(b"Ptk\0L\0\0\0\x02x\0\0\0\x01vN")
                .skip_properties()
                .is_err()
        );
        assert!(Reader(b"B\x01").u32().is_err());
        assert!(
            Reader(b"Ptk\0L\0\0\0\x02x\xff\xff\xff\xff")
                .skip_properties()
                .is_err()
        );
    }

    #[test]
    fn debug_gives_the_size_of_sound_and_values_but_not_their_bytes() {
        let audio = Message::Audio {
            channel: Channel(1),
            bytes: vec![231, 232],
        };
        assert_eq!(
            format!("{audio:?}"),
            "Audio { channel: Channel(1), bytes: 2 }"
        );
        let command = Message::Command {
            command: Command::Auth,
            sequence: Sequence(4),
            body: vec![231, 232, 233],
        };
        assert_eq!(
            format!("{command:?}"),
            "Command { command: Auth, sequence: Sequence(4), body_bytes: 3 }"
        );
    }
}
