//! The encoding of the PulseAudio protocol: frames, and the tagged values in
//! their bodies.
//!
//! The tags, the command numbers and the order of the fields are adapted from
//! the crate `pulseaudio`, see `THIRD-PARTY-NOTICES.md`.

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

pub mod command {
    pub const ERROR: u32 = 0;
    pub const REPLY: u32 = 2;
    pub const CREATE_PLAYBACK_STREAM: u32 = 3;
    pub const CREATE_RECORD_STREAM: u32 = 5;
    pub const AUTH: u32 = 8;
    pub const SET_CLIENT_NAME: u32 = 9;
    pub const DRAIN_PLAYBACK_STREAM: u32 = 12;
    pub const GET_SINK_INFO_LIST: u32 = 22;
    pub const GET_SOURCE_INFO_LIST: u32 = 24;
    pub const CORK_RECORD_STREAM: u32 = 58;
    pub const REQUEST: u32 = 61;
    pub const PLAYBACK_STREAM_KILLED: u32 = 64;
    pub const RECORD_STREAM_KILLED: u32 = 65;
    pub const RECORD_STREAM_SUSPENDED: u32 = 77;
    pub const RECORD_STREAM_MOVED: u32 = 79;
}

/// What one frame holds.
#[derive(Debug, PartialEq, Eq)]
pub enum Message {
    Command {
        command: u32,
        sequence: u32,
        /// The rest of the values.
        body: Vec<u8>,
    },
    Audio {
        channel: u32,
        bytes: Vec<u8>,
    },
}

/// Take the first frame out of `buffer`, if all of it is there.
pub fn take_frame(buffer: &mut Vec<u8>) -> Result<Option<Message>> {
    let Some(header) = buffer.first_chunk::<FRAME_HEADER>() else {
        return Ok(None);
    };
    let length = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let channel = u32::from_be_bytes([header[4], header[5], header[6], header[7]]);
    ensure!(
        length <= MAX_FRAME,
        "The sound server sent a frame of {length} bytes"
    );
    let Some(payload) = buffer.get(FRAME_HEADER..FRAME_HEADER + length) else {
        return Ok(None);
    };
    let message = if channel == CONTROL {
        let mut values = Reader(payload);
        Message::Command {
            command: values.u32()?,
            sequence: values.u32()?,
            body: values.0.to_vec(),
        }
    } else {
        Message::Audio {
            channel,
            bytes: payload.to_vec(),
        }
    };
    buffer.drain(..FRAME_HEADER + length);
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

pub fn audio_frame(channel: u32, bytes: &[u8]) -> Result<Vec<u8>> {
    frame(channel, bytes)
}

/// Builds a command and its values.
pub struct Writer(Vec<u8>);

impl Writer {
    pub fn new(command: u32, sequence: u32) -> Self {
        Self(Vec::new()).u32(command).u32(sequence)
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

    /// Mono float samples at `rate`, and that the one channel is a mono one.
    pub fn mono_float(self, rate: u32) -> Self {
        let mut spec = vec![FLOAT32_LE, 1];
        spec.extend(rate.to_be_bytes());
        self.tagged(b'a', &spec).tagged(b'm', &[1, 0])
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

    pub fn string(&mut self) -> Result<Option<String>> {
        match self.byte()? {
            b'N' => Ok(None),
            b't' => {
                let length = self
                    .0
                    .iter()
                    .position(|&b| b == 0)
                    .context("The sound server sent text without an end")?;
                let text = String::from_utf8_lossy(self.take(length)?).into_owned();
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
        while self.string()?.is_some() {
            self.u32()?;
            self.tag(b'x')?;
            let length = self.raw_u32()? as usize;
            self.take(length)?;
        }
        Ok(())
    }

    /// The sample format as number, channels and rate, and the channel map.
    pub fn format(&mut self) -> Result<(u8, u8, u32)> {
        self.tag(b'a')?;
        let format = (self.byte()?, self.byte()?, self.raw_u32()?);
        self.tag(b'm')?;
        let channels = usize::from(self.byte()?);
        self.take(channels)?;
        Ok(format)
    }

    pub fn expect_mono_float(&mut self, rate: u32) -> Result<()> {
        let format = self.format()?;
        ensure!(
            format == (FLOAT32_LE, 1, rate),
            "The sound server chose another sample format than it was asked for: {format:?}"
        );
        Ok(())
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
    fn values_have_the_bytes_of_the_protocol() -> Result<()> {
        let frame = Writer::new(command::AUTH, 7)
            .string(Some("ø"))
            .string(None)
            .bools(&[true, false])
            .properties(&[("k", "v")])?
            .mono_float(16_000)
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
        let mut sent = audio_frame(3, &[1, 2, 3, 4])?;
        sent.extend(Writer::new(command::REPLY, 9).u32(5).into_frame()?);
        let mut buffer = Vec::new();
        let mut messages = Vec::new();
        for byte in sent {
            buffer.push(byte);
            messages.extend(take_frame(&mut buffer)?);
        }
        assert!(buffer.is_empty());
        assert_eq!(
            messages,
            [
                Message::Audio {
                    channel: 3,
                    bytes: vec![1, 2, 3, 4]
                },
                Message::Command {
                    command: command::REPLY,
                    sequence: 9,
                    body: vec![b'L', 0, 0, 0, 5]
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn damaged_messages_are_errors() {
        assert!(take_frame(&mut vec![255; FRAME_HEADER]).is_err());
        assert!(Reader(b"L\0\0").u32().is_err());
        assert!(Reader(b"t no end").string().is_err());
        assert!(Reader(b"B\x01").u32().is_err());
        assert!(
            Reader(b"Ptk\0L\0\0\0\x02x\xff\xff\xff\xff")
                .skip_properties()
                .is_err()
        );
    }
}
