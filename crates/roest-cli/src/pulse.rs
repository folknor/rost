//! A small client for the PulseAudio protocol, which PipeWire speaks too.
//!
//! It talks to the sound server over its Unix socket, so nothing native is
//! linked. The server converts to and from the sample rate that is asked for.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fmt;
use std::io::{ErrorKind, Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use tracing::{debug, info};

use crate::audio::{SharedError, env};

mod wire;

use wire::{Message, Reader, UNSET, Writer, command};

pub const SERVER_LIMIT: Duration = Duration::from_secs(5);

const COOKIE_LENGTH: usize = 256;
const MAX_PENDING_MESSAGES: usize = 256;
const MAX_PENDING_BYTES: usize = 16 * 1024 * 1024;

const BYTES_PER_SAMPLE: usize = size_of::<f32>();

/// How much audio the server collects before sending it.
const FRAGMENT_MS: u32 = 32;

/// How much of a sound must have reached the server before it starts.
const PREBUFFER_MS: u32 = 50;

/// A microphone or a speaker, as the server knows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Device {
    /// Unique, and stable over a restart, but not meant for people.
    pub name: String,
    pub description: String,
    /// Records what a speaker plays.
    pub monitor: bool,
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} ({})", self.description, self.name)
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Direction {
    Capture,
    Playback,
}

/// Find the device the configuration asks for: the one with that internal
/// name, or else the first with that text in its name or description.
///
/// `previous` wins over others that fit equally well. Monitors are left out.
/// Returns every candidate, best first.
pub fn matching<'d>(
    devices: &'d [Device],
    wanted: &str,
    previous: Option<&str>,
) -> Vec<&'d Device> {
    let real = || devices.iter().filter(|d| !d.monitor);
    if let Some(exact) = real().find(|d| d.name == wanted) {
        return vec![exact];
    }
    let mut found: Vec<&Device> = real()
        .filter(|d| d.description.contains(wanted) || d.name.contains(wanted))
        .collect();
    found.sort_by_key(|d| Some(d.name.as_str()) != previous);
    found
}

struct Server {
    paths: Vec<PathBuf>,
    cookie: Vec<u8>,
    cookie_paths: Vec<PathBuf>,
}

static SERVER: LazyLock<Result<Server, SharedError>> =
    LazyLock::new(|| Server::discover().map_err(SharedError::from));

impl Server {
    fn discover() -> Result<Self> {
        let vars = [
            "PULSE_SERVER",
            "PULSE_RUNTIME_PATH",
            "XDG_RUNTIME_DIR",
            "PULSE_COOKIE",
            "XDG_CONFIG_HOME",
            "HOME",
        ]
        .map(|name| (name, env::var(name)));
        let env = |name: &str| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .and_then(|(_, value)| value.clone())
        };
        // SAFETY: getuid takes no arguments and has no preconditions.
        let uid = unsafe { libc::getuid() };
        let machine_id = ["/etc/machine-id", "/var/lib/dbus/machine-id"]
            .into_iter()
            .find_map(|path| {
                let id = std::fs::read_to_string(path).ok()?;
                let id = id.trim();
                (!id.is_empty()).then(|| id.to_owned())
            });
        let (cookie, cookie_paths) = cookie(env)?;
        Ok(Self {
            paths: socket_paths(env, uid, machine_id.as_deref())?,
            cookie,
            cookie_paths,
        })
    }
}

/// A connection to the sound server, used for one stream at most.
pub struct Connection {
    socket: UnixStream,
    sequence: u32,
    /// Requests fail when they have not been answered by then.
    deadline: Instant,
    /// Received, but not yet a whole frame.
    buffer: Vec<u8>,
    /// Messages that came while a request waited for its answer.
    pending: VecDeque<Message>,
    record_channel: Option<u32>,
}

impl Connection {
    /// Connect and authenticate within the sound server setup budget.
    pub fn open() -> Result<Self, SetupError> {
        Self::connect_with(|_| Ok(()))
    }

    /// Expose the socket before authentication so a worker can be interrupted.
    pub fn open_with(on_connect: impl FnOnce(&UnixStream) -> Result<()>) -> Result<Self> {
        Ok(Self::connect_with(on_connect)?)
    }

    fn connect_with(
        on_connect: impl FnOnce(&UnixStream) -> Result<()>,
    ) -> Result<Self, SetupError> {
        let server = SERVER
            .as_ref()
            .map_err(|e| SetupError::from(anyhow::Error::from(e.clone())))?;
        let deadline = Instant::now() + SERVER_LIMIT;
        let mut failures = Vec::new();
        for path in &server.paths {
            match connect(path) {
                Ok(socket) => {
                    on_connect(&socket)?;
                    let connection = Self::handshake(socket, &server.cookie, deadline)
                        .map_err(|e| {
                            e.context(format!(
                                "The sound server at {} did not let us in (cookie paths tried: {:?})",
                                path.display(), server.cookie_paths
                            ))
                        })?;
                    info!(socket = %path.display(), "Connected to the sound server");
                    return Ok(connection);
                }
                Err(e) => failures.push(format!("{}: {e}", path.display())),
            }
        }
        Err(SetupError::new(
            SetupCause::NoServer,
            anyhow::anyhow!(
                "No PulseAudio or PipeWire (pipewire-pulse) server found. Tried {}",
                failures.join("; ")
            ),
        ))
    }

    fn handshake(socket: UnixStream, cookie: &[u8], deadline: Instant) -> Result<Self, SetupError> {
        let mut connection = Self {
            socket,
            sequence: 0,
            deadline,
            buffer: Vec::new(),
            pending: VecDeque::new(),
            record_channel: None,
        };
        // The flags for shared memory stay off, so audio comes over the socket.
        let reply = connection.request(command::AUTH, |w| w.u32(wire::VERSION).blob(cookie))?;
        let version = Reader(&reply).u32()? & 0xffff;
        if version < wire::VERSION {
            return Err(anyhow::anyhow!(
                "The sound server is too old: its protocol version is {version}"
            )
            .into());
        }
        let pid = std::process::id().to_string();
        connection.request(command::SET_CLIENT_NAME, |w| {
            w.properties(&[
                ("application.name", "røst"),
                ("application.process.id", &pid),
                ("application.process.binary", "rost"),
            ])
        })?;
        Ok(connection)
    }

    pub fn set_deadline(&mut self, limit: Duration) {
        self.deadline = Instant::now() + limit;
    }

    /// For shutting the socket down from another thread, which ends any wait.
    pub fn socket(&self) -> Result<UnixStream> {
        self.socket
            .try_clone()
            .context("Failed to duplicate the socket to the sound server")
    }

    pub fn devices(&mut self, direction: Direction) -> Result<Vec<Device>, SetupError> {
        let command = match direction {
            Direction::Capture => command::GET_SOURCE_INFO_LIST,
            Direction::Playback => command::GET_SINK_INFO_LIST,
        };
        let reply = self.request(command, Ok)?;
        Ok(parse_devices(&reply, direction)?)
    }

    /// The device with this name, which a stream was just connected to.
    fn device(&mut self, direction: Direction, name: Option<String>) -> Result<Device, SetupError> {
        let name = name.context("The sound server has no device to use")?;
        Ok(self
            .devices(direction)?
            .into_iter()
            .find(|d| d.name == name)
            .with_context(|| format!("{name} disappeared while it was being opened"))?)
    }

    /// Start recording mono audio at `rate`, from `source` or else from the one
    /// the server chooses. Read it with `next`. Returns where it comes from.
    pub fn record(&mut self, source: Option<&str>, rate: u32) -> Result<Device, SetupError> {
        let fragment = bytes_in(FRAGMENT_MS, rate);
        // Corked at first, so that nothing is heard from the wrong device.
        let reply = self.request(command::CREATE_RECORD_STREAM, |w| {
            w.mono_float(rate)
                .u32(UNSET)
                .string(source)
                .u32(UNSET) // longest queue in the server
                .bool(true) // corked
                .u32(fragment)
                // Remapping, remixing and converting are all wanted.
                .bools(&[false; 5])
                .bool(source.is_some()) // end rather than move to another device
                .bools(&[false; 2]) // variable rate, peak detection
                .bool(true) // let the fragment size decide the device's latency
                .properties(&[("media.name", "Dictation")])
                .map(|w| w.u32(UNSET).bool(false)) // not one program's sound
        })?;
        let mut values = Reader(&reply);
        let channel = values.u32()?;
        values.u32()?; // the stream's index in the server
        values.u32()?; // longest queue
        let granted = values.u32()?;
        if granted != fragment {
            debug!(fragment, granted, "The sound server chose a fragment size");
        }
        values.expect_mono_float(rate)?;
        values.index()?; // Source index precedes the source name used for device lookup.
        let device = self.device(Direction::Capture, values.string()?)?;
        if let Some(source) = source
            && device.name != source
        {
            return Err(anyhow::anyhow!(
                "The sound server recorded from {} instead of {source}",
                device.name
            )
            .into());
        }
        if device.monitor {
            return Err(SetupError::new(
                SetupCause::NotAMicrophone,
                anyhow::anyhow!(
                    "The sound server's default is not a microphone but {:?}, which records what the \
             computer plays. Connect a microphone, or name one as input_device",
                    device.description
                ),
            ));
        }
        self.record_channel = Some(channel);
        self.request(command::CORK_RECORD_STREAM, |w| {
            Ok(w.u32(channel).bool(false))
        })?;
        Ok(device)
    }

    /// Wait for recorded audio until `deadline`, as little endian f32. `None`
    /// means that the time is up.
    ///
    /// It is an error when the recording is over, or what comes next does not
    /// follow what came before: the stream was ended, suspended, or moved to
    /// another device. PulseAudio moves streams to a monitor when the last
    /// microphone is unplugged, and that one would be heard as if it spoke.
    pub fn recorded(&mut self, deadline: Instant) -> Result<Option<Vec<u8>>> {
        while let Some(message) = self.next(deadline)? {
            match message {
                Message::Audio { channel, bytes } => {
                    ensure!(
                        self.record_channel == Some(channel),
                        "The sound server sent audio for the wrong recording channel"
                    );
                    return Ok(Some(bytes));
                }
                Message::Command { command, body, .. } => match command {
                    command::RECORD_STREAM_KILLED => {
                        bail!("The sound server ended the recording")
                    }
                    command::RECORD_STREAM_MOVED => {
                        let mut values = Reader(&body);
                        values.u32()?;
                        values.u32()?;
                        let name = values.string()?.unwrap_or_default();
                        bail!("The sound server moved the recording to {name}")
                    }
                    command::RECORD_STREAM_SUSPENDED => {
                        let mut values = Reader(&body);
                        values.u32()?;
                        if values.bool()? {
                            bail!("The sound server suspended the microphone");
                        }
                    }
                    _ => debug!(command, "Ignored a message from the sound server"),
                },
            }
        }
        Ok(None)
    }

    /// Play mono f32 samples and return when they have been heard. `None` is the
    /// server's default speaker.
    /// The routed sink is set once the server identifies it, even if playback later fails.
    pub fn play(
        &mut self,
        sink: Option<&str>,
        samples: &[f32],
        rate: u32,
        routed_sink: &mut Option<String>,
    ) -> Result<()> {
        *routed_sink = None;
        let length =
            u32::try_from(std::mem::size_of_val(samples)).context("The sound is too long")?;
        let reply = self.request(command::CREATE_PLAYBACK_STREAM, |w| {
            w.mono_float(rate)
                .u32(UNSET)
                .string(sink)
                .u32(UNSET) // longest queue in the server
                .bool(false) // corked
                .u32(UNSET) // how much to keep in it
                .u32(bytes_in(PREBUFFER_MS, rate).min(length))
                .u32(UNSET) // smallest request
                .u32(0) // not synchronized with another stream
                .full_volume()
                .bools(&[false; 5])
                .bool(sink.is_some()) // end rather than move to another device
                .bools(&[false; 3]) // variable rate, muted, adjusted latency
                .properties(&[("media.name", "Wake sound")])
                // The volume above does not count, so the server uses the one it
                // remembers for røst.
                .map(|w| w.bools(&[false; 2]))
        })?;
        let mut values = Reader(&reply);
        let channel = values.u32()?;
        values.u32()?;
        let mut allowed = values.u32()? as usize;
        values.u32()?; // maximum buffer length
        values.u32()?; // target buffer length
        values.u32()?; // prebuffer length
        values.u32()?; // minimum request length
        values.expect_mono_float(rate)?;
        values.index()?; // sink index
        *routed_sink = values.string()?;
        let audio: Vec<u8> = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        let mut rest = audio.as_slice();
        let mut drain = None;
        loop {
            let (now, later) = rest.split_at(allowed.min(rest.len()));
            if !now.is_empty() {
                self.send(&wire::audio_frame(channel, now)?)?;
                allowed -= now.len();
                rest = later;
            }
            if rest.is_empty() && drain.is_none() {
                drain = Some(
                    self.send_command(command::DRAIN_PLAYBACK_STREAM, |w| Ok(w.u32(channel)))?,
                );
            }
            let message = self
                .next(self.deadline)?
                .context("The sound server did not play the sound in time")?;
            let Message::Command {
                command,
                sequence,
                body,
            } = message
            else {
                continue;
            };
            match command {
                command::REPLY if Some(sequence) == drain => return Ok(()),
                command::ERROR if Some(sequence) == drain => return Err(refusal(&body).into()),
                command::PLAYBACK_STREAM_KILLED => bail!("The sound server ended the sound"),
                command::REQUEST => {
                    let mut values = Reader(&body);
                    values.u32()?;
                    allowed += values.u32()? as usize;
                }
                _ => {}
            }
        }
    }

    /// The next message, or `None` if there is none before `deadline`.
    fn next(&mut self, deadline: Instant) -> Result<Option<Message>> {
        match self.pending.pop_front() {
            Some(message) => Ok(Some(message)),
            None => self.receive(deadline),
        }
    }

    fn receive(&mut self, deadline: Instant) -> Result<Option<Message>> {
        loop {
            if let Some(message) = wire::take_frame(&mut self.buffer)? {
                return Ok(Some(message));
            }
            let Some(left) = time_left(deadline) else {
                return Ok(None);
            };
            self.socket.set_read_timeout(Some(left))?;
            let mut chunk = [0; 16 * 1024];
            match self.socket.read(&mut chunk) {
                Ok(0) => bail!("The sound server closed the connection"),
                Ok(n) => self.buffer.extend(&chunk[..n]),
                Err(e) if is_retry(&e) => {}
                Err(e) => return Err(e).context("Lost the connection to the sound server"),
            }
        }
    }

    fn send(&mut self, mut bytes: &[u8]) -> Result<()> {
        while !bytes.is_empty() {
            let left = time_left(self.deadline).context("The sound server takes no data")?;
            self.socket.set_write_timeout(Some(left))?;
            match self.socket.write(bytes) {
                Ok(n) => bytes = &bytes[n..],
                Err(e) if is_retry(&e) => {}
                Err(e) => return Err(e).context("Lost the connection to the sound server"),
            }
        }
        Ok(())
    }

    fn send_command(
        &mut self,
        command: u32,
        values: impl FnOnce(Writer) -> Result<Writer>,
    ) -> Result<u32> {
        let sequence = self.sequence;
        self.sequence += 1;
        self.send(&values(Writer::new(command, sequence))?.into_frame()?)?;
        Ok(sequence)
    }

    /// Send a command and wait for its answer. Other messages are kept for
    /// `next`, in order.
    fn request(
        &mut self,
        command: u32,
        values: impl FnOnce(Writer) -> Result<Writer>,
    ) -> Result<Vec<u8>, SetupError> {
        let expected = self.send_command(command, values)?;
        loop {
            let message = self
                .receive(self.deadline)?
                .context("The sound server does not answer")?;
            match message {
                Message::Command {
                    command: command::REPLY,
                    sequence,
                    body,
                } if sequence == expected => return Ok(body),
                Message::Command {
                    command: command::ERROR,
                    sequence,
                    body,
                } if sequence == expected => return Err(refusal(&body)),
                // Before uncorking, no capture audio belongs to the caller.
                Message::Audio { .. } if self.record_channel.is_none() => {}
                other => {
                    if self.pending.len() >= MAX_PENDING_MESSAGES
                        || message_bytes(&other)
                            + self.pending.iter().map(message_bytes).sum::<usize>()
                            > MAX_PENDING_BYTES
                    {
                        return Err(anyhow::anyhow!(
                            "Too many messages queued while waiting for the sound server"
                        )
                        .into());
                    }
                    self.pending.push_back(other);
                }
            }
        }
    }
}

fn message_bytes(message: &Message) -> usize {
    match message {
        Message::Audio { bytes, .. } | Message::Command { body: bytes, .. } => bytes.len(),
    }
}

fn time_left(deadline: Instant) -> Option<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|left| !left.is_zero())
}

/// Not a failure: the time may be up, which the caller finds out by itself.
fn is_retry(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
    )
}

fn bytes_in(milliseconds: u32, rate: u32) -> u32 {
    const BYTES: u32 = 4;
    rate / 1000 * milliseconds * BYTES
}

/// The samples in `bytes`, leaving the start of one that is not whole.
pub fn take_samples(bytes: &mut Vec<u8>, count: usize) -> Vec<f32> {
    let count = count.min(bytes.len() / BYTES_PER_SAMPLE);
    let taken: Vec<u8> = bytes.drain(..count * BYTES_PER_SAMPLE).collect();
    let (samples, _rest) = taken.as_chunks::<BYTES_PER_SAMPLE>();
    samples.iter().map(|s| f32::from_le_bytes(*s)).collect()
}

/// A refusal from the PulseAudio protocol. NOENTITY is also used for missing devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    AccessDenied,
    InvalidArgument,
    NoSuchEntity,
    ConnectionRefused,
    Timeout,
    BadState,
    TooLarge,
    NotSupported,
    Busy,
    Other(u32),
}

impl Refusal {
    fn from_code(code: u32) -> Self {
        match code {
            1 => Self::AccessDenied,
            3 => Self::InvalidArgument,
            5 => Self::NoSuchEntity,
            6 => Self::ConnectionRefused,
            8 => Self::Timeout,
            15 => Self::BadState,
            18 => Self::TooLarge,
            19 => Self::NotSupported,
            26 => Self::Busy,
            code => Self::Other(code),
        }
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (code, meaning) = match *self {
            Self::AccessDenied => (1, "access denied"),
            Self::InvalidArgument => (3, "invalid argument"),
            Self::NoSuchEntity => (5, "no such device"),
            Self::ConnectionRefused => (6, "connection refused"),
            Self::Timeout => (8, "timeout"),
            Self::BadState => (15, "bad state"),
            Self::TooLarge => (18, "too large"),
            Self::NotSupported => (19, "not supported"),
            Self::Busy => (26, "device busy"),
            Self::Other(code) => (code, "see the error codes of PulseAudio"),
        };
        write!(f, "The sound server refused: {meaning} ({code})")
    }
}

impl std::error::Error for Refusal {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SetupCause {
    NoServer,
    Refused(Refusal),
    NotAMicrophone,
    Io(ErrorKind),
}

#[derive(Debug)]
pub(crate) struct SetupError {
    pub cause: Option<SetupCause>,
    detail: anyhow::Error,
}

impl SetupError {
    fn new(cause: SetupCause, detail: anyhow::Error) -> Self {
        Self {
            cause: Some(cause),
            detail,
        }
    }

    pub fn context(mut self, message: impl fmt::Display + Send + Sync + 'static) -> Self {
        self.detail = self.detail.context(message);
        self
    }
}

impl From<anyhow::Error> for SetupError {
    fn from(detail: anyhow::Error) -> Self {
        // Socket and wire helpers use anyhow. Classify OS failures as they enter setup.
        let cause = detail
            .downcast_ref::<std::io::Error>()
            .map(|e| SetupCause::Io(e.kind()));
        Self { cause, detail }
    }
}

impl fmt::Display for SetupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.detail, f)
    }
}

impl std::error::Error for SetupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.detail.source()
    }
}

fn refusal(body: &[u8]) -> SetupError {
    match Reader(body).u32() {
        Ok(code) => {
            let refusal = Refusal::from_code(code);
            SetupError::new(SetupCause::Refused(refusal), refusal.into())
        }
        Err(error) => error.into(),
    }
}

fn parse_devices(reply: &[u8], direction: Direction) -> Result<Vec<Device>> {
    let mut values = Reader(reply);
    let mut devices = Vec::new();
    while !values.is_empty() {
        values.u32()?; // index
        let name = values.string()?.context("A device without a name")?;
        let description = values.string()?.unwrap_or_else(|| name.clone());
        values.format()?;
        values.u32()?; // module
        values.skip_volume()?;
        values.bool()?; // muted
        // A microphone names the speaker it monitors, if any. A speaker names
        // its own monitor here.
        let related = values.index()?;
        values.string()?;
        values.skip_time()?;
        values.string()?; // driver
        values.u32()?; // flags
        values.skip_properties()?;
        values.skip_time()?;
        devices.push(Device {
            name,
            description,
            monitor: matches!(direction, Direction::Capture) && related.is_some(),
        });
    }
    Ok(devices)
}

/// Without waiting: a server that hangs stops accepting connections, and a
/// normal call would then wait for as long as it does.
fn connect(path: &PathBuf) -> std::io::Result<UnixStream> {
    use socket2::{Domain, SockAddr, Socket, Type};
    use std::os::fd::AsRawFd;
    let socket = Socket::new(Domain::UNIX, Type::STREAM, None)?;
    // So that the kernel tells the server who we are with everything we send.
    // PulseAudio lets the same user in by that, without a cookie, but only
    // asks for it once it has accepted, after our first message may be sent.
    let yes: libc::c_int = 1;
    // SAFETY: a valid descriptor, and an option whose value is an int.
    let set = unsafe {
        libc::setsockopt(
            socket.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PASSCRED,
            (&raw const yes).cast(),
            libc::socklen_t::try_from(size_of::<libc::c_int>()).unwrap_or(4),
        )
    };
    if set != 0 {
        return Err(std::io::Error::last_os_error());
    }
    socket.set_nonblocking(true)?;
    socket.connect(&SockAddr::unix(path)?)?;
    socket.set_nonblocking(false)?;
    Ok(OwnedFd::from(socket).into())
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
        let bytes = std::fs::read(&path)
            .with_context(|| format!("Cannot read PULSE_COOKIE at {}", path.display()))?;
        ensure!(
            bytes.len() == COOKIE_LENGTH,
            "PULSE_COOKIE at {} has {} bytes, expected {COOKIE_LENGTH}",
            path.display(),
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
        let bytes = std::fs::read(&path);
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
pub mod tests;
