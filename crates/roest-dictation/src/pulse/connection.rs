use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tracing::info;

use super::discover::Server;
use super::wire::{self, Command, Message, Reader, Sequence, Writer};
use super::{SERVER_LIMIT, SetupCause, SetupError, refusal};

const MAX_PENDING_MESSAGES: usize = 256;
const MAX_PENDING_BYTES: usize = 16 * 1024 * 1024;

/// A connection to the sound server, used for one stream at most.
#[derive(Debug)]
pub struct Connection {
    socket: UnixStream,
    sequence: Sequence,
    /// Received, but not yet a whole frame.
    buffer: Vec<u8>,
    /// Messages that came while a request waited for its answer.
    pending: VecDeque<Message>,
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
        let server = Server::discover()?;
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

    pub(super) fn handshake(
        socket: UnixStream,
        cookie: &[u8],
        deadline: Instant,
    ) -> Result<Self, SetupError> {
        let mut connection = Self {
            socket,
            sequence: Sequence(0),
            buffer: Vec::new(),
            pending: VecDeque::new(),
        };
        // The flags for shared memory stay off, so audio comes over the socket.
        let reply = connection.request(deadline, Command::Auth, |w| {
            w.u32(wire::VERSION).blob(cookie)
        })?;
        let version = Reader(&reply).u32()? & 0xffff;
        if version < wire::VERSION {
            return Err(anyhow::anyhow!(
                "The sound server is too old: its protocol version is {version}"
            )
            .into());
        }
        let pid = std::process::id().to_string();
        connection.request(deadline, Command::SetClientName, |w| {
            w.properties(&[
                ("application.name", "røst"),
                ("application.process.id", &pid),
                ("application.process.binary", "rost"),
            ])
        })?;
        Ok(connection)
    }

    /// For shutting the socket down from another thread, which ends any wait.
    pub(super) fn socket(&self) -> Result<UnixStream> {
        self.socket
            .try_clone()
            .context("Failed to duplicate the socket to the sound server")
    }

    /// The next message, or `None` if there is none before `deadline`.
    pub(super) fn next(&mut self, deadline: Instant) -> Result<Option<Message>> {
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

    pub(super) fn send(&mut self, deadline: Instant, mut bytes: &[u8]) -> Result<()> {
        while !bytes.is_empty() {
            let left = time_left(deadline).context("The sound server takes no data")?;
            self.socket.set_write_timeout(Some(left))?;
            match self.socket.write(bytes) {
                Ok(n) => bytes = &bytes[n..],
                Err(e) if is_retry(&e) => {}
                Err(e) => return Err(e).context("Lost the connection to the sound server"),
            }
        }
        Ok(())
    }

    pub(super) fn send_command(
        &mut self,
        deadline: Instant,
        command: Command,
        values: impl FnOnce(Writer) -> Result<Writer>,
    ) -> Result<Sequence> {
        let sequence = self.sequence;
        self.sequence.0 += 1;
        self.send(
            deadline,
            &values(Writer::new(command, sequence))?.into_frame()?,
        )?;
        Ok(sequence)
    }

    /// Send a command and wait for its answer. Other messages are kept for
    /// `next`, in order.
    pub(super) fn request(
        &mut self,
        deadline: Instant,
        command: Command,
        values: impl FnOnce(Writer) -> Result<Writer>,
    ) -> Result<Vec<u8>, SetupError> {
        let expected = self.send_command(deadline, command, values)?;
        // During setup only control messages belong to the future stream.
        self.wait_reply(deadline, expected, |message| {
            matches!(message, Message::Command { .. })
        })
    }

    pub(super) fn wait_reply(
        &mut self,
        deadline: Instant,
        expected: Sequence,
        keep: impl Fn(&Message) -> bool,
    ) -> Result<Vec<u8>, SetupError> {
        loop {
            let message = self
                .receive(deadline)?
                .context("The sound server does not answer")?;
            match message {
                Message::Command {
                    command: Command::Reply,
                    sequence,
                    body,
                } if sequence == expected => return Ok(body),
                Message::Command {
                    command: Command::Error,
                    sequence,
                    body,
                } if sequence == expected => return Err(refusal(&body)),
                other if !keep(&other) => {}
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
