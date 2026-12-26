use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::sync::{Mutex, MutexGuard};

use anyhow::{Context, Result, ensure};

/// A stop before authentication either prevents registration or closes the
/// registered socket. No lock is taken while moving audio or logging.
#[derive(Default)]
pub(crate) struct Interrupt(Mutex<State>);

#[derive(Default)]
struct State {
    stopping: bool,
    socket: Option<UnixStream>,
}

impl Interrupt {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn register(&self, socket: &UnixStream) -> Result<()> {
        let socket = socket
            .try_clone()
            .context("Duplicate the sound server socket")?;
        let mut state = self.state();
        ensure!(!state.stopping, "Audio stopped");
        state.socket = Some(socket);
        Ok(())
    }

    pub fn stop(&self) {
        let socket = {
            let mut state = self.state();
            state.stopping = true;
            state.socket.take()
        };
        if let Some(socket) = socket {
            socket.shutdown(Shutdown::Both).ok();
        }
    }

    pub fn finish(&self, report: impl FnOnce()) {
        let stopping = {
            let mut state = self.state();
            state.socket = None;
            state.stopping
        };
        if !stopping {
            report();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_during_discovery_prevents_late_registration() -> Result<()> {
        let interrupt = Interrupt::default();
        let (socket, _peer) = UnixStream::pair()?;
        interrupt.stop();
        assert!(interrupt.register(&socket).is_err());
        Ok(())
    }
}
