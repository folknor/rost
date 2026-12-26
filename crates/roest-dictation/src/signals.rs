//! Ctrl+C and SIGTERM.
//!
//! The first one while røst listens asks for an orderly stop, which finishes the
//! text being typed and closes the WAV dump. Any other ends the process at once,
//! by that same signal. So a shell sees 130 or 143 as usual, and a service
//! manager that stopped røst while it was starting counts that as a clean stop,
//! which an exit code of 143 would not be. It first gives log lines that wait to
//! be written a fifth of a second, since they may say why someone lost patience.

use std::io::Read;
use std::os::fd::IntoRawFd;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use anyhow::{Context, Result};

use crate::Stop;

// Static, since a signal handler is given nothing but the signal's number.
static WAKE: AtomicI32 = AtomicI32::new(-1);
static LISTENING: AtomicBool = AtomicBool::new(false);

// During startup and file commands there is no capture loop to wake.
// During capture only the first signal waits for typing and WAV close.
// Never take a Rust lock or run exit hooks in the emergency path.
extern "C" fn interrupt(signal: libc::c_int) {
    if LISTENING.swap(false, Ordering::SeqCst) {
        let fd = WAKE.load(Ordering::SeqCst);
        // SAFETY: The socket stays open for the process lifetime. Only
        // one byte ever goes into it. write is signal-safe.
        unsafe {
            let errno = libc::__errno_location();
            let saved = *errno;
            let sent = libc::write(fd, b"x".as_ptr().cast(), 1);
            *errno = saved;
            if sent == 1 {
                return;
            }
        }
    }
    // Atomics and poll only, so signal-safe and over soon even if stderr is stuck.
    crate::sink::settle();
    // SAFETY: All of these are signal-safe, and the set is initialized before
    // it is read. Termination needs no cleanup or working stderr.
    unsafe {
        libc::signal(signal, libc::SIG_DFL);
        // It is blocked for as long as its own handler runs.
        let mut own = std::mem::MaybeUninit::<libc::sigset_t>::uninit();
        libc::sigemptyset(own.as_mut_ptr());
        libc::sigaddset(own.as_mut_ptr(), signal);
        libc::pthread_sigmask(libc::SIG_UNBLOCK, own.as_ptr(), std::ptr::null_mut());
        libc::raise(signal);
        // The first process of a container is spared by the default action.
        libc::_exit(128 + signal)
    }
}

pub(crate) fn install(stop: &Stop) -> Result<()> {
    let (mut reader, writer) = UnixStream::pair().context("Failed to prepare for signals")?;
    let stop = stop.clone();
    let _shutdown_thread = std::thread::Builder::new()
        .name("shutdown".into())
        .spawn(move || {
            let mut byte = [0];
            // A broken wake socket also makes capture unsafe to continue.
            drop(reader.read_exact(&mut byte));
            stop.request();
        })
        .context("Failed to start shutdown thread")?;
    WAKE.store(writer.into_raw_fd(), Ordering::SeqCst);
    for signal in [libc::SIGINT, libc::SIGTERM] {
        // SAFETY: Linux signal installs this process-lifetime C handler
        // with SA_RESTART. No handler accesses thread-owned Rust state.
        if unsafe { libc::signal(signal, interrupt as *const () as libc::sighandler_t) }
            == libc::SIG_ERR
        {
            return Err(std::io::Error::last_os_error()).context("Failed to set signal handler");
        }
    }
    Ok(())
}

/// From now on the first signal asks for an orderly stop.
pub(crate) fn listening() {
    LISTENING.store(true, Ordering::SeqCst);
}
