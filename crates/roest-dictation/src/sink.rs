//! Optional output must never stall audio or the driver. Each destination
//! has its own budget and worker. Only shutdown waits for pending writes.

use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::JoinHandle;

use crossbeam_channel::Sender;

pub(crate) struct Sink<T> {
    queue: Arc<Queue<T>>,
    worker: Option<JoinHandle<()>>,
}

struct Queue<T> {
    send: Sender<Option<T>>,
    lost: AtomicUsize,
}

impl<T> Queue<T> {
    fn offer(&self, item: T) -> bool {
        let fits = self.send.try_send(Some(item)).is_ok();
        if !fits {
            self.lost.fetch_add(1, Ordering::Relaxed);
        }
        fits
    }
}

impl<T: Send + 'static> Sink<T> {
    pub(crate) fn start(
        name: &str,
        capacity: usize,
        mut write: impl FnMut(T) + Send + 'static,
        mut report: impl FnMut(usize) + Send + 'static,
    ) -> io::Result<Self> {
        let (send, receive) = crossbeam_channel::bounded(capacity);
        let queue = Arc::new(Queue {
            send,
            lost: AtomicUsize::new(0),
        });
        let reader = Arc::clone(&queue);
        let worker = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                while let Ok(item) = receive.recv() {
                    let lost = reader.lost.swap(0, Ordering::Relaxed);
                    if lost > 0 {
                        report(lost);
                    }
                    let Some(item) = item else { break };
                    write(item);
                }
            })?;
        Ok(Self {
            queue,
            worker: Some(worker),
        })
    }

    pub(crate) fn offer(&self, item: T) {
        self.queue.offer(item);
    }
}

impl<T> Drop for Sink<T> {
    fn drop(&mut self) {
        // The global tracing subscriber outlives the command, so closing
        // the last producer cannot signal the end of the log.
        self.queue.send.send(None).ok();
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            drop(writeln!(io::stderr(), "An output worker panicked"));
        }
    }
}

// Log lines not yet written. Static, since a signal handler is given nothing
// but the signal's number. There is only ever one log.
static UNWRITTEN: AtomicUsize = AtomicUsize::new(0);

/// The log of a program that listens. The lines before an abrupt end are the
/// ones that explain it, so a panic waits for them, as `signals.rs` does before
/// a forced exit.
pub(crate) fn log() -> io::Result<Sink<Vec<u8>>> {
    let log = Sink::start(
        "log",
        256,
        |line: Vec<u8>| {
            drop(io::stderr().write_all(&line));
            UNWRITTEN.fetch_sub(1, Ordering::SeqCst);
        },
        |lost| drop(writeln!(io::stderr(), "WARN Dropped {lost} log events")),
    )?;
    let print = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| {
        settle();
        print(panic);
    }));
    Ok(log)
}

/// Give the log thread up to a fifth of a second to write what waits. Normally
/// it needs far less, and with a blocked stderr no time would be enough. Takes
/// no lock and allocates nothing, so a signal handler can call it. It counts its
/// waits and reads no clock, since a handler could not be given another one.
pub(crate) fn settle() {
    for _ in 0..20 {
        if UNWRITTEN.load(Ordering::SeqCst) == 0 {
            return;
        }
        // SAFETY: poll is signal-safe, and without descriptors it only waits.
        unsafe { libc::poll(std::ptr::null_mut(), 0, 10) };
    }
}

pub(crate) struct LogWriter(Arc<Queue<Vec<u8>>>);

impl Sink<Vec<u8>> {
    pub(crate) fn writer(&self) -> impl Fn() -> LogWriter + use<> {
        let queue = Arc::clone(&self.queue);
        move || LogWriter(Arc::clone(&queue))
    }
}

impl Write for LogWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        // tracing_subscriber formats each event before calling write_all.
        // Counted first, or the thread could write it before it counts.
        UNWRITTEN.fetch_add(1, Ordering::SeqCst);
        if !self.0.offer(bytes.to_vec()) {
            UNWRITTEN.fetch_sub(1, Ordering::SeqCst);
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn capture(level: tracing::Level, run: impl FnOnce()) -> String {
    let (read, write) = io::pipe().expect("log pipe");
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_max_level(level)
        .with_writer(Arc::new(write))
        .finish();
    tracing::subscriber::with_default(subscriber, run);
    io::read_to_string(read).expect("captured log")
}

#[cfg(test)]
mod tests {
    use super::*;

    // The only test that counts log lines, since the count is shared.
    #[test]
    fn settling_waits_for_a_slow_log_but_not_for_a_stuck_one() {
        let (resume, blocked) = crossbeam_channel::bounded::<()>(1);
        let sink = Sink::start(
            "test",
            4,
            move |_: Vec<u8>| {
                blocked.recv_timeout(crate::TEST_TIMEOUT * 2).ok();
                UNWRITTEN.fetch_sub(1, Ordering::SeqCst);
            },
            |_| {},
        )
        .expect("thread");
        let mut writer = sink.writer()();
        writer.write_all(b"last words").expect("queued");
        // Only a lower bound, well below the full wait, since a busy machine makes it longer.
        let started = std::time::Instant::now();
        settle();
        assert!(started.elapsed() >= std::time::Duration::from_millis(100));
        assert_eq!(UNWRITTEN.load(Ordering::SeqCst), 1);
        resume.send(()).expect("log thread");
        crate::wait_until(|| UNWRITTEN.load(Ordering::SeqCst) == 0);
        settle();
    }

    #[test]
    fn a_stalled_sink_counts_loss_and_drains_in_order() {
        let (started, waiting) = crossbeam_channel::bounded(1);
        let (resume, blocked) = crossbeam_channel::bounded(1);
        let (sent, items) = crossbeam_channel::bounded(3);
        let (lost, counts) = crossbeam_channel::bounded(1);
        let sink = Sink::start(
            "test",
            1,
            move |item| {
                if item == 1 {
                    started.send(()).expect("waiting");
                    blocked
                        .recv_timeout(crate::TEST_TIMEOUT * 2)
                        .expect("resume");
                }
                sent.send(item).expect("item");
            },
            move |count| lost.send(count).expect("count"),
        )
        .expect("thread");
        sink.offer(1);
        waiting.recv_timeout(crate::TEST_TIMEOUT).expect("blocked");
        sink.offer(2);
        sink.offer(3);
        sink.offer(4);
        resume.send(()).expect("release");
        let lost = counts.recv_timeout(crate::TEST_TIMEOUT).expect("loss");
        assert_eq!(lost, 2);
        sink.offer(5);
        drop(sink);
        assert_eq!(items.try_iter().collect::<Vec<_>>(), [1, 2, 5]);
    }
}
