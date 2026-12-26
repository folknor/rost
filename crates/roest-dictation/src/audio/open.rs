//! Discovery can block even before there is a socket to shut down.
//! Hand the uncorked recording back to the main thread.

use super::reader::Reader;
use super::*;

impl Capture {
    pub(super) fn start(
        input: DeviceChoice,
        previous: Option<pulse::DeviceName>,
        stop: &Stop,
    ) -> Result<(Self, Device), OpenError> {
        Self::read(
            move |interrupt| {
                let mut connection = Connection::open_with(|socket| interrupt.register(socket))?;
                let source = devices::choose(
                    &mut connection,
                    Direction::Capture,
                    &input,
                    previous.as_ref(),
                )?;
                Ok((connection, source))
            },
            stop,
            CaptureTiming::DEFAULT,
        )
    }

    /// Goes by the clock of the connection.
    pub(super) fn read(
        connect: impl FnOnce(&pulse::Interrupt) -> Result<(Connection, Target), OpenError>
        + Send
        + 'static,
        stop: &Stop,
        timing: CaptureTiming,
    ) -> Result<(Self, Device), OpenError> {
        let (setup, ready) = crossbeam_channel::bounded(1);
        let socket = Arc::clone(&stop.microphone);
        let interrupt = Arc::clone(&socket);
        let main = std::thread::current();
        let _setup_thread = std::thread::Builder::new()
            .name("audio-setup".into())
            .spawn(move || {
                let opened = connect(&interrupt).and_then(|(connection, source)| {
                    // The baseline precedes even audio queued before the uncork reply. A system
                    // that cannot tell of a suspend fails here, before the microphone is opened.
                    let baseline = connection.clock().read().map_err(pulse::SetupError::from)?;
                    let (recording, device) = connection
                        .record(&source)
                        .map_err(|e| e.context("Failed to open the microphone"))?;
                    Ok((recording, device, baseline.asleep))
                });
                let result = opened.map(|(recording, device, baseline)| {
                    (Reader::new(recording, timing, baseline), device)
                });
                drop(setup.send(result));
                drop(setup);
                main.unpark();
            })
            .context("Failed to spawn the audio capture thread")
            .map_err(pulse::SetupError::from)?;
        let (reader, device) = match wait_for(&ready, stop, clock::park) {
            Waited::Received(result) => result.inspect_err(|_| socket.finish(|| {}))?,
            Waited::Stopped => {
                // Close the socket and detach. Discovery or logging may still be blocked.
                socket.stop();
                return Err(pulse::SetupError::from(anyhow::anyhow!("Capture stopped")).into());
            }
            Waited::Disconnected => {
                socket.finish(|| {});
                let error = anyhow::anyhow!("Capture setup panicked");
                return Err(pulse::SetupError::from(error).into());
            }
        };
        Ok((Self { reader, socket }, device))
    }
}
