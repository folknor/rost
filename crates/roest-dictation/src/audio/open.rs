//! The capture thread opens its own connection. The listener waits for
//! setup or Stop, even while discovery has yet to find a socket.

use std::ops::ControlFlow;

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
        let (sender, receiver) = crossbeam_channel::bounded(CHANNEL_CHUNKS);
        let (setup, ready) = crossbeam_channel::bounded(1);
        let socket = Arc::new(pulse::Interrupt::default());
        let interrupt = Arc::clone(&socket);
        let main = std::thread::current();
        let thread = std::thread::Builder::new()
            .name("audio-capture".into())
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
                let (recording, device, baseline) = match opened {
                    Ok(opened) => opened,
                    Err(error) => {
                        drop(setup.send(Err(error)));
                        main.unpark();
                        return (Vec::new(), AudioError::Ended);
                    }
                };
                if setup.send(Ok(device)).is_err() {
                    return (Vec::new(), AudioError::Ended);
                }
                drop(setup);
                main.unpark();
                let end = match Reader::new(recording, timing, baseline) {
                    Ok(mut reader) => loop {
                        if let ControlFlow::Break(end) = reader.step(&sender, &main) {
                            break end;
                        }
                    },
                    Err(gap) => (Vec::new(), gap),
                };
                drop(sender);
                main.unpark();
                end
            })
            .context("Failed to spawn the audio capture thread")
            .map_err(pulse::SetupError::from)?;
        let device = match wait_for(&ready, stop, clock::park) {
            Waited::Received(result) => result?,
            Waited::Stopped => {
                // Close the socket and detach. Discovery or logging may still be blocked.
                socket.stop();
                return Err(pulse::SetupError::from(anyhow::anyhow!("Capture stopped")).into());
            }
            Waited::Disconnected => {
                let error = anyhow::anyhow!("Capture setup panicked");
                return Err(pulse::SetupError::from(error).into());
            }
        };
        Ok((
            Self {
                receiver,
                ended: None,
                socket,
                thread: Some(thread),
            },
            device,
        ))
    }
}
