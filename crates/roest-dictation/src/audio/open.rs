//! The capture thread opens its own connection. The listener waits for
//! setup or Stop, even while discovery has yet to find a socket.

use super::*;

impl Capture {
    pub(super) fn start(
        input: DeviceChoice,
        previous: Option<pulse::DeviceName>,
        shutdown: &AtomicBool,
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
            shutdown,
            CaptureTiming::DEFAULT,
            capture_time,
        )
    }

    pub(super) fn read(
        connect: impl FnOnce(&pulse::Interrupt) -> Result<(Connection, Target), OpenError>
        + Send
        + 'static,
        shutdown: &AtomicBool,
        timing: CaptureTiming,
        clock: impl Fn() -> Result<CaptureTime> + Send + 'static,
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
                    // The baseline precedes even audio queued before the uncork reply.
                    let baseline = clock().map_err(pulse::SetupError::from)?;
                    let (recording, device) = connection
                        .record(&source)
                        .map_err(|e| e.context("Failed to open the microphone"))?;
                    Ok((recording, device, baseline))
                });
                let (mut recording, device, baseline) = match opened {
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
                let end = read_audio(&mut recording, &sender, &main, timing, baseline, clock);
                drop(sender);
                main.unpark();
                end
            })
            .context("Failed to spawn the audio capture thread")
            .map_err(pulse::SetupError::from)?;
        let device = loop {
            if shutdown.load(Ordering::SeqCst) {
                // Close the socket and detach. Discovery or logging may still be blocked.
                socket.stop();
                return Err(pulse::SetupError::from(anyhow::anyhow!("Capture stopped")).into());
            }
            match ready.try_recv() {
                Ok(result) => break result?,
                Err(TryRecvError::Empty) => std::thread::park_timeout(NO_AUDIO_TIMEOUT),
                Err(TryRecvError::Disconnected) => {
                    let error = anyhow::anyhow!("Capture setup panicked");
                    return Err(pulse::SetupError::from(error).into());
                }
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
