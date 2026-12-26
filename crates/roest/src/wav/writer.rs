use std::fs::File;
use std::io::{self, BufWriter, Seek, Write};
use std::sync::Arc;

use super::{MAX_MONO_SAMPLES, wav_header};
use crate::audio::{check, to_pcm16};

/// A 16 kHz mono PCM-16 recording. Finalizes the header on drop, on a write
/// failure or at the RIFF size limit. Call `finish` to check for errors.
pub struct Writer(Recording<File>);

struct Recording<F: RecordingFile> {
    state: State<F>,
    samples_written: u32,
}

enum State<F: Write> {
    Open(BufWriter<F>),
    Full,
    Failed(WriteFailure),
}

/// A failure retained across calls to the writer. For a write followed by
/// a failed repair, both errors are available through [`io::Error::get_ref`]
/// by downcasting to this type.
#[derive(Clone, Debug)]
pub struct WriteFailure {
    pub primary: Arc<io::Error>,
    pub repair: Option<Arc<io::Error>>,
}

impl WriteFailure {
    fn report(&self) -> io::Error {
        if self.repair.is_none()
            && let Some(code) = self.primary.raw_os_error()
        {
            return io::Error::from_raw_os_error(code);
        }
        io::Error::new(self.primary.kind(), self.clone())
    }
}

impl std::fmt::Display for WriteFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.primary)?;
        if let Some(repair) = &self.repair {
            write!(
                f,
                " (WAV repair also failed: {})",
                crate::diagnostic::chain(repair.as_ref())
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for WriteFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        // The outer io::Error already displays the primary error. Both
        // original io::Errors remain accessible through get_ref().
        self.primary.source()
    }
}

trait RecordingFile: Write + Seek {
    fn truncate(&mut self, len: u64) -> io::Result<()>;
}

impl RecordingFile for File {
    fn truncate(&mut self, len: u64) -> io::Result<()> {
        self.set_len(len)
    }
}

impl Writer {
    /// Start a new recording in an empty file.
    pub fn new(mut file: File) -> io::Result<Self> {
        if file.metadata()?.len() != 0 || file.stream_position()? != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected an empty file at offset zero",
            ));
        }
        // Write it twice. A file opened for appending puts the second after the first,
        // and could never get its real header at the end.
        file.write_all(&wav_header(0))?;
        file.rewind()?;
        file.write_all(&wav_header(0))?;
        if file.stream_position()? != 44 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot overwrite WAV header",
            ));
        }
        Ok(Self(Recording {
            state: State::Open(BufWriter::new(file)),
            samples_written: 0,
        }))
    }

    /// Append up to the RIFF limit and return the total sample count. At
    /// `MAX_MONO_SAMPLES` the file is closed and further samples are ignored.
    ///
    /// Full scale is the most a file can hold, so what is louder is cut off there. If a
    /// sample that would be written is not audio, see [`check`](crate::audio::check),
    /// nothing of the call is. The error is then an [`io::ErrorKind::InvalidInput`]
    /// with a [`NotAudio`](crate::audio::NotAudio), and the recording can go on.
    pub fn write_samples(&mut self, samples: &[f32]) -> io::Result<u32> {
        self.0.write_samples(samples)
    }

    /// Close the recording and return the number of complete samples.
    pub fn finish(mut self) -> io::Result<u32> {
        self.0.finalize(None)?;
        Ok(self.0.samples_written)
    }
}

impl<F: RecordingFile> Recording<F> {
    fn write_samples(&mut self, samples: &[f32]) -> io::Result<u32> {
        let writer = match &mut self.state {
            State::Open(writer) => writer,
            State::Full => return Ok(self.samples_written),
            State::Failed(error) => return Err(error.report()),
        };
        let remaining = (MAX_MONO_SAMPLES - self.samples_written) as usize;
        let count = remaining.min(samples.len());
        check(&samples[..count]).map_err(|bad| io::Error::new(io::ErrorKind::InvalidInput, bad))?;
        for &s in &samples[..count] {
            if let Err(e) = writer.write_all(&to_pcm16(s).to_le_bytes()) {
                return self.finalize(Some(e)).map(|()| self.samples_written);
            }
        }
        self.samples_written += u32::try_from(count).map_err(io::Error::other)?;
        if self.samples_written == MAX_MONO_SAMPLES {
            self.finalize(None)?;
        }
        Ok(self.samples_written)
    }

    fn finalize(&mut self, failure: Option<io::Error>) -> io::Result<()> {
        let mut writer = match std::mem::replace(&mut self.state, State::Full) {
            State::Open(writer) => writer,
            State::Full => return Ok(()),
            State::Failed(error) => {
                let report = error.report();
                self.state = State::Failed(error);
                return Err(report);
            }
        };
        let failure = failure.or_else(|| writer.flush().err());
        // Never retry buffered bytes after sizing the header to the file.
        let (mut file, _) = writer.into_parts();
        if let Some(error) = failure {
            let repair = self.recover(&mut file).err();
            return self.failed(error, repair);
        }
        self.write_header(&mut file)
            .or_else(|error| self.failed(error, None))
    }

    fn failed(&mut self, primary: io::Error, repair: Option<io::Error>) -> io::Result<()> {
        let failure = WriteFailure {
            primary: Arc::new(primary),
            repair: repair.map(Arc::new),
        };
        let report = failure.report();
        self.state = State::Failed(failure);
        Err(report)
    }

    fn recover(&mut self, file: &mut F) -> io::Result<()> {
        let header_len = wav_header(0).len() as u64;
        let samples = file.seek(io::SeekFrom::End(0))?.saturating_sub(header_len) / 2;
        self.samples_written = u32::try_from(samples.min(u64::from(MAX_MONO_SAMPLES)))
            .map_err(std::io::Error::other)?;
        file.truncate(header_len + 2 * u64::from(self.samples_written))?;
        self.write_header(file)
    }

    fn write_header(&self, file: &mut F) -> std::io::Result<()> {
        file.rewind()?;
        file.write_all(&wav_header(self.samples_written))
    }
}

impl<F: RecordingFile> Drop for Recording<F> {
    fn drop(&mut self) {
        self.finalize(None).ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::TestFolder;
    use std::path::PathBuf;

    struct Fixture(TestFolder);

    impl Fixture {
        fn path(&self) -> PathBuf {
            self.0.path().join("dump.wav")
        }
    }

    fn recording(name: &str) -> io::Result<(Fixture, Writer)> {
        let fixture = Fixture(TestFolder::new(name)?);
        let file = File::create_new(fixture.path())?;
        Ok((fixture, Writer::new(file)?))
    }

    #[test]
    fn dump_finalizes_at_the_riff_limit() -> io::Result<()> {
        let (fixture, mut dump) = recording("limit")?;
        // Simulate the preceding samples without writing a multi-gigabyte fixture.
        dump.0.samples_written = MAX_MONO_SAMPLES - 1;
        dump.write_samples(&[1.0, -1.0])?;
        assert!(matches!(dump.0.state, State::Full));
        dump.write_samples(&[0.0])?;
        let bytes = crate::input::read(&fixture.path(), 46)?;
        assert_eq!(bytes.len(), 46);
        assert_eq!(bytes[4..8], (u32::MAX - 1).to_le_bytes());
        assert_eq!(bytes[40..44], (MAX_MONO_SAMPLES * 2).to_le_bytes());
        assert_eq!(bytes[44..], i16::MAX.to_le_bytes());
        Ok(())
    }

    #[test]
    fn what_is_not_audio_is_refused_and_the_recording_goes_on() -> io::Result<()> {
        use crate::audio::{NotAudio, values};

        let (fixture, mut dump) = recording("not-audio")?;
        dump.write_samples(&values::AUDIO)?;
        for bad in values::NOT_AUDIO {
            let error = dump.write_samples(&[0.5, bad]).expect_err("not audio");
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            let cause = error.get_ref().and_then(|e| e.downcast_ref::<NotAudio>());
            assert_eq!(cause, Some(&NotAudio { at: 1 }));
        }
        dump.write_samples(&[0.5])?;
        let count = dump.finish()?;
        let samples = crate::wav::read(&fixture.path()).map_err(io::Error::other)?;
        assert_eq!(samples.len(), count as usize);
        let written = values::AUDIO.iter().chain(&[0.5]);
        let expected: Vec<_> = written
            .map(|&s| crate::audio::from_pcm16(to_pcm16(s)))
            .collect();
        assert_eq!(samples, expected);

        // What is past the limit would not be written, so it does not matter.
        let (_fixture, mut dump) = recording("not-audio-past-the-limit")?;
        dump.0.samples_written = MAX_MONO_SAMPLES - 1;
        let written = dump.write_samples(&[0.5, f32::NAN])?;
        assert_eq!(written, MAX_MONO_SAMPLES);
        assert_eq!(dump.write_samples(&[f32::NAN])?, MAX_MONO_SAMPLES);
        Ok(())
    }

    #[test]
    fn dump_recovers_complete_samples_after_a_partial_write() -> io::Result<()> {
        let (fixture, mut dump) = recording("partial")?;
        let State::Open(writer) = &mut dump.0.state else {
            return Err(io::Error::other("expected open dump"));
        };
        writer.get_mut().write_all(&[0xff, 0x7f, 0xaa])?;
        dump.write_samples(&[-1.0])?;
        assert!(dump.0.finalize(Some(io::Error::other("write"))).is_err());
        assert!(dump.write_samples(&[]).is_err());
        assert!(dump.finish().is_err());

        let bytes = crate::input::read(&fixture.path(), 46)?;
        assert_eq!(bytes.len(), 46);
        assert_eq!(bytes[..44], wav_header(1));
        let samples = crate::wav::read(&fixture.path()).map_err(io::Error::other)?;
        assert_eq!(samples, [crate::audio::from_pcm16(i16::MAX)]);
        assert_eq!(bytes[44..], i16::MAX.to_le_bytes());
        Ok(())
    }

    #[test]
    fn reject_append_and_displaced_cursor() -> io::Result<()> {
        let (fixture, writer) = recording("position")?;
        writer.finish()?;
        assert!(Writer::new(File::options().write(true).open(fixture.path())?).is_err());
        let mut file = File::create(fixture.path())?;
        file.seek(io::SeekFrom::Start(1))?;
        assert!(Writer::new(file).is_err());
        assert!(Writer::new(File::options().append(true).open(fixture.path())?).is_err());
        Ok(())
    }

    struct Fault(&'static str);

    impl Write for Fault {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes.len() == 44 {
                Err(io::Error::other("header"))
            } else {
                Err(io::Error::other("write"))
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::other("flush"))
        }
    }

    impl Seek for Fault {
        fn seek(&mut self, pos: io::SeekFrom) -> io::Result<u64> {
            if self.0 == "seek" {
                return Err(io::Error::other("seek"));
            }
            Ok(if pos == io::SeekFrom::End(0) { 47 } else { 0 })
        }
    }

    impl RecordingFile for Fault {
        fn truncate(&mut self, len: u64) -> io::Result<()> {
            assert_eq!(len, 46);
            if self.0 == "truncate" {
                return Err(io::Error::other("truncate"));
            }
            Ok(())
        }
    }

    #[test]
    fn failures_survive_repair_and_later_calls() {
        for repair in ["seek", "truncate", "header"] {
            for primary in ["write", "flush"] {
                let mut dump = Recording {
                    state: State::Open(BufWriter::with_capacity(1, Fault(repair))),
                    samples_written: 0,
                };
                let first = if primary == "write" {
                    dump.write_samples(&[0.0]).map(drop)
                } else {
                    dump.finalize(None)
                };
                let error = first.expect_err("injected failure");
                let detail = error
                    .get_ref()
                    .and_then(|e| e.downcast_ref::<WriteFailure>())
                    .expect("both errors");
                assert_eq!(detail.primary.to_string(), primary);
                assert_eq!(detail.repair.as_ref().expect("repair").to_string(), repair);
                let message = error.to_string();
                assert!(message.starts_with(primary));
                assert!(message.contains(repair));
                assert_eq!(
                    dump.write_samples(&[]).expect_err("failed").to_string(),
                    message
                );
                assert_eq!(
                    dump.finalize(None).expect_err("failed").to_string(),
                    message
                );
            }
        }
    }
}
