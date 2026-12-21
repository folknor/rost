use std::fs::File;
use std::io::{self, BufWriter, Seek, Write};

use super::{MAX_MONO_SAMPLES, PCM_FULL_SCALE, wav_header};

/// A 16 kHz mono PCM-16 recording. Finalizes the header on drop, on a write
/// failure or at the RIFF size limit. Call `finish` to check for errors.
pub struct Writer {
    writer: Option<BufWriter<File>>,
    samples_written: u32,
}

impl Writer {
    /// Start a new recording in an empty file.
    pub fn new(mut file: File) -> io::Result<Self> {
        file.write_all(&wav_header(0))?;
        Ok(Self {
            writer: Some(BufWriter::new(file)),
            samples_written: 0,
        })
    }

    /// Append up to the RIFF limit and return the total sample count. At
    /// `MAX_MONO_SAMPLES` the file is closed and further samples are ignored.
    pub fn write_samples(&mut self, samples: &[f32]) -> io::Result<u32> {
        let Some(writer) = &mut self.writer else {
            return Ok(self.samples_written);
        };
        let remaining = (MAX_MONO_SAMPLES - self.samples_written) as usize;
        let count = remaining.min(samples.len());
        for &s in &samples[..count] {
            let scaled = (s.clamp(-1.0, 1.0) * PCM_FULL_SCALE).round();
            #[allow(clippy::cast_possible_truncation)]
            let pcm = scaled.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            if let Err(e) = writer.write_all(&pcm.to_le_bytes()) {
                self.finalize(true)?;
                return Err(e);
            }
        }
        self.samples_written += u32::try_from(count).map_err(io::Error::other)?;
        if self.samples_written == MAX_MONO_SAMPLES {
            self.finalize(false)?;
        }
        Ok(self.samples_written)
    }

    /// Close the recording and return the number of complete samples.
    pub fn finish(mut self) -> io::Result<u32> {
        self.finalize(false)?;
        Ok(self.samples_written)
    }

    fn finalize(&mut self, write_failed: bool) -> io::Result<()> {
        let Some(mut writer) = self.writer.take() else {
            return Ok(());
        };
        let flushed = if write_failed { Ok(()) } else { writer.flush() };
        // Discard buffered PCM after a failure. A retry could add samples
        // after the header has been sized to what actually reached disk.
        let (mut file, _) = writer.into_parts();
        if write_failed || flushed.is_err() {
            self.recover(&mut file)?;
        } else {
            self.write_header(&mut file)?;
        }
        flushed
    }

    fn recover(&mut self, file: &mut File) -> std::io::Result<()> {
        let header_len = wav_header(0).len() as u64;
        let samples = file.metadata()?.len().saturating_sub(header_len) / 2;
        self.samples_written = u32::try_from(samples.min(u64::from(MAX_MONO_SAMPLES)))
            .map_err(std::io::Error::other)?;
        file.set_len(header_len + 2 * u64::from(self.samples_written))?;
        self.write_header(file)
    }

    fn write_header(&self, file: &mut File) -> std::io::Result<()> {
        file.rewind()?;
        file.write_all(&wav_header(self.samples_written))
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.finalize(false).ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct Fixture(PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            std::fs::remove_file(&self.0).ok();
        }
    }

    fn recording(name: &str) -> io::Result<(Fixture, Writer)> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(format!("{name}-{}.wav", std::process::id()));
        let file = File::create_new(&path)?;
        Ok((Fixture(path), Writer::new(file)?))
    }

    #[test]
    fn dump_finalizes_at_the_riff_limit() -> io::Result<()> {
        let (path, mut dump) = recording("limit")?;
        // Simulate the preceding samples without writing a multi-gigabyte fixture.
        dump.samples_written = MAX_MONO_SAMPLES - 1;
        dump.write_samples(&[1.0, -1.0])?;
        assert!(dump.writer.is_none());
        dump.write_samples(&[0.0])?;
        let bytes = std::fs::read(&path.0)?;
        assert_eq!(bytes.len(), 46);
        assert_eq!(bytes[4..8], (u32::MAX - 1).to_le_bytes());
        assert_eq!(bytes[40..44], (MAX_MONO_SAMPLES * 2).to_le_bytes());
        assert_eq!(bytes[44..], i16::MAX.to_le_bytes());
        Ok(())
    }

    #[test]
    fn dump_recovers_complete_samples_after_a_partial_write() -> io::Result<()> {
        let (path, mut dump) = recording("partial")?;
        let writer = dump.writer.as_mut().expect("dump is open");
        writer.get_mut().write_all(&[0xff, 0x7f, 0xaa])?;
        dump.write_samples(&[-1.0])?;
        dump.finalize(true)?;

        let bytes = std::fs::read(&path.0)?;
        assert_eq!(bytes.len(), 46);
        assert_eq!(bytes[..44], wav_header(1));
        assert_eq!(bytes[44..], i16::MAX.to_le_bytes());
        Ok(())
    }
}
