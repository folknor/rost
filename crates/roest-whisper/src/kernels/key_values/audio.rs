use super::*;
use crate::pool::Pool;
use crate::{Cancel, Error, Result};

/// How a cache keeps its keys and values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CacheFormat {
    #[default]
    F32,
    /// Rounded to the upper 16 bits of their `f32`, bfloat16, to halve what attention reads. The
    /// vector kernels keep them so, and widen them back exactly as they read; the scalar kernels keep
    /// the rounded values as `f32`. Every kernel sees the same values, and the arithmetic on them is
    /// as with [`CacheFormat::F32`].
    ///
    /// Meant for the keys and values of the audio, which every step of the decoder reads in full.
    Bf16,
}

impl CacheFormat {
    /// Check the actual projection, excluding padding and old positions.
    /// At the midpoint between the last finite bf16 and infinity, ties round up.
    pub(in crate::kernels) fn keeps_finite(self, row: &[f32]) -> bool {
        let limit = match self {
            Self::F32 => f32::INFINITY,
            Self::Bf16 => f32::from_bits(0x7f7f_8000),
        };
        row.iter().fold(true, |ok, x| ok & (x.abs() < limit))
    }
}

/// One layer of decoder cross-attention, replaced for each encoded window.
#[derive(Debug)]
pub struct AudioCache(Cache<AudioData>);

#[derive(Debug)]
enum AudioData {
    Floats(Buffer),
    Rounded(Buffer),
    Bf16(Vec<Bf16Line>),
}

impl AudioData {
    fn format(&self) -> CacheFormat {
        match self {
            Self::Floats(_) => CacheFormat::F32,
            Self::Rounded(_) | Self::Bf16(_) => CacheFormat::Bf16,
        }
    }
}

impl Storage for AudioData {
    fn initialize(&mut self, elements: Elements) {
        match self {
            Self::Floats(data) | Self::Rounded(data) => data.grow(elements.0),
            Self::Bf16(data) => {
                let Lines(lines) = elements.lines();
                if data.len() < lines {
                    data.resize(lines, Bf16Line::default());
                }
            }
        }
    }
}

impl Compute {
    /// Reserve the keys and values for up to `capacity` audio positions.
    pub fn audio_cache(&self, request: CacheShape, format: CacheFormat) -> AudioCache {
        let shape = Shape::new(self.isa().layout(), request.heads, request.state);
        AudioCache(Cache::new(shape, request.capacity, |size| {
            match (format, shape.layout) {
                (CacheFormat::F32, _) => AudioData::Floats(Buffer::reserved(size.0)),
                (CacheFormat::Bf16, Layout::Rows) => AudioData::Rounded(Buffer::reserved(size.0)),
                (CacheFormat::Bf16, Layout::Panels) => {
                    AudioData::Bf16(Vec::with_capacity(size.lines().0))
                }
            }
        }))
    }
}

impl AudioCache {
    #[cfg(test)]
    pub(crate) fn bits(&self) -> Vec<u32> {
        match self.source() {
            Source::Rows(rows) => rows.iter().map(|x| x.to_bits()).collect(),
            Source::Floats(lines) => lines
                .iter()
                .flat_map(|line| line.0.map(f32::to_bits))
                .collect(),
            Source::Bf16(lines) => lines.iter().flat_map(|line| line.0).collect(),
        }
    }

    /// Every query sees the entire encoded window.
    pub fn all(&self, queries: usize) -> Run<'_> {
        assert!(!self.is_empty());
        Run {
            shape: &self.0.shape,
            source: self.source(),
            len: self.len(),
            queries,
            seen: Seen::First(self.len()),
        }
    }

    pub(crate) fn fits(&self, compute: &Compute, request: CacheShape, format: CacheFormat) -> bool {
        self.0.shape.fits(compute, request)
            && self.0.capacity >= request.capacity
            && self.format() == format
    }

    pub(in crate::kernels) fn format(&self) -> CacheFormat {
        self.0.data.format()
    }

    pub(in crate::kernels) fn shape(&self) -> Shape {
        self.0.shape
    }

    pub fn len(&self) -> usize {
        self.0.len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(in crate::kernels) fn source(&self) -> Source<'_> {
        match &self.0.data {
            AudioData::Floats(data) | AudioData::Rounded(data) => {
                Source::floats(self.shape(), data)
            }
            AudioData::Bf16(data) => Source::Bf16(data),
        }
    }

    /// Replace everything from `first` on. Each row is a key followed by its value.
    pub fn store(&mut self, first: usize, rows: Rows<'_>) {
        let shape = self.shape();
        let write = self.0.begin(first, rows.count());
        match &mut write.cache.data {
            AudioData::Floats(data) => shape.store(data, first, rows),
            AudioData::Rounded(data) => shape.scatter(first, rows, |at, lane, key, value| {
                Head::Rounded(&mut data[at.0..][..shape.part().0]).pair(shape, lane, key, value);
            }),
            AudioData::Bf16(data) => shape.scatter(first, rows, |at, lane, key, value| {
                let part = &mut data[at.lines().0..][..shape.part().lines().0];
                Head::Bf16(part).pair(shape, lane, key, value);
            }),
        }
        write.commit();
    }

    /// Give each worker one head across every chunk, and ask the caller whether to stop
    /// between loops over `per_loop` heads. No layer is visible until all
    /// the workers have returned with finite projections.
    pub(in crate::kernels) fn write_heads(
        caches: &mut [Self],
        count: usize,
        pool: &Pool,
        per_loop: usize,
        cancel: Cancel<'_>,
        project: impl Fn(&mut AudioHead<'_>) + Sync,
    ) -> Result<()> {
        let mut writes = Vec::with_capacity(caches.len());
        for cache in caches {
            // The first window of a length zeroes its storage here, megabytes per layer.
            cancel.check()?;
            writes.push(cache.0.begin(0, count));
        }
        let mut heads = Vec::new();
        for (layer, write) in writes.iter_mut().enumerate() {
            write.split_heads(layer, &mut heads);
        }
        for heads in heads.chunks_mut(per_loop) {
            cancel.check()?;
            pool.for_each_chunk(heads, 1, &|_, dst| project(&mut dst[0]));
        }
        if !heads.iter().all(|head| head.finite) {
            return Err(Error::NonFiniteAudio);
        }
        for write in writes {
            write.commit();
        }
        Ok(())
    }
}

impl Write<'_, AudioData> {
    fn split_heads<'a>(&'a mut self, layer: usize, out: &mut Vec<AudioHead<'a>>) {
        let shape = self.cache.shape;
        assert_eq!(shape.layout, Layout::Panels);
        let format = self.cache.data.format();
        let chunks = shape.chunks(self.end);
        let first = out.len();
        out.extend((0..shape.heads).map(|head| AudioHead {
            layer,
            head,
            shape,
            format,
            finite: true,
            chunks: Vec::with_capacity(chunks),
        }));
        let heads = &mut out[first..];
        match &mut self.cache.data {
            AudioData::Rounded(_) => unreachable!("rounded floats require scalar layout"),
            AudioData::Floats(data) => {
                for chunk in data.chunks_exact_mut(shape.chunk().0).take(chunks) {
                    for (head, part) in heads.iter_mut().zip(chunk.chunks_exact_mut(shape.part().0))
                    {
                        head.chunks.push(Head::Floats(part));
                    }
                }
            }
            AudioData::Bf16(data) => {
                for chunk in data.chunks_exact_mut(shape.chunk_lines().0).take(chunks) {
                    for (head, part) in heads
                        .iter_mut()
                        .zip(chunk.chunks_exact_mut(shape.part().lines().0))
                    {
                        head.chunks.push(Head::Bf16(part));
                    }
                }
            }
        }
    }
}

pub(in crate::kernels) struct AudioHead<'a> {
    pub layer: usize,
    pub head: usize,
    shape: Shape,
    format: CacheFormat,
    finite: bool,
    chunks: Vec<Head<'a>>,
}

impl AudioHead<'_> {
    #[inline(always)]
    pub(in crate::kernels) fn write(
        &mut self,
        position: usize,
        col: usize,
        key: bool,
        row: &[f32],
    ) {
        let slot = self.shape.slot(position);
        self.finite &= self.format.keeps_finite(row);
        self.chunks[slot.chunk].write(self.shape, slot.lane, col, key, row);
    }
}
