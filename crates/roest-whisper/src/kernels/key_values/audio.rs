use super::*;
use crate::pool::Pool;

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

/// One layer of decoder cross-attention, replaced for each encoded window.
#[derive(Debug)]
pub struct AudioCache(Cache<AudioData>);

#[derive(Debug)]
enum AudioData {
    Floats(Buffer),
    Rounded(Buffer),
    Bf16(Vec<Bf16Line>),
}

impl Storage for AudioData {
    fn initialize(&mut self, elements: usize) {
        match self {
            Self::Floats(data) | Self::Rounded(data) => data.grow(elements),
            Self::Bf16(data) => {
                let lines = elements / LINE;
                if data.len() < lines {
                    data.resize(lines, Bf16Line::default());
                }
            }
        }
    }
}

impl Compute {
    /// Reserve the keys and values for up to `capacity` audio positions.
    pub fn audio_cache(
        &self,
        heads: usize,
        state: usize,
        capacity: usize,
        format: CacheFormat,
    ) -> AudioCache {
        let shape = Shape::new(self.isa().layout(), heads, state);
        AudioCache(Cache::new(shape, capacity, |size| {
            match (format, shape.layout) {
                (CacheFormat::F32, _) => AudioData::Floats(Buffer::reserved(size)),
                (CacheFormat::Bf16, Layout::Rows) => AudioData::Rounded(Buffer::reserved(size)),
                (CacheFormat::Bf16, Layout::Panels) => {
                    AudioData::Bf16(Vec::with_capacity(size / LINE))
                }
            }
        }))
    }
}

impl AudioCache {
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

    pub(crate) fn fits(
        &self,
        compute: &Compute,
        heads: usize,
        state: usize,
        capacity: usize,
        format: CacheFormat,
    ) -> bool {
        let stored = match self.0.data {
            AudioData::Floats(_) => CacheFormat::F32,
            AudioData::Rounded(_) | AudioData::Bf16(_) => CacheFormat::Bf16,
        };
        self.0.shape.fits(compute, heads, state) && self.0.capacity >= capacity && stored == format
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
                Head::Rounded(&mut data[at..][..shape.part()]).pair(shape, lane, key, value);
            }),
            AudioData::Bf16(data) => shape.scatter(first, rows, |at, lane, key, value| {
                let part = &mut data[at / LINE..][..shape.part_lines()];
                Head::Bf16(part).pair(shape, lane, key, value);
            }),
        }
        write.commit();
    }

    /// Give each worker one head across every chunk. No layer is visible
    /// until all the workers have returned.
    pub(in crate::kernels) fn write_heads(
        caches: &mut [Self],
        count: usize,
        pool: &Pool,
        project: impl Fn(usize, &mut AudioHead<'_>) + Sync,
    ) {
        let mut writes: Vec<_> = caches
            .iter_mut()
            .map(|cache| cache.0.begin(0, count))
            .collect();
        let mut heads = Vec::new();
        for write in &mut writes {
            write.split_heads(&mut heads);
        }
        pool.for_each_chunk(&mut heads, 1, &|i, dst| project(i, &mut dst[0]));
        for write in writes {
            write.commit();
        }
    }
}

impl Write<'_, AudioData> {
    fn split_heads<'a>(&'a mut self, out: &mut Vec<AudioHead<'a>>) {
        let shape = self.cache.shape;
        assert_eq!(shape.layout, Layout::Panels);
        let chunks = self.end.div_ceil(LINE);
        let first = out.len();
        out.extend((0..shape.heads).map(|_| AudioHead {
            shape,
            chunks: Vec::with_capacity(chunks),
        }));
        let heads = &mut out[first..];
        match &mut self.cache.data {
            AudioData::Floats(data) | AudioData::Rounded(data) => {
                for chunk in data.chunks_exact_mut(shape.chunk()).take(chunks) {
                    for (head, part) in heads.iter_mut().zip(chunk.chunks_exact_mut(shape.part())) {
                        head.chunks.push(Head::Floats(part));
                    }
                }
            }
            AudioData::Bf16(data) => {
                for chunk in data.chunks_exact_mut(shape.chunk_lines()).take(chunks) {
                    for (head, part) in heads
                        .iter_mut()
                        .zip(chunk.chunks_exact_mut(shape.part_lines()))
                    {
                        head.chunks.push(Head::Bf16(part));
                    }
                }
            }
        }
    }
}

pub(in crate::kernels) struct AudioHead<'a> {
    shape: Shape,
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
        self.chunks[position / LINE].write(self.shape, position % LINE, col, key, row);
    }
}
