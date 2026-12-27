use super::*;
use crate::kernels::stacked::Kv;
use crate::pool::Pool;
use crate::{Cancel, Error, Result};

/// How a cache keeps its keys and values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CacheFormat {
    /// Keep full precision by default. Rounding the whole audio cache added
    /// invented words on dialect clips with both small and medium.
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
    Panels(Vec<Planes<Line>>),
    #[cfg(feature = "bench")]
    Adjacent(Vec<Planes<Adjacent>>),
    Bf16(Vec<Planes<Bf16Line>>),
}

impl AudioData {
    fn format(&self) -> CacheFormat {
        match self {
            Self::Floats(_) | Self::Panels(_) => CacheFormat::F32,
            #[cfg(feature = "bench")]
            Self::Adjacent(_) => CacheFormat::Bf16,
            Self::Rounded(_) | Self::Bf16(_) => CacheFormat::Bf16,
        }
    }
}

enum Destination<'a> {
    Floats(&'a mut Planes<Line>),
    #[cfg(feature = "bench")]
    Adjacent(&'a mut Planes<Adjacent>),
    Bf16(&'a mut Planes<Bf16Line>),
}

impl Destination<'_> {
    fn grow(&mut self, shape: Shape, positions: usize) {
        match self {
            Self::Floats(p) => p.grow(shape, positions),
            #[cfg(feature = "bench")]
            Self::Adjacent(p) => p.grow(shape, positions),
            Self::Bf16(p) => p.grow(shape, positions),
        }
    }

    fn row(&mut self, shape: Shape, position: usize, col: usize, key: bool, row: &[f32]) {
        match self {
            Self::Floats(p) => p.row(shape, position, col, key, row),
            #[cfg(feature = "bench")]
            Self::Adjacent(p) => p.row(shape, position, col, key, row),
            Self::Bf16(p) => p.row(shape, position, col, key, row),
        }
    }
}

impl Storage for AudioData {
    fn pair(&mut self, shape: Shape, head: usize, position: usize, key: &[f32], value: &[f32]) {
        let mut dst = match self {
            Self::Floats(data) => return data.pair(shape, head, position, key, value),
            Self::Rounded(data) => {
                let at = shape.head(head, shape.slot(position)).0;
                return Head::Rounded(&mut data[at..][..shape.part().0]).pair(shape, 0, key, value);
            }
            Self::Panels(data) => Destination::Floats(&mut data[head]),
            #[cfg(feature = "bench")]
            Self::Adjacent(data) => Destination::Adjacent(&mut data[head]),
            Self::Bf16(data) => Destination::Bf16(&mut data[head]),
        };
        dst.row(shape, position, 0, true, key);
        dst.row(shape, position, 0, false, value);
    }

    fn initialize(&mut self, shape: Shape, positions: usize) {
        match self {
            Self::Floats(data) | Self::Rounded(data) => data.initialize(shape, positions),
            Self::Panels(data) => data.iter_mut().for_each(|p| p.grow(shape, positions)),
            #[cfg(feature = "bench")]
            Self::Adjacent(data) => data.iter_mut().for_each(|p| p.grow(shape, positions)),
            Self::Bf16(data) => data.iter_mut().for_each(|p| p.grow(shape, positions)),
        }
    }

    #[cfg(test)]
    fn initialized(&self) -> Elements {
        match self {
            Self::Floats(data) | Self::Rounded(data) => Elements(data.len()),
            Self::Panels(data) => Elements(data.iter().map(Planes::initialized).sum()),
            #[cfg(feature = "bench")]
            Self::Adjacent(data) => Elements(data.iter().map(Planes::initialized).sum()),
            Self::Bf16(data) => Elements(data.iter().map(Planes::initialized).sum()),
        }
    }
}

impl Compute {
    /// Make a cache for the keys and values of up to `capacity` audio positions.
    pub fn audio_cache(&self, request: CacheShape, format: CacheFormat) -> AudioCache {
        let shape = Shape::new(self.isa().layout(), request.heads, request.state);
        AudioCache(Cache::new(shape, request.capacity, |size| {
            match (format, shape.layout) {
                (CacheFormat::F32, Layout::Rows) => AudioData::Floats(Buffer::reserved(size.0)),
                (CacheFormat::Bf16, Layout::Rows) => AudioData::Rounded(Buffer::reserved(size.0)),
                (CacheFormat::F32, Layout::Panels) => AudioData::Panels(
                    (0..shape.heads)
                        .map(|_| Planes::new(shape, request.capacity))
                        .collect(),
                ),
                #[cfg(feature = "bench")]
                (CacheFormat::Bf16, Layout::Panels) if self.experiment.adjacent => {
                    AudioData::Adjacent(
                        (0..shape.heads)
                            .map(|_| Planes::new(shape, request.capacity))
                            .collect(),
                    )
                }
                (CacheFormat::Bf16, Layout::Panels) => AudioData::Bf16(
                    (0..shape.heads)
                        .map(|_| Planes::new(shape, request.capacity))
                        .collect(),
                ),
            }
        }))
    }
}

impl AudioCache {
    /// The keys and values of every position, in the order of the rows they came in.
    #[cfg(test)]
    pub(crate) fn bits(&self) -> Vec<u32> {
        let run = self.all(1);
        (0..self.len())
            .flat_map(|position| run.position(position))
            .map(f32::to_bits)
            .collect()
    }

    /// Elements that are initialized, whether they are visible or not.
    #[cfg(test)]
    pub(super) fn initialized(&self) -> usize {
        self.0.data.initialized().0
    }

    /// Every query sees the entire encoded window.
    pub fn all(&self, queries: usize) -> Run<'_> {
        assert!(!self.is_empty());
        Run {
            shape: &self.0.shape,
            source: self.source(),
            len: self.len(),
            queries,
            seen: Seen::All,
        }
    }

    pub(crate) fn fits(&self, compute: &Compute, request: CacheShape, format: CacheFormat) -> bool {
        #[cfg(feature = "bench")]
        if format == CacheFormat::Bf16
            && self.shape().layout == Layout::Panels
            && matches!(self.0.data, AudioData::Adjacent(_)) != compute.experiment.adjacent
        {
            return false;
        }
        self.0.shape.fits(compute, request)
            && self.0.capacity >= request.capacity
            && self.0.data.format() == format
    }

    fn shape(&self) -> Shape {
        self.0.shape
    }

    pub fn len(&self) -> usize {
        self.0.len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every position, in whole chunks. Lanes after them in the last chunk hold anything.
    fn source(&self) -> Source<'_> {
        let shape = self.shape();
        match &self.0.data {
            AudioData::Floats(data) | AudioData::Rounded(data) => {
                Source::floats(shape, data, self.len())
            }
            AudioData::Panels(data) => Source::Audio(Heads::new(data, shape, self.len())),
            #[cfg(feature = "bench")]
            AudioData::Adjacent(data) => Source::Adjacent(Heads::new(data, shape, self.len())),
            AudioData::Bf16(data) => Source::Bf16(Heads::new(data, shape, self.len())),
        }
    }

    /// Replace everything from `first` on. Each row is a key followed by its value. The engine only
    /// ever replaces whole windows, see [`Self::begin`].
    #[cfg(any(test, feature = "bench"))]
    pub fn store(&mut self, first: usize, rows: Rows<'_>) {
        let mut write = self.0.begin(first, rows.count());
        write.append(rows);
        write.commit();
    }

    /// Hides what `caches` hold, one for each decoder layer, for a window of `positions` to take its
    /// place in all of them.
    pub(crate) fn begin(caches: &mut [Self], positions: usize) -> AudioWrite<'_> {
        AudioWrite {
            writes: caches
                .iter_mut()
                .map(|cache| cache.0.begin(0, positions))
                .collect(),
            taken: 0,
        }
    }
}

/// One window on its way into the caches of all decoder layers. However many products make it, and
/// whichever way each of them goes, the caches show nothing before [`Self::publish`], and then all of it.
#[must_use]
pub(crate) struct AudioWrite<'a> {
    writes: Vec<Write<'a, AudioData>>,
    /// Layers that products have been given.
    taken: usize,
}

impl<'a> AudioWrite<'a> {
    /// The next `layers` layers, as the destination of one stacked product.
    pub(crate) fn next(&mut self, layers: usize) -> AudioLayers<'_, 'a> {
        let first = self.taken;
        self.taken += layers;
        AudioLayers(&mut self.writes[first..self.taken])
    }

    /// Panics, and shows nothing, if a position is missing in any layer.
    pub(crate) fn publish(self) {
        assert!(
            self.writes.iter().all(Write::is_complete),
            "positions are missing"
        );
        for write in self.writes {
            write.commit();
        }
    }
}

/// The destination of one stacked product, which has a key and a value for each of these layers. The
/// layers are numbered as in the product, not as in the decoder.
pub(crate) struct AudioLayers<'w, 'a>(&'w mut [Write<'a, AudioData>]);

impl AudioLayers<'_, '_> {
    fn kv(&self) -> Kv {
        Kv(self.0[0].cache.shape.state())
    }

    /// Columns of the product.
    pub(in crate::kernels) fn width(&self) -> usize {
        self.kv().width() * self.0.len()
    }

    pub(in crate::kernels) fn head_width(&self) -> usize {
        self.0[0].cache.shape.head_width
    }

    /// Positions that every layer needs in all.
    pub(in crate::kernels) fn positions(&self) -> usize {
        self.0[0].end
    }

    /// Writes the next positions, from whole rows of the product.
    pub(in crate::kernels) fn append(&mut self, rows: Rows<'_>) -> Result<()> {
        assert_eq!(rows.width(), self.width());
        let kv = self.kv();
        for (layer, write) in self.0.iter_mut().enumerate() {
            let rows = kv.layer(rows, layer);
            let format = write.cache.data.format();
            if !(0..rows.count()).all(|i| format.keeps_finite(rows.row(i))) {
                return Err(Error::NonFiniteProjection);
            }
            write.append(rows);
        }
        Ok(())
    }

    /// Writes all positions, `N` columns of the product at a time. Each task has one head of one layer
    /// across every chunk. It calls `project` for one strip after another, and does not go on
    /// before a strip has all its positions. The caller is asked whether to stop between loops
    /// over `per_loop` heads.
    pub(in crate::kernels) fn fill<const N: usize>(
        &mut self,
        pool: &Pool,
        per_loop: usize,
        cancel: Cancel<'_>,
        project: impl Fn(&mut AudioStrip<'_, '_, N>) + Sync,
    ) -> Result<()> {
        let mut heads = Vec::new();
        for (layer, write) in self.0.iter_mut().enumerate() {
            write.split_heads(layer, &mut heads);
        }
        for heads in heads.chunks_mut(per_loop) {
            cancel.check()?;
            #[cfg(feature = "bench")]
            crate::bench::stage("audio projection");
            pool.for_each_chunk(heads, 1, &|_, dst| dst[0].fill(&project));
        }
        if !heads.iter().all(|head| head.finite) {
            return Err(Error::NonFiniteProjection);
        }
        for write in &mut *self.0 {
            write.next = write.end;
        }
        Ok(())
    }
}

impl Write<'_, AudioData> {
    fn split_heads<'a>(&'a mut self, layer: usize, out: &mut Vec<AudioHead<'a>>) {
        let shape = self.cache.shape;
        assert_eq!(shape.layout, Layout::Panels);
        let format = self.cache.data.format();
        assert_eq!(self.next, 0);
        let mut push = |(head, dst)| {
            let (key, value) = Kv(shape.state()).head(shape, layer, head);
            out.push(AudioHead {
                columns: [(key, true), (value, false)],
                shape,
                format,
                positions: self.end,
                finite: true,
                dst,
            });
        };
        match &mut self.cache.data {
            AudioData::Floats(_) | AudioData::Rounded(_) => unreachable!("scalar layout"),
            AudioData::Panels(data) => data
                .iter_mut()
                .map(Destination::Floats)
                .enumerate()
                .for_each(&mut push),
            #[cfg(feature = "bench")]
            AudioData::Adjacent(data) => data
                .iter_mut()
                .map(Destination::Adjacent)
                .enumerate()
                .for_each(&mut push),
            AudioData::Bf16(data) => data
                .iter_mut()
                .map(Destination::Bf16)
                .enumerate()
                .for_each(push),
        }
    }
}

/// One head of one layer over the whole window.
struct AudioHead<'a> {
    /// Where its keys and its values begin among the columns of the product, and which are the keys.
    columns: [(usize, bool); 2],
    shape: Shape,
    format: CacheFormat,
    positions: usize,
    finite: bool,
    dst: Destination<'a>,
}

impl<'a> AudioHead<'a> {
    #[inline(always)]
    fn fill<const N: usize>(&mut self, project: &impl Fn(&mut AudioStrip<'_, 'a, N>)) {
        self.dst.grow(self.shape, self.positions);
        let width = self.shape.head_width;
        assert!(width.is_multiple_of(N));
        for (first, key) in self.columns {
            for col in (0..width).step_by(N) {
                let mut strip = AudioStrip {
                    source: first + col,
                    col,
                    key,
                    next: 0,
                    head: self,
                    rows: [[0.0; N]; LINE],
                };
                project(&mut strip);
                assert_eq!(strip.next, strip.head.positions, "positions are missing");
            }
        }
    }
}

/// `N` columns of the keys or the values of one head, for every position in order.
pub(in crate::kernels) struct AudioStrip<'h, 'a, const N: usize> {
    head: &'h mut AudioHead<'a>,
    source: usize,
    col: usize,
    key: bool,
    next: usize,
    rows: [[f32; N]; LINE],
}

impl<const N: usize> AudioStrip<'_, '_, N> {
    /// The first of the columns of the product that belong here.
    pub(in crate::kernels) fn source(&self) -> usize {
        self.source
    }

    #[inline(always)]
    pub(in crate::kernels) fn write(&mut self, position: usize, row: &[f32; N]) {
        // A chunk has lanes after the last position, so this needs its own check.
        assert!(position == self.next && position < self.head.positions);
        let head = &mut *self.head;
        head.finite &= head.format.keeps_finite(row);
        self.next += 1;
        if !N.is_multiple_of(LINE) {
            head.dst.row(head.shape, position, self.col, self.key, row);
            return;
        }
        let lane = position % LINE;
        self.rows[lane] = *row;
        if lane + 1 == LINE || self.next == head.positions {
            self.rows[lane + 1..].fill([0.0; N]);
            let first = position - lane;
            match &mut head.dst {
                Destination::Floats(p) => p.tile(head.shape, first, self.col, self.key, &self.rows),
                #[cfg(feature = "bench")]
                Destination::Adjacent(p) => {
                    p.tile(head.shape, first, self.col, self.key, &self.rows);
                }
                Destination::Bf16(p) => p.tile(head.shape, first, self.col, self.key, &self.rows),
            }
        }
    }
}
