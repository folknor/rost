//! Products of decoder rows, including the tiled vocabulary projection.
use super::*;
use crate::pool::Tile;

/// Rows that go through a single product together. The more there are, the less often the weights are
/// read from memory.
const LINEAR_BLOCK: usize = 48;

impl Compute {
    /// The product of every row of `input` with every row of the weights, plus bias.
    ///
    /// `out` is `[input rows][weight rows]`. With quantized weights the input is quantized too, and
    /// has to be in the range given at [`crate::kernels::Matrix`].
    pub fn linear(&self, layer: &Linear, input: Rows<'_>, out: &mut [f32], epilogue: Epilogue) {
        let rows = layer.weight.rows();
        assert_eq!(Some(out.len()), input.count().checked_mul(rows));
        self.for_blocks(out, rows, LINEAR_BLOCK, &|first, out| {
            let input = input.slice(first, out.len() / rows);
            self.product(layer, input, out, epilogue);
        });
    }

    /// [`Self::linear`] for one block of rows.
    pub(crate) fn product(
        &self,
        layer: &Linear,
        input: Rows<'_>,
        out: &mut [f32],
        epilogue: Epilogue,
    ) {
        let weight = &layer.weight;
        assert_eq!(input.width(), weight.cols());
        assert_eq!(Some(out.len()), input.count().checked_mul(weight.rows()));
        match self.bind(layer) {
            Product::Scalar(product) => product.linear(input, out, epilogue),
            Product::Vector(product) => product.linear(input, out, epilogue),
        }
    }
}

/// Blocks of q5_0 weights unpacked at a time, for a single panel: 9 KiB.
const INTEGER_DEPTH: usize = 32;

impl Compute {
    pub(crate) fn vector_product<'a>(&'a self, layer: &'a Linear) -> Option<VectorProduct<'a>> {
        match self.bind(layer) {
            Product::Scalar(_) => None,
            Product::Vector(product) => Some(product),
        }
    }
}

impl VectorProduct<'_> {
    pub(crate) fn pool(&self) -> &crate::pool::Pool {
        self.pool
    }

    pub(crate) fn rows(self) -> usize {
        self.layer.weight.rows()
    }

    pub(crate) fn reductions(self) -> VectorIsa {
        self.isa
    }

    /// The products of a few input rows. The threads divide the rows of the weights.
    pub(in crate::kernels) fn linear(self, input: Rows<'_>, out: &mut [f32], epilogue: Epilogue) {
        let Self {
            pool, isa, layer, ..
        } = self;
        let rows = layer.weight.rows();
        self.prepared(input, |panel, task| {
            /// Ranges per thread where threads take the next one as they get done, so that one that
            /// is late leaves little to wait for. In a region each has its own from the start.
            const SPARE: usize = 4;
            let ranges = if pool.in_region() {
                pool.threads()
            } else {
                SPARE * pool.threads()
            };
            let some = rows.div_ceil(panel).div_ceil(ranges) * panel;
            pool.for_each_tile(out, rows, (input.count(), some), &|_, first, out| {
                let finish = Finish {
                    isa,
                    layer,
                    epilogue,
                    first,
                    out,
                };
                task(finish);
            });
        });
    }

    /// Reuse the normal product kernels, but let the search consume fixed
    /// vocabulary ranges as each finishes. Quantize the input only once.
    pub(crate) fn logits<T: Send>(
        self,
        input: Rows<'_>,
        tiles: &mut [T],
        consume: impl Fn(usize, &mut T, &dyn Fn(usize, &mut [f32])) + Sync,
    ) {
        let Self {
            pool, isa, layer, ..
        } = self;
        assert_eq!(layer.weight.cols(), input.width());
        self.prepared(input, |panel, task| {
            pool.for_each_chunk(tiles, 1, &|i, tile| {
                consume(i, &mut tile[0], &|first, data| {
                    let width = data.len() / input.count();
                    assert!(first.is_multiple_of(panel) && width <= layer.weight.rows() - first);
                    let mut out = Tile::dense(data, width);
                    assert_eq!(out.rows(), input.count());
                    task(Finish {
                        isa,
                        layer,
                        epilogue: Epilogue::Store,
                        first,
                        out: &mut out,
                    });
                });
            });
        });
    }

    fn prepared(self, input: Rows<'_>, spread: impl FnOnce(usize, &Task<'_>)) {
        let Self { isa, panels, .. } = self;
        match panels {
            Panels::F32(weights) => {
                spread(LINE, &|to| floats(weights.lines(), input, to));
            }
            Panels::Q5_0(groups) => {
                InputBlock::with_rows(isa, input, |blocks| {
                    spread(GROUP, &|to| {
                        integers(groups, BlockRows::new(blocks, input.width()), to);
                    });
                });
            }
        }
    }
}

type Task<'a> = dyn Fn(Finish<'_, '_>) + Sync + 'a;

/// Where the products of some rows of weights go, and what becomes of them.
struct Finish<'a, 'b> {
    isa: VectorIsa,
    layer: &'a Linear,
    epilogue: Epilogue,
    /// The first of the rows of weights.
    first: usize,
    out: &'a mut Tile<'b, f32>,
}

impl Finish<'_, '_> {
    /// Takes the sums of one panel, which begins at row `at` of the weights.
    fn panel<const N: usize>(&mut self, at: usize, sums: &[[f32; N]]) {
        let skip = at - self.first;
        let count = N.min(self.out.cols() - skip);
        let bias = self.layer.bias.as_deref().map(|bias| &bias[at..][..count]);
        for (i, sums) in sums.iter().enumerate() {
            let out = &mut self.out.row(i)[skip..][..count];
            micro::finish(self.isa, &sums[..count], bias, self.epilogue, out);
        }
    }

    /// The first row of each panel.
    fn panels(&self, size: usize) -> impl Iterator<Item = usize> + use<> {
        (self.first..self.first + self.out.cols()).step_by(size)
    }
}

fn floats(weights: &[Line], input: Rows<'_>, mut to: Finish<'_, '_>) {
    let cols = input.width();
    buffer::with_floats(input.count() * LINE, |sums| {
        let (sums, _) = sums.as_chunks_mut::<LINE>();
        for at in to.panels(LINE) {
            let panel = &weights[at / LINE * cols..][..cols];
            sums.fill([0.0; LINE]);
            for (i, panel) in panel.chunks(FLOAT_DEPTH).enumerate() {
                let input = input.columns(i * FLOAT_DEPTH, panel.len());
                micro::float_products(to.isa, input, panel, sums);
            }
            to.panel(at, sums);
        }
    });
}

fn integers(groups: &[Packed], inputs: BlockRows<'_>, mut to: Finish<'_, '_>) {
    let per_row = inputs.per_row.count();
    buffer::with_floats(inputs.data.len() / per_row * GROUP, |sums| {
        let (sums, _) = sums.as_chunks_mut::<GROUP>();
        let packed = sums.len() <= micro::PACKED_INPUTS;
        for at in to.panels(GROUP) {
            let panel = &groups[at / GROUP * per_row..][..per_row];
            if packed {
                micro::packed_products(to.isa, inputs.data, panel, sums);
                to.panel(at, sums);
                continue;
            }
            sums.fill([0.0; GROUP]);
            for (i, packed) in panel.chunks(INTEGER_DEPTH).enumerate() {
                let skip = i * INTEGER_DEPTH;
                buffer::with_groups(packed.len(), |groups| {
                    micro::unpack(to.isa, packed, groups);
                    micro::integer_products(
                        to.isa,
                        inputs.starting_at(0, Blocks(skip)),
                        groups,
                        sums,
                    );
                });
            }
            to.panel(at, sums);
        }
    });
}
