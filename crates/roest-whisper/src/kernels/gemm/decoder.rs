//! Products of decoder rows, including the tiled vocabulary projection.
use super::*;
use crate::pool::Tile;

impl Compute {
    /// The product of every row of `input` with every row of the weights, plus bias.
    ///
    /// `out` is `[input rows][weight rows]`. With quantized weights the input is quantized too,
    /// as described at [`crate::kernels::Matrix`].
    pub fn linear(&self, layer: &Linear, input: Rows<'_>, out: &mut [f32], epilogue: Epilogue) {
        let rows = layer.weight.rows();
        assert_eq!(Some(out.len()), input.count().checked_mul(rows));
        self.for_blocks(out, rows, self.schedule.linear_rows, &|first, out| {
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

    /// Add the projection of a GELU layer. When contract reads blocks,
    /// the workers that own the hidden columns also quantize them.
    pub(crate) fn add_hidden(
        &self,
        expand: &Linear,
        contract: &Linear,
        input: Rows<'_>,
        out: &mut [f32],
    ) {
        let hidden = expand.weight.rows();
        assert_eq!(hidden, contract.weight.cols());
        assert_eq!(input.width(), expand.weight.cols());
        if let Some(product) = self.block_product(contract) {
            let expand = self.vector_product(expand).expect("same layout");
            product.add_blocks(input.count(), out, |blocks| {
                expand.gelu_blocks(input, blocks);
            });
        } else {
            buffer::with_floats(input.count() * hidden, |wide| {
                self.product(expand, input, wide, Epilogue::Gelu);
                self.product(contract, Rows::dense(wide, hidden), out, Epilogue::Add);
            });
        }
    }

    pub(in crate::kernels) fn block_product<'a>(
        &'a self,
        layer: &'a Linear,
    ) -> Option<encoder::BlockWeights<'a>> {
        match self.consumer(layer) {
            Consumer::Blocks(w) => Some(w),
            Consumer::Floats(_) => None,
        }
    }

    pub(crate) fn vector_product<'a>(&'a self, layer: &'a Linear) -> Option<VectorProduct<'a>> {
        match self.bind(layer) {
            Product::Scalar(_) => None,
            Product::Vector(product) => Some(product),
        }
    }
}

impl encoder::BlockWeights<'_> {
    pub(in crate::kernels) fn add_blocks(
        self,
        count: usize,
        out: &mut [f32],
        fill: impl FnOnce(&mut [InputBlock]),
    ) {
        let Self { product, weights } = self;
        let width = product.layer.weight.cols();
        assert_eq!(
            Some(out.len()),
            count.checked_mul(product.layer.weight.rows())
        );
        buffer::with_inputs(Blocks::covering(count * width), |blocks| {
            fill(blocks);
            let wide = product.schedule.wide_pass(count);
            #[cfg(feature = "bench")]
            let wide = wide && !product.independent;
            if wide {
                self.with(blocks, width).write(out, Epilogue::Add);
                return;
            }
            let input = BlockRows::new(blocks, width);
            product.spread(out, Epilogue::Add, GROUP, &|to| {
                integers(product.schedule.decoder_blocks, weights, input, to);
            });
        });
    }
}

impl VectorProduct<'_> {
    pub(crate) fn pool(&self) -> &crate::pool::Pool {
        self.pool
    }

    pub(crate) fn reductions(self) -> VectorIsa {
        self.isa
    }

    /// The products of a few input rows. The threads divide the rows of the weights.
    pub(in crate::kernels) fn linear(self, input: Rows<'_>, out: &mut [f32], epilogue: Epilogue) {
        self.prepared(input, |panel, task| self.spread(out, epilogue, panel, task));
    }

    fn ranges(self) -> usize {
        if self.pool.in_region() {
            self.pool.threads()
        } else {
            self.schedule.ranges_per_thread * self.pool.threads()
        }
    }

    fn spread(self, out: &mut [f32], epilogue: Epilogue, panel: usize, task: &Task<'_>) {
        let rows = self.layer.weight.rows();
        self.pool
            .for_each_strip(out, rows, panel, self.ranges(), &|first, out| {
                task(Finish {
                    isa: self.isa,
                    layer: self.layer,
                    epilogue,
                    first,
                    out,
                });
            });
    }

    fn gelu_blocks(self, input: Rows<'_>, blocks: &mut [InputBlock]) {
        self.prepared(input, |panel, task| {
            assert!(BLOCK.is_multiple_of(panel));
            let width = self.layer.weight.rows() / BLOCK;
            self.pool
                .for_each_strip(blocks, width, 1, self.ranges(), &|start, tile| {
                    // Keep the usual packed product across all beams. Only this
                    // worker sees its floats, and no block crosses a boundary.
                    let cols = tile.cols() * BLOCK;
                    buffer::with_floats(input.count() * cols, |wide| {
                        task(Finish {
                            isa: self.isa,
                            layer: self.layer,
                            epilogue: Epilogue::Gelu,
                            first: start * BLOCK,
                            out: &mut Tile::dense(wide, cols),
                        });
                        for (i, row) in wide.chunks_exact(cols).enumerate() {
                            micro::quantize(self.isa, row, tile.row(i));
                        }
                    });
                });
        });
    }

    /// Reuse the normal product kernels, but let whoever asks consume parts of the
    /// vocabulary as each finishes, with something of its own for each thread's
    /// share. Quantize the input only once.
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
            #[cfg(feature = "bench")]
            Panels::Scratch(w, tile) => spread(LINE, &|mut to| {
                buffer::with_floats(input.count() * LINE, |sums| {
                    let y = sums.as_chunks_mut::<LINE>().0;
                    for at in to.panels(LINE) {
                        encoder::scratch(isa, *tile, w, at, input, y);
                        to.panel(at, y);
                    }
                });
            }),
            Panels::F32(weights) => {
                spread(LINE, &|to| {
                    floats(self.schedule.float_depth, weights.lines(), input, to);
                });
            }
            #[cfg(feature = "bench")]
            Panels::Four(groups) => {
                InputBlock::with_rows(isa, input, |blocks| {
                    spread(GROUP, &|to| {
                        integers(
                            self.schedule.decoder_blocks,
                            IntegerPanels::Four(groups),
                            BlockRows::new(blocks, input.width()),
                            to,
                        );
                    });
                });
            }
            Panels::Q5_0(groups) => {
                InputBlock::with_rows(isa, input, |blocks| {
                    spread(GROUP, &|to| {
                        let inputs = BlockRows::new(blocks, input.width());
                        integers(
                            self.schedule.decoder_blocks,
                            IntegerPanels::Packed(groups),
                            inputs,
                            to,
                        );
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

fn floats(depth: usize, weights: &[Line], input: Rows<'_>, mut to: Finish<'_, '_>) {
    let cols = input.width();
    buffer::with_floats(input.count() * LINE, |sums| {
        let (sums, _) = sums.as_chunks_mut::<LINE>();
        for at in to.panels(LINE) {
            let panel = &weights[at / LINE * cols..][..cols];
            for (i, panel) in panel.chunks(depth).enumerate() {
                let input = input.columns(i * depth, panel.len());
                micro::float_products(to.isa, i == 0, input, panel, sums);
            }
            to.panel(at, sums);
        }
    });
}

fn integers(
    depth: usize,
    groups: IntegerPanels<'_>,
    inputs: BlockRows<'_>,
    mut to: Finish<'_, '_>,
) {
    let per_row = inputs.per_row.count();
    buffer::with_floats(inputs.data.len() / per_row * GROUP, |sums| {
        let (sums, _) = sums.as_chunks_mut::<GROUP>();
        #[cfg(not(feature = "bench"))]
        let IntegerPanels::Packed(groups) = groups;
        #[cfg(feature = "bench")]
        let groups = match groups {
            IntegerPanels::Packed(w) => w,
            IntegerPanels::Four(w) => {
                for at in to.panels(GROUP) {
                    four(to.isa, w, at, inputs, sums);
                    to.panel(at, sums);
                }
                return;
            }
        };
        let packed = sums.len() <= micro::PACKED_INPUTS;
        for at in to.panels(GROUP) {
            let panel = &groups[at / GROUP * per_row..][..per_row];
            if packed {
                micro::packed_products(to.isa, inputs.data, panel, sums);
                to.panel(at, sums);
                continue;
            }
            for (i, packed) in panel.chunks(depth).enumerate() {
                let skip = i * depth;
                buffer::with_groups(packed.len(), |groups| {
                    micro::unpack(to.isa, packed, groups);
                    micro::integer_products(
                        to.isa,
                        i == 0,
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
