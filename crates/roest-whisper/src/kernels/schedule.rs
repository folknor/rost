//! Cuts between independent rows, or between consecutive terms of a
//! running sum. None may change where a sum starts or how it is rounded.

use super::{Compute, buffer::LINE, micro::FLOAT_INPUTS, window::PANEL_POSITIONS};

pub(super) struct Schedule {
    pub encoder_rows: usize,
    pub linear_rows: usize,
    pub encoder_blocks: usize,
    pub decoder_blocks: usize,
    pub float_depth: usize,
    pub window_queries: usize,
    pub decoder_queries: usize,
    pub value_positions: usize,
    pub product_rows: usize,
    pub row_step: usize,
    pub norm_rows: usize,
    pub norm_serial: usize,
    pub scalar_outputs: usize,
    pub ranges_per_thread: usize,
    pub audio_columns: usize,
    pub region_rows: usize,
    pub band_rows: usize,
    pub loop_rows: usize,
}

impl Schedule {
    pub const DEFAULT: Self = Self {
        // Reuse each input across the panels in an encoder strip.
        encoder_rows: 48,
        // Row limit for standalone linear products, including the scalar vocabulary.
        linear_rows: 48,
        // Unpack four panels for strips, one for direct decoder products.
        encoder_blocks: 16,
        decoder_blocks: 32,
        // Columns of a float panel, 16 KiB at this depth.
        float_depth: 256,
        window_queries: 24,
        decoder_queries: 24,
        // Visit a few cache lines for all queries before moving on.
        value_positions: 4 * LINE,
        // Largest direct decoder pass. Also bounds the positional embedding tasks.
        product_rows: 12,
        row_step: 4,
        norm_rows: 4,
        norm_serial: 12,
        scalar_outputs: 256,
        // Extra ranges for workers taking tasks dynamically outside a region.
        ranges_per_thread: 4,
        // Columns of audio keys per thread, with as many of values, in each loop that the
        // projection is cut into: four heads of a Whisper model. For medium on 12 to 16
        // threads that is one to two times a thread's share of an encoder expansion.
        audio_columns: 256,
        // Decoder rows times layers before the caller is asked again. An ordinary step stays
        // below it with all its layers. A long prompt takes a layer at a time. With the 448
        // positions of a Whisper model that is at most about the work of an expansion.
        region_rows: 256,
        // Each band unpacks all q5_0 weights of its products once, which costs about as much as one
        // or two more rows. With fewer rows than this, threads do better to share a band.
        band_rows: 32,
        // Encoder positions that go through the products around attention before the caller is
        // asked again. For a full window that makes three loops, each with the work of one expansion
        // of the whole window, counted in multiplications. The longest, at just this many positions,
        // has a fifth more.
        loop_rows: 592,
    }
    .checked();

    // Stack arrays use the default capacities.
    #[cfg(test)]
    pub const SMALL: Self = Self {
        encoder_rows: 12,
        linear_rows: 6,
        encoder_blocks: 3,
        decoder_blocks: 5,
        float_depth: 37,
        window_queries: FLOAT_INPUTS,
        decoder_queries: 6,
        value_positions: LINE,
        product_rows: 6,
        row_step: 2,
        norm_rows: 3,
        norm_serial: 2,
        scalar_outputs: 17,
        ranges_per_thread: 1,
        audio_columns: 1,
        region_rows: 1,
        band_rows: 16,
        loop_rows: 32,
    }
    .checked();

    pub(super) fn wide_pass(&self, count: usize) -> bool {
        count > self.product_rows
    }

    const fn checked(self) -> Self {
        assert!(self.row_step > 0);
        for_blocks(self.linear_rows, self.row_step);
        for_blocks(self.product_rows, self.row_step);
        assert!(self.decoder_queries > 0);
        assert!(self.encoder_blocks > 0 && self.decoder_blocks > 0 && self.float_depth > 0);
        assert!(self.norm_rows > 0 && self.norm_serial > 0);
        assert!(self.scalar_outputs > 0 && self.ranges_per_thread > 0);
        assert!(self.audio_columns > 0 && self.region_rows > 0);
        for_blocks(self.band_rows, PANEL_POSITIONS);
        for_blocks(self.loop_rows, PANEL_POSITIONS);
        assert!(self.value_positions > 0 && self.value_positions.is_multiple_of(LINE));
        // Full tiles use all registers. This says nothing about cache capacity.
        assert!(self.window_queries > 0 && self.window_queries.is_multiple_of(FLOAT_INPUTS));
        assert!(self.encoder_rows > 0 && self.encoder_rows.is_multiple_of(FLOAT_INPUTS));
        #[cfg(target_arch = "x86_64")]
        {
            use super::simd::Simd;

            macro_rules! check_tiles {
                ($($(#[$doc:meta])* $level:ident $name:ident $features:tt,)+) => {
                    $(assert!(self.encoder_rows.is_multiple_of(
                        <crate::cpu::$level as Simd>::INTEGER_INPUTS
                    ));)+
                };
            }
            crate::cpu::vector_levels!(check_tiles);
        }
        self
    }
}

impl Compute {
    /// Cuts an encoder window of `count` positions into loops. The caller can be asked whether to stop
    /// before each. Keep loops nearly equal even if that gives some bands an extra panel.
    /// At 1372 positions, cutting at 24, 26 and 36 panels instead of 28, 29 and 29 saved
    /// about 1% or less on the feed-forward products on a 5900X with 12 threads,
    /// and put 23% more positions between questions in the longest loop.
    pub(crate) fn band_loops(&self, count: usize) -> impl ExactSizeIterator<Item = usize> + use<> {
        let plan = self.schedule;
        shares(count, count.div_ceil(plan.loop_rows))
    }

    /// Cuts the `count` positions of one loop into bands, at most one for each thread.
    pub(crate) fn bands(
        &self,
        count: usize,
    ) -> impl ExactSizeIterator<Item = usize> + Clone + use<> {
        let plan = self.schedule;
        let bands = (count / plan.band_rows).clamp(1, self.threads());
        #[cfg(feature = "bench")]
        let bands = self.experiment.bands.map_or(bands, |n| {
            n.clamp(1, self.threads())
                .min(count.div_ceil(PANEL_POSITIONS))
        });
        shares(count, bands)
    }

    #[cfg(feature = "bench")]
    pub(crate) fn partition(&self, count: usize) -> Vec<Vec<usize>> {
        self.band_loops(count)
            .map(|n| self.bands(n).collect())
            .collect()
    }
}

/// `count` positions in `parts` parts that differ by one panel of keys at most. Only the last has a panel
/// that is not full, since no two threads can write one, and the q5_0 kernels get as many full tiles as
/// there are. The last is also the first to get a panel more than others.
fn shares(count: usize, parts: usize) -> impl ExactSizeIterator<Item = usize> + Clone + use<> {
    let step = PANEL_POSITIONS;
    let steps = count.div_ceil(step);
    assert!(parts > 0 && parts <= steps, "a part without rows");
    let mut left = count;
    (0..parts).map(move |i| {
        let full = step * (steps / parts + usize::from(parts - 1 - i < steps % parts));
        let part = full.min(left);
        left -= part;
        part
    })
}

#[cfg(test)]
const _: () = {
    assert!(Schedule::SMALL.window_queries <= Schedule::DEFAULT.window_queries);
    assert!(Schedule::SMALL.decoder_queries <= Schedule::DEFAULT.decoder_queries);
};

const fn for_blocks(rows: usize, step: usize) {
    assert!(rows >= step && rows.is_multiple_of(step));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{Isa, tests::compute};

    #[test]
    fn bands_cover_a_window_and_no_loop_is_longer_than_it_may_be() {
        for (threads, small) in [(1, false), (3, true), (6, false), (12, false), (16, false)] {
            let mut team = compute(Isa::Scalar, threads);
            if small {
                team.schedule = &Schedule::SMALL;
            }
            let plan = team.schedule;
            for count in 1..=1500 {
                let loops: Vec<usize> = team.band_loops(count).collect();
                assert_eq!(loops.iter().sum::<usize>(), count);
                assert_eq!(loops.len(), count.div_ceil(plan.loop_rows));
                for rows in loops {
                    assert!(rows <= plan.loop_rows, "{rows} of {count} in a loop");
                    let bands: Vec<usize> = team.bands(rows).collect();
                    assert_eq!(bands.iter().sum::<usize>(), rows);
                    assert!(bands.len() <= threads);
                    let least = bands.iter().min().expect("a band");
                    let most = bands.iter().max().expect("a band");
                    assert!(most - least <= PANEL_POSITIONS);
                    assert!(bands.len() == 1 || *least >= plan.band_rows);
                    // Another band would have had too few rows, or no thread.
                    assert!(bands.len() == threads || most / 2 < plan.band_rows);
                }
            }
        }
    }
}

#[cfg(feature = "bench")]
#[test]
fn six_threads_get_distinct_partitions() {
    let mut team = crate::kernels::tests::compute(crate::kernels::Isa::Scalar, 6);
    for n in [1, 2, 3, 6] {
        team.experiment.bands = (n != 6).then_some(n);
        for count in [1372, 1500] {
            let loops = team.partition(count);
            assert!(loops.iter().all(|parts| parts.len() == n));
            assert_eq!(loops.iter().flatten().sum::<usize>(), count);
        }
    }
}
