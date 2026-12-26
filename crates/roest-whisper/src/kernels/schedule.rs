//! Cuts between independent rows, or between consecutive terms of a
//! running sum. None may change where a sum starts or how it is rounded.

use super::{buffer::LINE, micro::FLOAT_INPUTS};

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
}

impl Schedule {
    pub const DEFAULT: Self = Self {
        // Reuse each input across the panels in an encoder strip.
        encoder_rows: 48,
        // Decoder rows sharing one read of the weights.
        linear_rows: 48,
        // Unpack four panels in the encoder, one in the decoder.
        encoder_blocks: 16,
        decoder_blocks: 32,
        // Columns of a float panel, 16 KiB at this depth.
        float_depth: 256,
        window_queries: 24,
        decoder_queries: 24,
        // Visit a few cache lines for all queries before moving on.
        value_positions: 4 * LINE,
        // 144 KiB of intermediate values at hidden width 3072.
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
    }
    .checked();

    const fn checked(self) -> Self {
        assert!(self.row_step > 0);
        for_blocks(self.linear_rows, self.row_step);
        for_blocks(self.product_rows, self.row_step);
        for_blocks(self.decoder_queries, self.row_step);
        assert!(self.encoder_blocks > 0 && self.decoder_blocks > 0 && self.float_depth > 0);
        assert!(self.norm_rows > 0 && self.norm_serial > 0);
        assert!(self.scalar_outputs > 0 && self.ranges_per_thread > 0);
        assert!(self.audio_columns > 0 && self.region_rows > 0);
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

#[cfg(test)]
const _: () = {
    assert!(Schedule::SMALL.window_queries <= Schedule::DEFAULT.window_queries);
    assert!(Schedule::SMALL.decoder_queries <= Schedule::DEFAULT.decoder_queries);
};

const fn for_blocks(rows: usize, step: usize) {
    assert!(rows >= step && rows.is_multiple_of(step));
}
