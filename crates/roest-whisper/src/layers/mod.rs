//! Compose the same kernel operations for encoder windows and decoder steps.
mod decoder;
mod encoder;
#[cfg(test)]
mod tests;
pub(crate) use decoder::{add_attention, feed_forward, project};
pub use encoder::EncoderScratch;
pub(crate) use encoder::{WindowContext, audio, convolve};
