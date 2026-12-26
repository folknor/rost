//! One window of a clip: encode it, decode it, and try again in two parts if speech was missed.

use std::ops::Range;

use super::Engine;
use super::recovery::Split;
use crate::cancel::Cancel;
use crate::decoder::{self, Decoder};
use crate::decoding::{DecodedWindow, Draft, PairStop, Plan, Window, decode_one, decode_pair};
use crate::encoder::{self, encode};
use crate::error::Result;
use crate::mel::{Input, MelSection};
use crate::{ContextLength, Frames};

/// Never shared between engines. Only the preview prefix survives as data.
/// A whole window comes from [`encode`] and a decoder from [`Decoder::new`].
#[derive(Default)]
pub(super) struct Workspace {
    pub audio: encoder::Storage,
    pub prefix: encoder::Prefix,
    pub decoder: decoder::Storage,
    /// For the second of two parts decoded side by side.
    pub right: decoder::Storage,
}

impl Engine {
    /// Encodes the first `length` of `mel` and makes a decoder of up to `capacity` texts ready for
    /// its first token over it.
    pub(super) fn stream<'a>(
        &'a self,
        storage: &'a mut decoder::Storage,
        audio: &mut encoder::Storage,
        (mel, length): (MelSection<'_>, ContextLength),
        prefix: Option<&mut encoder::Prefix>,
        capacity: usize,
        cancel: Cancel<'_>,
    ) -> Result<Decoder<'a>> {
        // A confirmed prediction already keeps its final search in the driver.
        // In live replays no consecutive searches had identical padded mel
        // inputs. See "Growing previews" in reference/performance.md.
        let window = encode(
            &self.model.network,
            &self.compute,
            mel,
            length,
            audio,
            prefix,
            cancel,
        )?;
        Decoder::new(&window, storage, capacity, self.audio_cache, cancel)
    }
}

/// The windows of one clip, with what they have in common.
pub(super) struct Pass<'a> {
    pub engine: &'a Engine,
    pub plan: &'a Plan,
    pub input: &'a Input<'a>,
    pub cancel: Cancel<'a>,
}

impl Pass<'_> {
    /// The text of `window`. The first window of a preview comes with a draft, which can be empty,
    /// and leaves in its place what it chose.
    pub fn window(
        &self,
        workspace: &mut Workspace,
        window: Window,
        draft: Option<&mut Draft>,
    ) -> Result<DecodedWindow> {
        let vocab = &self.engine.model.vocab;
        let Workspace {
            audio,
            prefix,
            decoder,
            right,
        } = workspace;
        // A planned end can come before the clip ends. Fill its context margin with
        // silence, keeping the same scale as the other windows of the clip.
        let end = window.start + window.longest_advance();
        let mel = self.input.mel.section(window.start..end);
        // A preview can reuse convolutions while checking its draft. Even with the same
        // scaled mel prefix, new keys change old rows from the first attention on.
        // Limiting their future context to reuse them lost words on growing
        // dialect clips. See "Block attention in previews" in reference/performance.md.
        let prefix = draft.is_some().then_some(prefix);
        let mut stream = self.stream(decoder, audio, mel, window.length, prefix)?;
        let hint = draft.as_deref().cloned().unwrap_or_default();
        let mut decoded = decode_one(&mut stream, vocab, self.plan, window, &hint, self.cancel)?;
        if let Some(draft) = draft {
            *draft = Draft::new(vocab.special(), &decoded.tokens);
        }
        if self.plan.recover
            && let Some(split) = Split::find(&decoded, window, self.input.samples)
        {
            let halves = self.pair(
                [decoder, right],
                audio,
                split.parts(window.start),
                super::recovery::credible,
            );
            split.settle(&mut decoded, halves)?;
        }
        Ok(decoded)
    }

    /// The encoder's storage is free again at once. The stream has
    /// its own projected audio, even when it runs beside another.
    pub fn stream<'a>(
        &'a self,
        storage: &'a mut decoder::Storage,
        audio: &mut encoder::Storage,
        mel: MelSection<'_>,
        length: ContextLength,
        prefix: Option<&mut encoder::Prefix>,
    ) -> Result<Decoder<'a>> {
        self.engine.stream(
            storage,
            audio,
            (mel, length),
            prefix,
            self.plan.capacity(),
            self.cancel,
        )
    }

    /// Decodes two parts of a clip side by side, each on its own.
    pub fn pair(
        &self,
        storage: [&mut decoder::Storage; 2],
        audio: &mut encoder::Storage,
        parts: [Range<Frames>; 2],
        credible: impl Fn(&DecodedWindow, Frames) -> bool,
    ) -> Result<[DecodedWindow; 2], PairStop> {
        let windows = parts
            .each_ref()
            .map(|p| Window::new(p.start, self.plan.audio_context, p.end - p.start));
        let [first, second] = parts.map(|part| self.input.mel.section(part));
        let [left, right] = storage;
        let left = self
            .stream(left, audio, first, windows[0].length, None)
            .map_err(PairStop::Left)?;
        let right = self
            .stream(right, audio, second, windows[1].length, None)
            .map_err(PairStop::Right)?;
        let mut halves = [(left, windows[0]), (right, windows[1])];
        let vocab = &self.engine.model.vocab;
        decode_pair(&mut halves, vocab, self.plan, credible, self.cancel)
    }
}
