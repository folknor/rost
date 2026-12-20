# Findings

## F1. røst's no-speech filter can hardly ever fire

`src/stt.rs` drops segments whose no-speech probability is above 0.6, but whisper.cpp (as vendored by
whisper-rs-sys 0.15.0) reports a wrong one. `whisper_full_with_state` reads it from the first row of
logits after decoding the prompt, while `whisper_decode_internal` fills only the last row. With the
fresh state røst makes for every clip, the first row is all zeros, so the first window always gets
one divided by the vocabulary size. Later windows get leftovers of the previous one. whisper.cpp's own
silence check and its temperature fallback use the same number. Read from the code, not run.

The engine in `crates/rost-whisper` uses the right row. The filter will then start working, and may
drop speech, because it looks at that probability alone.

## F10. Custom word matching has not been tried since the embeddings changed

`src/detect.rs`, `src/enroll.rs`. The extractor now gives 12.5 embeddings per second instead of 7.8,
with different values. The default `detect --threshold` of 0.4 and the length slack of 3 embeddings
(240 ms) were carried over from the old rate, not measured. Enrollment needs a microphone, so this
was not run. Enroll a word, run `detect --verbose`, and compare distances for the word and for other
speech. `README.md` should also say that words enrolled before format version 2 must be recorded
again; `load` already refuses them with that message.

## F11. Audio dropped under load is spliced without telling the wake word front end

`src/audio.rs` drops a chunk when its capture channel is full and skips a block when the resampler
fails. `EmbeddingExtractor` then treats the audio on both sides as consecutive, so mel windows span
the gap. The effect is a possible missed or false wake word just after an overload. Read from the
code, not observed.

## F72. Losing and reopening a real microphone is untested

`AudioStream` in `src/audio.rs` is tested with a fake device only. Unplug the microphone during a
dictation and while idle: røst should type what it heard, and the wake word should work within a few
seconds of plugging it in again. Ctrl+C should work in between. Also check that a `ROST_DUMP_WAV` file
from that session opens.

## F40. The engine does not notice repetition in a text of 32 tokens or fewer

`crates/rost-whisper/src/decoding/search.rs`. Both the early stop and the entropy threshold need more
than 32 tokens, as in whisper.cpp. A short clip typed three times over stays below that and
passes if the model is confident. A lower limit for short clips would catch it, but must not reject
something that was really said several times. `Transcriber::transcribe` in `src/stt.rs` decodes a clip
again if it gives more letters than can be said in its length. Read from the code, not observed with
the engine.

## F91. Medium and large nb-whisper files have never been loaded by the engine

`crates/rost-whisper/src/loader.rs`. The README lists q5_0 downloads for small, medium and large, but
only the small file was ever read, and checked against an independent reader. The vocabulary sizes
51865 and 51866 and the larger dimensions are covered by unit tests only. Download the other two and
load them; natle#104 names medium.

## F92. The engine crate carries no license notices

`crates/rost-whisper` has no license file or source credit, and nothing in its sources names the
clones in `research/`. The Goal in `notes/stt-engine.md` says notices are kept for code taken from
them. Establish whether anything was ported (the q5_0 layout, the mel, the beam bookkeeping), and add
the notices that apply.

## F140. ydotool does not type Norwegian letters, as far as its source shows

`README.md` says `ydotool type` falls back to Unicode keysym injection for them. The upstream source
of 1.0.4 (and of its main branch) has no such fallback. It looks every byte up in a table of 128 ASCII
keys, and the bytes of "æ", "ø" and "å" are outside it: a negative index where `char` is signed. 0.1.8
drops the rest of the 128 bytes it has read when it meets an unknown character. The table also assumes
a US layout, so some punctuation comes out wrong on a Norwegian one. Read from the source, not run.
Find out which version or patch is installed where røst runs, and what arrives in the window. If the
letters are lost, røst needs another way to type, and the README is wrong either way.

## F130. røst still transcribes with whisper.cpp

`src/stt.rs` uses whisper-rs. `rost_whisper::Engine` transcribes whole clips now, so røst can switch
once the engine is fast enough. F1 comes with it. With greedy decoding and no fallback the engine gave
the same text as whisper.cpp on all ten recordings under 30 s that were tried. What will differ:

- Clips that take more than one window. whisper.cpp gives each window the text of the one before, also
  with `no_context`, and the engine never does. røst cuts speech into pieces of at most 28 s, so this
  does not reach it today.
- The search with several beams. whisper.cpp draws candidates at random, the engine takes the likeliest.
  With beam 5 and fallback, `dump.wav` came out 4 words different. Nobody has judged which is better.
- Places where two tokens are nearly as likely. After the same tokens, the two engines' log-probabilities
  were up to 0.7 apart.
- A timestamp that ends a segment is always later than its start, the average log-probability counts the
  end token, and music notes split over two tokens are suppressed too.

## F120. Cross-attention reads the keys and values of the whole audio at every decoder step

`crates/rost-whisper/src/kernels/key_values.rs` keeps them as `f32`. With the small model and a full
window that is 110 MB over the twelve layers, read once per step for all beams together, next to about
100 MB of weights. It should cost a good part of each step wherever the caches do not hold it. Keeping
them in 16 bits would halve it, but changes the arithmetic, and the Xeon cannot convert half precision
in hardware. Sizes calculated, the share of the time not measured.
