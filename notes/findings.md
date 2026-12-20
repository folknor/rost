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

## F50. The kernel API makes the encoder write large intermediates to memory and read them back

For E3 in `notes/stt-engine.md`, which may change the API of `crates/rost-whisper/src/kernels/`.
Read from the code, not timed. At the full context of nb-whisper small, per encoder layer:

- The feed-forward block is two `Compute::linear` calls, so the 18 MB between them leave the cache.
  One call for both products could take a block of rows through both. It would replace
  `Activations::feed_forward`, the only place with this pair.
- The query, key and value product writes 14 MB, and `KeyValues::store` then copies the keys and
  values into the cache on one thread. A product that writes into the cache directly avoids that. In
  `Activations::self_attention` the caches are known before the product for this reason.
  `Decoder::next_window` does the same for the audio, 9 MB per decoder layer.

Cross-attention gets the rows of all beams as one run, so that a kernel can go through the audio's
keys and values once for all of them. The scalar kernel goes through them once per row.

## F22. Short phrases can still be typed several times

`src/stt.rs`. At the audio context røst uses, nb-whisper-small turned a 1 s clip of "Ble godtatt."
into "Ble godtatt.ble godtatt.ble godtatt." and so on. Other margins moved the failure to other
clips. `remove_repetition_loops` misses these: it splits on spaces only, needs three repeats, and
needs phrases of three words or more. "Hei, Jovis. Hei, Jovis." passes for the same reasons. A fix
could improve that function, or decode again with the full context when the result looks looped.

## F80. The engine's crate doc still promises one binary for every machine

`crates/rost-whisper/src/lib.rs` says one binary runs on every x86-64 CPU and nothing may depend on
`target-cpu`. The Goal in `notes/stt-engine.md` now says each machine builds its own binary and
`target-cpu=native` is fine. The sentence should say what still holds: kernels are chosen at run time.

## F70. The submit word is typed with the rest

`Listener` in `src/listener.rs` hands over all audio up to the frame in which the submit word is
heard, so whisper transcribes the word too. Read from the code. No submit word is configured today.
The score rises only around the end of the word, so a fix must guess where it began, and the word may
already be in a piece that was cut off and sent.

## F71. A ydotool that hangs blocks all typing until røst is restarted

`type_text` in `src/ydotool.rs` waits for `ydotool` without a time limit. The worker thread then does
nothing more. røst keeps listening and reports dictations as lost when the queue is full, which takes
64 pieces. A limit must allow for long texts, since `ydotool` pauses between keys. Read from the code,
not observed.

## F72. Losing and reopening a real microphone is untested

`AudioStream` in `src/audio.rs` is tested with a fake device only. Unplug the microphone during a
dictation and while idle: røst should type what it heard, and the wake word should work within a few
seconds of plugging it in again. Ctrl+C should work in between. Also check that a `ROST_DUMP_WAV` file
from that session opens.

## F40. The engine does not notice repetition in a text of 32 tokens or fewer

`crates/rost-whisper/src/decoding/search.rs`. Both the early stop and the entropy threshold need more
than 32 tokens, as in whisper.cpp. A short clip typed three times over, as in F22, stays below that and
passes if the model is confident. A lower limit for short clips would catch it, but must not reject
something that was really said several times. Read from the code, not observed with the engine.
