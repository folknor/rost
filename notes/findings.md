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

## F20. Listening ends only at the 30 s limit when no speech follows the wake word

`SileroVad::process` in `src/vad.rs` reports an end only after it has reported a start and counted
`min_speech_duration_ms` of speech. After a false wake, or a word shorter than that, `run_main_loop`
in `src/main.rs` listens until the buffer passes 30 s. Read from the code, not run. Related to the
30 s item R3 in `notes/stt-engine.md`.

## F21. A VAD error while listening is logged, and listening carries on

`run_main_loop` in `src/main.rs` warns on every VAD error and keeps recording, so silence cannot end
the recording. A model with the wrong interface is now refused at startup, so this needs an error
that starts later. Read from the code, not observed.

## F22. Short phrases can still be typed several times

`src/stt.rs`. At the audio context røst uses, nb-whisper-small turned a 1 s clip of "Ble godtatt."
into "Ble godtatt.ble godtatt.ble godtatt." and so on. Other margins moved the failure to other
clips. `remove_repetition_loops` misses these: it splits on spaces only, needs three repeats, and
needs phrases of three words or more. "Hei, Jovis. Hei, Jovis." passes for the same reasons. A fix
could improve that function, or decode again with the full context when the result looks looped.
