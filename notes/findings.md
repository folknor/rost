# Findings

## F10. Custom word matching has not been tried since the embeddings changed

`src/detect.rs`, `src/enroll.rs`. The extractor now gives 12.5 embeddings per second instead of 7.8,
with different values. The default `detect --threshold` of 0.4 and the length slack of 3 embeddings
(240 ms) were carried over from the old rate, not measured. Enrollment needs a microphone, so this
was not run. Enroll a word, run `detect --verbose`, and compare distances for the word and for other
speech. `README.md` should also say that words enrolled before format version 2 must be recorded
again; `load` already refuses them with that message.

## F72. Losing and reopening a real microphone is untested

`src/audio.rs` and `src/pulse.rs` are tested against a fake server, and against PulseAudio 17 and
PipeWire 1.6.12 with virtual microphones, never with real hardware or the wake sound heard. On
plantasjen: unplug the microphone during a dictation and while idle. røst should type what it heard,
log why the audio stopped, and hear the wake word again within a few seconds of plugging it in.
Ctrl+C should work in between, and a `ROST_DUMP_WAV` file from that session should open. With two
devices matching `input_device`, unplugging the one in use moves røst to the other for good.
`brokkr test -p rost a_real_server` exercises capture and playback against the running server alone.

## F230. A system suspend is not seen as a gap in the audio

`read_audio` in `src/audio.rs` notices interruptions by the time between pieces of audio, measured with
`Instant`, which on Linux stops while the machine sleeps. If the sound server delivers audio from before
and after a suspend back to back, the wake word windows span the gap. A clock that counts the sleep
(`CLOCK_BOOTTIME`) would catch it. Read from the code, not observed.

## F40. The engine does not notice repetition in a text of 32 tokens or fewer

`crates/rost-whisper/src/decoding/search.rs`. Both the early stop and the entropy threshold need more
than 32 tokens, as in whisper.cpp. A short clip typed three times over stays below that and
passes if the model is confident. A lower limit for short clips would catch it, but must not reject
something that was really said several times. `Transcriber::transcribe` in `src/stt.rs` decodes a clip
again if it gives more letters than can be said in its length. Read from the code, not observed with
the engine.

## F211. Where the code outside the engine came from is not established

`LLM.md` describes a process where the agent that writes code never sees third-party source. The
engine was not built that way. `LLM.md` is the user's own text: do not edit it. The audit of the engine did not cover
`src/`. `research/` has reports on other Rust voice projects, and `src/embedding.rs` and
`src/wakeword.rs` reimplement the pipeline of openWakeWord. Compare `src/` with those projects and the
agents' transcripts, and add notices where something was taken.

## F140. ydotool does not type Norwegian letters, as far as its source shows

`README.md` says `ydotool type` falls back to Unicode keysym injection for them. The upstream source
of 1.0.4 (and of its main branch) has no such fallback. It looks every byte up in a table of 128 ASCII
keys, and the bytes of "æ", "ø" and "å" are outside it: a negative index where `char` is signed. 0.1.8
drops the rest of the 128 bytes it has read when it meets an unknown character. The table also assumes
a US layout, so some punctuation comes out wrong on a Norwegian one. Read from the source, not run.
Find out which version or patch is installed where røst runs, and what arrives in the window. If the
letters are lost, røst needs another way to type, and the README is wrong either way.

## F120. Cross-attention reads the keys and values of the whole audio at every decoder step

With the small model and a full window that is 110 MB of `f32` over the twelve layers (medium: 295 MB),
read once per step for all beams together, next to about as much in weights. The kernels now have
`Format::Bf16` (`KeyValues::with_format`), which keeps them in 16 bits, widened exactly with a mask and
a shift that AVX without F16C can do. Nothing uses it yet. What is left:

- `Decoder::next_window` in `crates/rost-whisper/src/decoder.rs` builds the audio caches with
  `KeyValues::new`; it should use `with_format(..., Format::Bf16)`.
- Check that the text does not change for the worse, small and medium, beam 1 and 5, against `f32`.
  The rounding is to 8 significant bits, against whisper.cpp's 11 in `f16`.
- Time it on the Xeon at beams 1 and 5. By rough rooflines beam 5 is near the point where the extra
  instructions cost what the halved reads save; beam 1 should gain clearly. A kernel case in
  `crates/rost-bench` with the audio caches of all layers, so that they do not fit in the caches,
  would show it.

## F190. Check the remaining omissions against independent speech

On the small model at beam five, 34 of 579 arbitrary cuts still fell below 60% of the
neighbouring word count in replay. Of these, 24 originally left at least three seconds after
the last segment. The other ten gave no such warning. The guarded split in
`crates/rost-whisper/src/engine/recovery.rs` also left all 194 dictation-like cuts alone,
including eight below 75% of the expected words.

Check new speakers and verified transcripts before relaxing the guards. Count lost, invented
and repeated words separately, including single words. The overlapping cuts and isolated
sentence proxies in `reference/whisper-omissions.md` cannot distinguish every substitution
from an insertion. A retry from the last timestamp can repeat a whole passage.

## F250. `config.toml` sets `sample_rate`, which nothing reads

`config.toml` has `sample_rate = 16000` under `[audio]`, but `AudioConfig` in `src/config.rs` has no
such field, so serde drops it without a word. Someone who edits the number expects it to matter. Remove
the line, or add the field and use it. Read from the code, not observed.

## F220. Speech 40 dB below full scale is not detected

`crates/rost-vad`. With the sentences and `dump.wav` scaled to 1%, Silero gave at most one frame above
0.5 in most cases, even at the start of a 400 ms stretch of speech (61 of 133 had fewer than two). At 10% it
heard them almost as at full level. So `Silero::speech` returns nothing for very quiet speech, and røst
would end such a dictation for lack of speech. Measured with the probe `evidence` in
`research/swarm/p1-probe`, with ONNX Runtime agreeing to 0.0001. A microphone with too little gain gives
this. Nothing is done about it; it is the network's. Whether to raise quiet clips before detecting is a
decision for the program that uses it.

## F260. A vocabulary that does not apply still changes the text

`[stt] vocabulary` in `config.toml` becomes the engine's `TranscribeOptions::prompt`. An empty list gives
the same tokens as before. A list does not only fix its names: on `recordings/dialect`, beam 5, an
unrelated list of Oslo places gave one more error on both small and medium, and on small any list moved
the rest of clip 24 the same way (7 missing words became 2, 18 wrong became 24) and turned "100" in clip 27
into "173". On `recordings/second` the Jæren list cost small one word (clip 10) and saved medium six.
Of the names, Vigrestad was fixed on both, Pollestad on medium, Horpestad and Undheim on neither. Four
dialect clips are too few to say which way small goes. Measured with `brokkr run --release rost-bench --
score --prompt`.

Not looked into: whether a prompted model types the list back on noise. On the one silent clip it did not.
Handy filters a transcript that is mostly the list in its order; such a guard would also remove names that
were really said, so add one only if paired runs on non-speech audio show list words that come from the
prompt.

## F221. A dictation piece can be sent with no speech in it when the onset timeout is long

`src/listener.rs`, `src/dictation.rs`. `Dictation::cut` emits a piece of 28 s without checking
`has_speech`. With the default `no_speech_timeout_ms` of 5000 that cannot happen, since an attempt that has
not qualified dies within a few frames after the timeout. With a timeout of 28 s or more, a piece that
holds only noise is transcribed, and Whisper writes words for it. Found in review, not observed.
