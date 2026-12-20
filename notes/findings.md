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

## F300. røst's repeat cleanup deletes what was really said three times

`remove_repetition_loops` in `src/stt.rs` keeps one copy of any block of 3 to 10 words that comes
three or more times in a row, whatever the clip's length. The engine gets clip 16 of
`recordings/second` right with small and medium: "Hallo, hører du meg? Hallo, hører du meg? Hallo,
hører du meg? Nå hører jeg deg." The cleanup turns that into one copy, as read from the code
(`NGRAM_SIZE` 3, `MAX_REPETITIONS` 2). As a regression test, that text in should be the same text
out. The ledger's ruling that the cleanup stays (F22+F70+F71+F90, 3) and the one that repetition
alone never justifies deleting speech (F190, 4) disagree on this input. The user decides which
changes.

## F301. Callers of the engine do not get røst's retry of over-long text

`Transcriber::transcribe` in `src/stt.rs` decodes a whole clip again at the full context when it has
more letters than can be said in its length. That is røst's, not the engine's, so a program that
calls `Engine::transcribe` directly has no such retry; whether the second program of
`notes/stt-engine.md` has its own was not checked. Moving it into the engine is a separate decision.
Per window it needs one audio span to judge both candidates by and a rule for where the next window
starts, since a retry could otherwise pass by claiming more audio. A whole-clip policy in the engine
is the other shape.

## F310. `LLM.md` says the code-writing agent never sees third-party source; that is not so

`LLM.md` is the user's own text and is not edited by agents. It says the development agent never sees
third-party source and that tooling enforces this. In this repository the agents that wrote
`crates/rost-whisper`, `crates/rost-onnx` and `crates/rost-vad` read the clones under `research/` and
adapted code from them, credited in their notices files, on the user's instruction to rip out what
fits. The first `src/` was written in the same session as the reports in `research/`, which quote
code from the projects they describe. The user decides whether `LLM.md` changes.

## F311. Where the hallucination list in `src/stt.rs` came from is not known

`HALLUCINATION_PHRASES` was in the first Rust commit. It is not voicsh's list nor hoover's
`is_hallucinated_noise`, the two the reports describe, and no transcript found shows where its
selection came from. Nothing was credited. If it was copied, the source needs a notice.

## F312. Which notices reach the customer's program is not checked

The ruling is that the notices are packed with the finished program the customer gets. Nothing in the
tree builds that delivery, so nothing shows which `THIRD-PARTY-NOTICES.md` files go with it. It needs
`crates/rost-whisper`'s, and those of any other crate it contains.

## F140. ydotool does not type Norwegian letters, as far as its source shows

`README.md` says `ydotool type` falls back to Unicode keysym injection for them. The upstream source
of 1.0.4 (and of its main branch) has no such fallback. It looks every byte up in a table of 128 ASCII
keys, and the bytes of "æ", "ø" and "å" are outside it: a negative index where `char` is signed. 0.1.8
drops the rest of the 128 bytes it has read when it meets an unknown character. The table also assumes
a US layout, so some punctuation comes out wrong on a Norwegian one. Read from the source, not run.
Find out which version or patch is installed where røst runs, and what arrives in the window. If the
letters are lost, røst needs another way to type, and the README is wrong either way.

## F120. Settle the speed and text tradeoff of bf16 audio caches on the Xeon

Time `rost,rost-bf16` on kdbrain at beams 1 and 5 for small and medium. Compare the corresponding
`attention-audio-{small,medium}-beam{1,5}-{f32,bf16}` kernel cases on AVX, using `kernel_us`.
The f32 default stays until both the speed and text tradeoff are settled.

On bygg with fallback off, the medium texts on `dump.wav` matched at both beam widths. Small differed
at both. At beam 1 bf16 recovered a final "Hei, Jarvis." that f32 omitted. At beam 5 bf16 omitted the
final "Hei, Jarvis." that f32 heard. The stored transcribe invocation is
`207892950ab2471897d7dee7ebcea25d`. Check whether the small-model changes matter on representative
speech before switching the default.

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

