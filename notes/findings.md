# Findings

## F10. Calibrated custom word matching still needs a microphone trial

On plantasjen, enroll at least five takes and run `detect --verbose` with fresh
takes, similar words and unrelated speech. Check misses and false triggers against
the saved cutoff and compare with an explicit `--threshold 0.4` run. The cutoff is
measured from positive takes only. The 3-embedding length slack (240 ms) still
needs validation at the current embedding rate.

## F72. Losing and reopening a real microphone is untested

`src/audio.rs` and `src/pulse.rs` are tested against a fake server, and against PulseAudio 17 and
PipeWire 1.6.12 with virtual microphones, never with real hardware or the wake sound heard. On
plantasjen: unplug the microphone during a dictation and while idle. røst should type what it heard,
log why the audio stopped, and hear the wake word again within a few seconds of plugging it in.
Ctrl+C should work in between, and a `ROST_DUMP_WAV` file from that session should open. With two
devices matching `input_device`, unplugging the one in use moves røst to the other for good.
`brokkr test -p rost a_real_server` exercises capture and playback against the running server alone.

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

Time `rost,rost-bf16` on kdbrain at beams 1 and 5 for small and medium, on the `short` and `window`
recordings, and `encode --audio-cache f32,bf16` for what writing the caches costs. Compare the
corresponding `attention-audio-{small,medium}-beam{1,5}-{f32,bf16}` kernel cases on AVX, using
`kernel_us`; the `npsc-` recordings are real Norwegian for the same timings. The f32 default stays
until the speed half is settled.

The text half is answered on bygg for the five NPSC clips in `brokkr.d/speech` (85 s of Stortinget
speech, five speakers and dialects), scored by `rost-bench score` against the human transcripts.
Small wrote the same text with f32 and bf16 at beam 5 with fallback and at beam 1 without: 13 wrong,
4 missing, 0 invented in total, all on `npsc-long` except one wrong word on `npsc-short-south`.
Medium was identical at beam 1 without fallback (7 wrong, 9 missing, 0 invented). At beam 5 with
fallback, bf16 dropped one word that f32 kept ("kunne" in `npsc-long`): f32 7 wrong, 8 missing, bf16
7 wrong, 9 missing, no inventions; bf16's text there equals greedy's. The other four clips came out
word for word the same in all eight runs. So bf16 moves at most a near tie of one word, as on
`dump.wav` before, where small swapped a final "Hei, Jarvis." between the formats (stored invocation
`207892950ab2471897d7dee7ebcea25d`). Text is no reason to keep f32.

The performance hunt of a97b676 (decoder and kernels hunters) adds: at full context the f32 cross K/V of
medium is 295 MB a step, larger than all the weights (about 250 MB plus a 37 MB logits matrix), and 20 to
60 MB a step with Fit on short clips, so it adds 33 to 100 % to a memory-bound step. They estimate a 2x to
4x smaller stream at about 25 to 40 % of a decoder step at 30 s on medium. Beyond bf16, int8 keys and
values with one f32 scale per position and head would be a quarter of f32: q.K through the `maddubs` path
with q quantized per head (two blocks), widened to f32 for the weighted V sum, as a third `Lines` variant.
Per-head int8 keys are known to hold up in attention, but accuracy on nb-whisper must be shown. The format
would be written by the encoder's projection, in the attention layout
`[chunk][head]{keys [width][16], values [16][padded]}`. røst does not set `audio_cache`.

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
dialect clips are too few to say which way small goes. Measured with `brokkr run rost-bench -- score
--prompt`.

Not looked into: whether a prompted model types the list back on noise. On the one silent clip it did not.
Handy filters a transcript that is mostly the list in its order; such a guard would also remove names that
were really said, so add one only if paired runs on non-speech audio show list words that come from the
prompt.

## F331. A tool that downloads the models

The whisper models (190 MB to 1 GB) and the Silero detector are pinned by digest in `brokkr.d/bench.toml`
and must be at the same path on every machine, but they are not in git, and nothing fetches them. The
user's decision: write a download tool that fetches each model and checks its digest. Not now, there is
more important work first.

## F460. Five of six small Norwegian transcription cases finish in under 30 seconds at six threads

On bygg at cea85de, with the committed pass counts in `brokkr.d/bench.toml`,
`brokkr bench --iterations 1 transcribe --engine rost --threads 6 --beam 1 --recording npsc-short`
took 19.4 s (run 6694a306). Greedy npsc-window and npsc-long took 27.3 and 23.4 s.
Beam 5 took 26.1, 31.9 and 27.4 s respectively for short, window and long.
Check the pass counts against the 30 s minimum on the fastest intended configuration.
Changing the work needs a new bench version so old walls stay comparable.

## F480. The transcribe bench can fit one position more than the engine

`crates/rost-bench/src/transcribe.rs` rounds the sample count up to 10 ms frames
before fitting a context. The engine and the encode bench count complete frames.
When a clip ends 1 to 159 samples into a 20 ms position, this can change the text
even on a single window. For example, `brokkr.d/speech/npsc-short-east.wav`
has 49392 samples. With margin 100, transcribe gives it 255 positions and score
254. This clip is score-only in the bench manifest. The timed `npsc-short` gets
319 in both. Align the frame counts and test the partial frame case, keeping the
bench's deliberate fixed context across windows and checking for changed workloads.
