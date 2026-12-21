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

The hygiene hunt (bench-tooling scope) adds: nothing in the repository says where the pinned files come
from, since the xxhashes say which bytes and not where from, so on a host without them brokkr's data check
refuses with a digest rather than a source. Put the download source (HuggingFace repo and revision) next
to each `[data.models.*]` entry in the meantime. A fetch tool should write into `models/` (ignored, owned
by the project), not into a HuggingFace cache.

## F510. Medium on the Xeon is unmeasured against whisper.cpp and for live text

kdbrain is the customer's machine. Measured there on 21 December, one round, 6 threads, beam 5, recording
`window`: small 3.78 s a pass at c03b8ce, before the performance work, and 3.17 s at 07d88d9; medium 11.6 s and
9.6 s. Earlier, at 3ab9691, small on `npsc-window` took about 145 s for 50 passes with our engine and about
700 s with whisper.cpp. Not measured, because the series was stopped: medium against whisper.cpp, and medium
live text after the live work of 44c5074, db989ae and 57eda34. Before it, medium did not keep up with live
text on the Xeon. Commands, one round each, worked out to about 30 to 50 minutes on kdbrain:

```sh
brokkr bench --rounds 1 --versus engine transcribe --engine whisper.cpp,rost \
    --model nb-whisper-medium-q5_0 --recording npsc-window --threads 6
brokkr bench --rounds 1 live-clock --model nb-whisper-medium-q5_0 --recording npsc-window --threads 6
```

whisper.cpp with medium takes about 30 s a pass there, so its 80 passes alone run 40 minutes or more; lower
`passes.transcribe` for that arm, or accept it. Also unexplained: small's text on the English `window` clip
changed between c03b8ce and 07d88d9 (verdict 32bdf17ab7665790 to 67d89585c26554bb), while every scored NPSC
transcript stayed the same through the day. Compare the two texts with `brokkr run rost-bench -- transcribe`
at both commits before calling it harmless.

## F511. Decide whether a second performance hunt is worth it

The first performance hunt, filed and worked on 20 and 21 December, predicted 1.5 to 2.5 times faster on the
Xeon. Measured there: 16 % faster for small and 18 % for medium. On bygg most changes gave 2 to 9 %; bygg's
192 MB L3 hides most of the weight traffic the Xeon pays for. The user's plan was a second hunt on codex,
profile `write-l4`, if the first did not speed things up enough, which could only be known afterwards. The
user decides.

## F512. Nordlyd has not been tested on the user's speech

Nordlyd (NbAiLab `nordlyd-asr-qwen0.6b-dec26preview` and `-qwen1.7b-dec26preview`, Apache-2.0) is the
National Library's newer Norwegian speech model, built on Qwen3-ASR. Published results put it well ahead of
nb-whisper on spontaneous speech and dialects, above all in missing words, and it wrote nothing on silence,
noise or music where nb-whisper large did on 31 %; but the dialect test set may have been in its training
data, and none of it is on the user's speech. The Library itself advises against production use of this
preview. Estimated, not timed: the 0.6B would cost about 1.4 times nb-whisper small on the Xeon, the 1.7B
about 3.4 times, near medium. A pure-Rust port is a new decoder (RMS norm, rotary positions, grouped heads,
no cross-attention), a new encoder front and a new loader, perhaps 1,500 to 2,500 lines; wavo's `src/qwen3/`
(MIT) is a compact reference, but neither wavo nor kjarni runs Norwegian as it stands. The user said no to
running it on the recordings on 20 December, in favour of coding work. To test it, run both sizes in reading
and verbatim style on `recordings/second` and `recordings/dialect` against their keys, beside nb-whisper
small, medium and the verbatim models. The full notes, the weights and a Python runner are in
`research/nordlyd.md` and `research/nordlyd/`, on bygg only.
