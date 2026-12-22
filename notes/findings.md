# Findings

Open problems, decisions and ideas, one entry each. An entry goes away when it is resolved.

## F72. Losing and reopening a real microphone is untested

`crates/roest-dictation/src/audio.rs` and `pulse.rs` are tested against a fake server, and against PulseAudio 17
and PipeWire 1.6.12 with virtual microphones, never with real hardware or the wake sound heard. On
plantasjen, unplug the microphone while idle and during a dictation. røst should type what it heard, log why
the audio stopped, and hear the wake word again within a few seconds of plugging it in. Ctrl+C should work in
between, and a `ROST_DUMP_WAV` file from that session should open. With two devices matching `input_device`,
unplugging the one in use moves røst to the other for good. `brokkr test -p roest-dictation a_real_server`
exercises capture and playback against the running server alone.

## F140. ydotool does not type Norwegian letters, as far as its source shows

`ydotool type` in 1.0.4 looks every byte up in a table of 128 US keys, without a bounds check and without a
Unicode fallback. The bytes of "æ", "ø" and "å" are outside it: a negative index where `char` is signed, so
they may give nothing or a wrong key. Some punctuation comes out wrong on a Norwegian layout. By an earlier
reading, 0.1.8 drops the rest of the 128 bytes it has read when it meets an unknown character. røst probably
logs success all the same, since ydotool still reads all its input. Read from the source, not run.

Find out which version or patch is installed where røst runs, and what arrives in the window. If the letters
are lost, røst needs another way to type. `crates/roest-dictation/src/ydotool.rs` also gives characters of several
bytes extra time, as if they were typed.

## F311. Where the hallucination list came from is not known

`HALLUCINATION_PHRASES`, now in `crates/roest/src/transcribe/filter.rs`, was in the first Rust commit. It is
not voicsh's list nor hoover's `is_hallucinated_noise`, and nothing shows where its selection came from.
Nothing was credited. If it was copied, the source needs a notice.

## F312. Which notices reach the customer's program is not checked

The ruling is that the notices are packed with the finished program the customer gets. Nothing in the tree
builds that delivery, so nothing shows which `THIRD-PARTY-NOTICES.md` files go with it. It needs those of
`crates/roest-whisper` and, if it uses that library, `crates/roest`.

## F120. Settle the speed of bf16 audio caches on the Xeon

Time on kdbrain at beams 1 and 5, small and medium, on `short` and `window` or their `npsc-` counterparts:

```sh
brokkr bench --rounds 1 --versus audio-cache transcribe --engine rost --audio-cache f32,bf16
```

Also `encode --audio-cache f32,bf16` for what writing the caches costs, and the
`attention-audio-{small,medium}-beam{1,5}-{f32,bf16}` kernels on AVX. f32 stays the default until then.

Text is no reason to keep f32: over the five NPSC clips, small wrote the same with both, and medium differed
by one word, at beam 5 with fallback.

The gain could be large on medium. At full context its f32 audio keys and values are 295 MB a step, more than
all the weights. Beyond bf16, int8 keys and values with one scale per position and head would be a quarter of
f32, but nobody has shown what that does to accuracy on nb-whisper.

## F331. A tool that downloads the models

The Whisper models and the Silero detector are pinned by digest in `brokkr.d/bench.toml` and must be at the
same path on every machine, but they are not in git, and nothing fetches them. The user's decision: write a
tool that fetches each model into `models/` and checks its digest, but not now. Until then, put the repository
and revision beside each `[data.models.*]`, since a digest says which bytes and not where from.

Running `curl` or `wget` as a program keeps TLS out of the tree. If the tool does its own: by the research,
rustls-graviola panics on a CPU without AVX2, BMI1 and ADX, which kdbrain lacks, and rscrypto-rustls needed a
development version of rustls.

## F510. Medium and live text are unmeasured on the Xeon

The user shut kdbrain down on 21 December. Nothing runs there until the user says it is back.

Not measured there: medium against whisper.cpp, and live text with small and medium since the live work of
44c5074, db989ae and 57eda34. Before it, medium did not keep up with live text. For live text compare gaps,
ages, cancellations and the time to the final text.

```sh
brokkr bench --rounds 1 --versus engine transcribe --engine whisper.cpp,rost \
    --model nb-whisper-medium-q5_0 --recording npsc-window --threads 6
brokkr bench --rounds 1 --versus model live --threads 6 --recording npsc-window \
    --model nb-whisper-small-q5_0,nb-whisper-medium-q5_0
```

Repeat the second for `npsc-short` and `npsc-long`. whisper.cpp with medium takes about 30 s a pass there, so
its 80 passes alone run 40 minutes or more; lower `passes.transcribe` for that arm, or accept it.

Also unexplained: small's text on the English `window` clip changed between c03b8ce and 07d88d9 (verdict
32bdf17ab7665790 to 67d89585c26554bb), while every scored NPSC transcript stayed the same. Compare the two
texts with `brokkr run rost-bench -- transcribe` at both commits before calling it harmless.

## F511. Decide whether a second performance hunt is worth it

The first, worked on 20 and 21 December, predicted 1.5 to 2.5 times faster on the Xeon. Measured there: 16 %
faster for small and 18 % for medium. On bygg most changes gave 2 to 9 %; its 192 MB L3 hides most of the
weight traffic the Xeon pays for. The user's plan was a second hunt on codex, profile `write-l4`, if the first
did not speed things up enough. The user decides.

## F512. Nordlyd has not been tested on the user's speech

Nordlyd (NbAiLab `nordlyd-asr-qwen0.6b-dec26preview` and `-qwen1.7b-dec26preview`, Apache-2.0) is the National
Library's newer Norwegian speech model, built on Qwen3-ASR. Published results put it well ahead of nb-whisper
on spontaneous speech and dialects, but the dialect test set may have been in its training data, and the
Library advises against production use of this preview. A pure-Rust port is a new decoder, encoder front and
loader, perhaps 1,500 to 2,500 lines.

The user said no to running it on the recordings on 20 December, in favour of coding work. To test it, run
both sizes in reading and verbatim style on `recordings/second` and `recordings/dialect` against their keys,
beside nb-whisper small and medium. Notes, weights and a Python runner are in `research/nordlyd.md` and
`research/nordlyd/`, on bygg only.

Another Norwegian model, not tried: tinyasr's Bokmål model, about 35 MB, streaming, a claimed 9.5 % word error
rate on FLEURS. It is GPL, code and model.

## F513. Ideas from other engines, not tried

From a survey of other projects on 20 December. Its reports are in
`~/Programs/todo/stack-map/candidates/` on the machine where it ran.

- Cap the tokens by the length of the clip (Partii). `max_tokens` exists, but nothing derives it from the
  length, and setting it turns recovery off.
- Phrase boosting in the search (SamehASR, MIT). The prompt vocabulary barely helps.
- Show live words only once the beams agree on them (SamehASR). Our tentative text can still change.
- Check every kernel on the host at startup (SamehASR). Ours are checked only by tests.
- "Decode Early, Verify Late" (DEVL, arXiv:2611.20064, code in devl-rs), for low latency. Not read.
- Benchmark against transcribe.cpp, which reads our model files, faster-whisper int8 and wavo.

## F514. Words lost to the speech gates are unmeasured

røst drops pieces whose frames are all clearly quiet, and `Silero::speech` gives the second program the ranges
of a clip to transcribe. Nobody has measured what speech either loses. Score sentences with and without
silence around them, quiet and noisy speech and short phrases: whole, through `Silero::speech`, and through
the driver. Count lost and added words. The NPSC clips in `brokkr.d/speech` are a scored input. A probe,
`gate`, was begun in the ignored `research/swarm/p1-probe` on bygg; it held the build lock for too long, so
make it cheap before running it.

The other half is known: `Silero::speech` found nothing in 25 clips without speech, of which the engine wrote
words for 24, nor in 15 others with room sound, hum, typing, noise, tones and a ringing phone.

Also open: whether a prompted model types its vocabulary back on noise. On the one silent clip tried it did
not.

## F515. What stands in the way of crates.io

- The name `roest-cli` is taken, by a coffee roasting tool that also has `roest-client` and `roest-rs`. The
  program becomes `roest-dictation`, which was free on 22 December, as were `roest` and `roest-whisper`. The
  command stays `rost`.
- `repository` in the root manifest points at a private repository.
- The README ships with `roest-dictation` through a symlink, and its relative links will not work there.

Five agents looked at engine reuse, the AVX kernels, memory growth, double word detection and the live text
settings on 22 December. Each fixed what it found and advised shipping 0.1.0 with its changes, without waiting
for kdbrain. What can wait is in the hygiene notes and `notes/bugs.md`.

The crates go up in the order `roest-whisper`, `roest`, the program. No dry run has been made. The Linux
workflow packages all three and builds them from their packages, but does not try the upload.

## F517. The CI workflows have never run

`.github/workflows` was written on 22 December without running anything, by the user's rule. `release.yml` runs
the rest. Where the first run is most likely to fail:

- Rust 1.97.0. Every machine here runs nightly, so nothing has shown that the workspace builds there without
  warnings, which count as errors.
- AVX2 on the Intel Mac and Windows x64 runners. Without it the test of the detected kernel level fails and
  names what it found.
- Time under QEMU in `sandy-bridge.yml`. Guessed at 10 to 30 minutes a build, with a limit of 90.
- Tolerances in the tests, where math on macOS, Windows or ARM differs.
- The transcription check looks for "arktiske samarbeidet", from the reference text of `npsc-short.wav`.
  Nobody has checked that the small model writes exactly that.

A full release check was guessed to cost about $1, half of it macOS, and at most $4.70. GitHub Free includes
$12 of runner time a month.

Not covered: RISC-V, big-endian machines, Miri, and Clippy on the declared version. `sandy-bridge.yml` runs
under an emulator, so kdbrain itself still has to be tried.

The workflows download the Hey Jarvis model for tests. It is licensed for non-commercial use only.

`models`, `scripts` and `research` in `.gitignore` match at any depth, so git silently leaves out a new folder
with one of those names. `/models` and so on would match only at the root.

## F516. Two compiler bugs that reproduce on bygg

rust-lang/rust 165204 (the x86_64 stack probe overwrites r11) and 164295 (a vectorized loop counts one off)
reproduced on bygg's rustc and were open on 22 December. They can hit any of the user's projects. Drop this
when the installed compiler has both fixes.
