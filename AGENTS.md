# Røst v2 - Voice-to-Keystrokes Dictation (Rust)

Always-on wake word → Norwegian dialect STT → `ydotool` types into the focused window.
Single Rust binary. CPU-only (5900X, 32GB RAM). No Python. No CUDA.

## Rules

### General rules

- Don't use gremlins! Em-dash, en-dash, strange quotes, whatever - they're all verboten.
- Don't remind the user of the rules. They wrote them, so they know them.
- The user can exempt you from any rule at any time.
- The user's recordings never go into git: no audio, and no texts of what was said. Paths in notes are fine.
- `LLM.md` is the user's own document. Do not edit it or file findings about it.
- If brokkr lacks something, bring it to the user. Never work around brokkr.

### Code we may not use

- **franken_whisper** (Dicklesworthstone): do not fetch, read, run or copy it. Its license has a rider that grants no rights to OpenAI, Anthropic or anyone acting for them, and counts copying, testing and analyzing as use.
- **webgpu-runtime** (Mratter): no license was found, so nothing may be copied from it.
- **tinyasr**: GPL-3.0, its models too. Ideas only, never code.

### Bash rules

- Never read or write from `/tmp`. All data lives in the project.
- Never run raw `cargo`, `curl`, `pkill`. Use `brokkr`.

## Commands

Use `brokkr` (not `cargo`) for check/test/clippy. Output is never capped or scoped: every diagnostic prints, every time. Errors in files with unstaged changes are listed first.

- `brokkr run` - replaces cargo run. Never pass `--release`: `brokkr.toml` sets `[bin] debug = true` on purpose, and the dev profile builds the engine crates at full optimisation
- `brokkr check` - gremlins + clippy + all tests, but not doctests
- `brokkr check -p roest -- --doc` - the doctests of `roest`, its README among them. The same for `roest-whisper`
- `brokkr check -p <crate>` - scope to one package
- `brokkr check -- --test <file>` - forward args to `cargo test` (args after the second `--` go to the test binary)
- `brokkr test -p <crate> <NAME>` - run unit and integration tests matching a case-sensitive substring. Use `brokkr check -p <crate>` for the whole package.
  - This workspace requires `-p` (`--package`) and runs one `--all-features` sweep in dev mode by default (`[test] debug = true` in `brokkr.toml`).
  - Each matching harness runs separately with `--include-ignored` and `--nocapture`. Brokkr streams test output and reports pass or fail with elapsed time per harness. The selected profile sets the test thread count, defaulting to one.
  - `--timings` lists the tests that ran, slowest first, excluding build time.
  - `--debug` or `--release` overrides the sweep's build profile, which in turn overrides `[test] debug`. A sweep requiring the other profile is skipped. `BROKKR_TEST_BIN_DIR` points to the selected build directory.
  - `--sweep <LABEL>` selects one named sweep from the default profile.
  - `-N, --repeat <N>` repeats the matches N times per sweep. `-j, --jobs <N>` sets parallel compile jobs.
  - `--timeout <SECS>` runs each matching test in its own process and sets the time limit for that entire process.

- `brokkr bench` - the benchmarks. `brokkr.d/bench.toml` says what each measures, how to compare
  engines or commits, and how to read the results. Their program is `crates/rost-bench`.

A healthy `brokkr check` finishes well under 4 minutes. If it does not, something is wrong - kill it and investigate.

The brokkr lock serializes demanding work across all the user's projects. Before a benchmark, work out rounds x arms x the time of one run, and keep it to what the spread needs, usually one to three rounds.
No benchmark holds the lock for more than 15 minutes at a time. Split a longer one into several invocations, so that
others get their turn in between.

## Before a release

The GitHub Actions workflows in `.github/workflows` run only when started by hand. Before any release, push the commit to be released, run `release.yml` ("Release check") on it, which runs all the others, and release only when it passes. Each of the others can also be started alone. The user starts them, or asks for it explicitly: `gh workflow run release.yml --ref master`. They cover what our own machines do not: other platforms and CPUs, and the Rust version declared in the root `Cargo.toml`, since every machine here runs nightly. Also run the checks in `reference/whisper-cpu.md`. Complete `.github/release.md` for the exact commit to publish.

The user publishes, with `BROKKR_CARGO=1 cargo publish -p roest-whisper -p roest -p roest-dictation`, after the same command with `--dry-run`. The variable lets the build past brokkr's guard while another project holds the lock. Then tag the published commit, such as `v0.1.0`, and make a GitHub release from the changelog.

The crates depend on each other by exact version, such as `=0.1.0`. Raise those together with `version` in the root `Cargo.toml`, and add an entry to `CHANGELOG.md`. `crates/roest-dictation/README.md` is the program's page on crates.io, for people without the repository. The root `README.md` is for those who have it.

## Machines

- **bygg** - Development and benchmarks. Ryzen 9950X3D2, 16 cores, 192 MB L3
- **plantasjen** - Where røst runs, the user's own working machine. Development and benchmarks too: with everything demanding behind the brokkr lock, nothing else disturbs a run. Ryzen 5900X, 12 cores in two groups of 6 with 32 MB L3 each. Do not touch the natle servers on it
- The ignored parts of `research/` and `recordings/` are not in git, so each machine has its own
- **kdbrain** - The customer's machine, which runs the second program. Xeon E5-1650 (Sandy Bridge): AVX, no AVX2, FMA or F16C, 6 cores, 12 MB L3. CPU only, since its Quadro 4000 is no help. A run takes 3 to 4 times as long as on bygg, and whisper.cpp far longer. A non-interactive ssh shell needs `PATH=$HOME/.cargo/bin:$PATH`

Code reaches other machines only through `cowbell --apply -p røst`, never by copying files. The user allows that command at any time, always scoped with `-p røst`. Models are not in git: they are copied by hand, and only with the user's yes.

## Architecture

```
mic (PulseAudio protocol, 16kHz) → [crossbeam bounded(256)] → Wake Word (roest::wake)
                                          │ wake word detected
                                          ▼
                                     VAD + Capture
                                          │ silence / submit word / cancel word
                                          ▼
                                     nb-whisper STT (crates/roest-whisper)
                                          │ previews while speaking, final text at the end
                                          ▼
                                     ydotool type → focused window
```

Everything between the microphone and the output is one driver, `roest::live::Dictation`
(`crates/roest/src/live/dictation.rs`). `rost`, `live-test`, `probe-dictation`, `transcribe` and
any program that embeds the library all run it: they push audio and read `Update`s. Every
dictation that starts ends once, with `Done` (the final text, and the text last shown before
it ended) or `Abandoned`. `rost` runs it without previews, since it shows nothing before typing;
the final text does not depend on that.

## Project Layout

The root `Cargo.toml` is a virtual workspace manifest. Version and shared metadata are in its `[workspace.package]`, and every crate inherits them.

- **crates/roest-dictation/** - The program, package `roest-dictation`, binary `rost`. Everything is in its library target `roest_dictation` (`src/lib.rs`, not an API); `src/main.rs` only calls `roest_dictation::run()`. Targets are declared, not discovered
- **crates/roest-whisper/** - Whisper speech-to-text library in pure Rust, shared with a second program on a CPU without AVX2. No dependencies, no C. Its modules are private: programs use what `lib.rs` exports, and `rost-bench` gets single stages and fixed kernel cases from `src/bench.rs` through the feature `bench`
- **crates/roest/** - The rest of the library, one module per Cargo feature of the same name. Depends only on `roest-whisper` (for `transcribe` and thus `live`)
  - `src/audio.rs` - The sample rate, which samples are audio, conversion to and from 16-bit samples, and time in a stream, for every module
  - `src/input.rs`, `src/diagnostic.rs` - Files read up to a limit, and errors, paths and foreign names on one line. For every module and the program. A text rule in `brokkr.toml` refuses other whole-file reads
  - `src/fourier.rs` - The Fourier transform of `vad` and `wake`, in place of the matrix in their model files, which must be the one it stands for
  - `src/onnx/` - Reads what is in an ONNX file, without running it. Private to the crate. `roest::fnv1a` lives in `src/digest.rs` and also serves benchmarks
  - `src/vad/` (`vad`) - Silero VAD in pure Rust, and what decides where speech starts and stops, for live audio and for whole clips. Also for the second program
  - `src/transcribe/` (`transcribe`) - Whisper options for finals and previews, the window limit used to cut pieces, `Cleaner` for a piece or whole clip and `FinalText` for rendering pieces
  - `src/live/` (`live`) - Dictation, for røst and for the second program alike: `Dictation`, the driver from audio to `Update`s, through the listener into pieces, each transcribed and cleaned by `transcribe`, with the text that will not change told apart from the text that may while someone speaks, and the final text at the end. `brokkr bench live` replays recordings through it and times it, and `rost-bench score --live` scores its text
  - `src/wake/` (`wake`) - Mel, streaming embeddings and openWakeWord classifiers in Rust. Reads ONNX files at startup. `brokkr test -p roest word` checks the installed classifiers and compares with saved ONNX Runtime results
  - `src/listen/` (`listen`) - The listener: wake word, recording and end of a dictation, from `vad` and `wake`. Logs nothing; an observer gets what is worth reporting, and the program's `crates/roest-dictation/src/listener.rs` and `wakeword.rs` turn that into log lines
  - `src/wav/` (`wav`) - PCM-16 WAV for recordings and benchmarks
- **crates/rost-bench/** - What `brokkr bench` runs. The only crate that uses whisper.cpp, to compare with, and only with its feature `comparison`
- **research/** - Analysis of 15 Rust voice/STT projects, `SUMMARY.md` has consolidated findings

## Debugging the audio pipeline

When the wake word doesn't fire or STT looks off, work from the bottom of the pipeline up.

`ROST_DUMP_WAV=recordings/dump.wav brokkr run` writes the 16kHz mono stream that røst hears to a PCM-16 WAV file (sized correctly on graceful Ctrl+C shutdown, while a second Ctrl+C exits immediately and may leave it incomplete). Open it in any player to verify the audio actually fed into the models is clean, full-amplitude, and not chipmunked or muffled. This is the single most useful sanity check - confirms mic selection, channel mixdown and the sound server's resampling in one go. A dump stops and finalizes at the RIFF size limit (about 37 hours). It has everything the microphone gave: speech outside dictations, cancelled speech and audio that the driver refused. Audio from both sides of an interruption ends up back to back in it, without a mark. It is written on a thread of its own, and if the disk falls more than a minute behind, chunks are left out and a warning says how many. So a replay can differ from what røst did live. røst refuses to start if the file already exists, so remove the old one first.

`brokkr run -- transcribe recordings/dump.wav` runs that WAV through the loaded whisper model and prints the transcription. Useful when you suspect STT is misbehaving (or to confirm you really said what you think you said). The Norwegian nb-whisper model will romanize English phonetically (English "Hey Jarvis" → "Hei Jarvis") - that's not a bug, just the language model doing its job.

`brokkr run -- probe-wakeword recordings/dump.wav` feeds the WAV through the wake-word pipeline and prints per-classification confidences for the wake word and any configured submit and cancel words. Anything >0.01 is printed, and every rise whatever its score, with the time in the recording where the audio it was computed from ends (`embedding_end`). Each rise across the threshold is marked: a rise while idle is what wakes røst. One phrase can dip and rise twice, which is harmless live because the first rise already starts listening. Use it to confirm the wake-word model sees the configured phrase in the recording. A clean utterance should peak >0.9; if you see flat noise (max <0.05), the pipeline is broken upstream of the classifier (mel scaling, embedding step, channel layout).

`brokkr run -- probe-vad recordings/dump.wav` feeds the WAV through Silero VAD and prints the speech probability of every frame >0.05, and of every frame judged as speech at the configured threshold, with the time from the start of the WAV to the start of the frame (`frame_start`). Before the recording it runs three synthetic signals (silence, sine, noise), each one frame repeated 30 times, and prints the last score of each, so you can sanity-check that the model is loaded correctly. Clean speech should peak at 1.0; if all frames are near zero, the model invocation is wrong (input shape, context buffer, sr tensor type or shape).

The main loop also logs a `Word detector diag` line per configured word roughly every 3 seconds of audio at debug level (from the listener's observations, in `crates/roest-dictation/src/wakeword.rs`) with `max_confidence`, `max_audio_peak`, `classifications` and `rises` (across the threshold) for the window - quick way to see whether audio is reaching the detector and how close it's getting to threshold.

`brokkr run live` (the `live-test` subcommand) listens on the microphone like røst, on the same driver, but shows instead of types: a green light at the wake word, the live text while you speak, a ring (terminal bell) when the listener decides you stopped and why, then the final text after an enter mark (what røst would type), with the live text it replaced below it where the two differ, and back to waiting. The live text redraws in place. `brokkr run live --quiet` hides the log below warnings. Nothing goes to `ydotool`.

`brokkr run -- probe-dictation recording.wav` feeds a 16 kHz mono PCM-16 WAV through the same driver as røst. It reports wake-word detections, recording cuts and how dictations end. With `--show-text` it also prints each piece's text and the text that would be typed. It bypasses the microphone and `ydotool`.

`brokkr run -- transcribe recording.wav` is the whole file as one dictation, with no wake word: cut into pieces and cleaned as røst types a dictation.

Requires the system package `ydotool`. `crates/rost-bench` with its feature `comparison`, and so
`brokkr check`, also needs `libopenblas-dev`, cmake and libclang for whisper.cpp. Its BLAS include path is set in `.cargo/config.toml`.
`brokkr check` also compiles speech detection for a browser, which needs `rustup target add wasm32-unknown-unknown`.
Runtime requires a PulseAudio server or PipeWire with `pipewire-pulse` (`crates/roest-dictation/src/pulse.rs` speaks its protocol over the socket, nothing native is linked), `ydotoold` running and the user in the `input` group (or some other path to `/dev/uinput`).

## Key Concepts

- **The driver's threads** - the audio thread only pushes into the driver's mailbox, which never blocks: audio beyond its budget is refused, and the dictation going on ends there as interrupted. One owner thread holds the state and one worker runs one transcription at a time, so a final that is ready is handed over even while no audio comes
- **Bad samples** - a sample is audio if it is finite and at most `roest::audio::MAX_SAMPLE` in size. What takes audio in `roest` and the capture check that with `audio::check`, and nothing else decides it. From the driver's mailbox and `WakeWords` to the models samples are `audio::Sample`, which only that rule makes, so a new consumer that judges samples takes those. The recording keeps plain numbers for the engine. In a stream a bad sample is a gap: what came before it still counts, and a capture ends there and is opened again. A clip that is all there is refused whole. Samples past full scale stay as they are, except for the wake models and WAV files, which cannot hold them. The engine has no full scale: it hears any finite sample, and others as zero (`heard` in `crates/roest-whisper/src/mel.rs`)
- **Cancellation** - a job the driver no longer wants is revoked. `Dictation::cancel` is never refused and waits for no audio: until its `Done` is sent, a dictation can be dropped. A new wake leaves finished dictations queued in order. A stop takes part in the same decision: once `StopHandle::stop` returns, no `Update` but `Abandoned` is sent. While røst listens, the driver has the only stop state in the program, and the main loop looks at it. A stop does not take back the finished texts that wait to be typed, since a crash of the driver is one too: they are typed first, and then the panic goes on. Only the user takes them back, with the first Ctrl+C or SIGTERM, which the signal handler itself records before the driver is stopped (`signals::interrupted`). The typist checks that last, just before typing. A text that is already being typed is finished before røst exits. A second signal, or one before røst listens, ends the process at once, by that signal (`crates/roest-dictation/src/signals.rs`).
- **nb-whisper** normalizes Norwegian dialects to written standard (Bokmål). It still gets many dialect words wrong. The user's answer is live text, so that the speaker sees mistakes and corrects them, and no fine-tuning. Measured accuracy is in `reference/performance.md`
- **Models**: nb-whisper GGML on HuggingFace, openWakeWord ONNX, Silero VAD ONNX. `models.tsv` pins the source, size and hashes of each. `bash .github/check-models.sh` compares it, offline, with the program's readme, `config.toml`, `bench.toml` and the names in the code. `roest::vad` runs Silero itself and accepts only files whose network it knows (`KNOWN` in `crates/roest/src/vad/file.rs`)
- **Submit/cancel words** (optional): openWakeWord detectors that end listening early or discard speech
- **`wake::FrontEnd`** in `crates/roest/src/wake/front_end.rs`: mel and embedding stages of openWakeWord, used by `WakeWords`. Each mel call gets 1760 samples, 480 of them history.
- **`WakeWords`** in `crates/roest/src/listen/words.rs`: one front end feeds the wake, submit and cancel classifiers. It gets all audio in every state and is never reset between states, so no word starts out deaf. A word is heard when its score rises across the threshold
- **Output**: transcribed text is typed into whatever window has focus via `ydotool type`

## Style

- Rust 2024 edition
- `anyhow` for errors, `tracing` for logging
- Keep modules small and focused - no monolithic files
- Prefer `try_send` / lock-free over `Arc<Mutex<>>` in audio paths

## Document folders

The standing layout, across every project. Three live folders plus one retired,
split by durability first, subject second.

| Folder | Contents | Rule |
|---|---|---|
| `reference/` | Durable in-repo reference for anyone working on or with the code - how the thing is built and why: `architecture.md`, `technical-implementation-spec.md`, `performance.md` (the durable record of measured numbers over time), invariants, protocol contracts | Citable from source as a source of truth. What it says must be true. |
| `docs/` | Durable in-repo documentation of how the thing is used - guides, CLI reference, the consumer-facing API surface. Sometimes exposed as a hand-edited VitePress gh-pages site | Same must-be-true rule. |
| `notes/` | Transient - work items (`todo.md`), future plans, hypotheticals, bug reports, research, analysis. Things that will die | No truth guarantee. Nothing durable cites it. |
| `plans/` | Retired | Plan documents are transient: they go in `notes/`. |

`reference/` and `docs/` are both durable and both binding. The difference is
subject, not audience: `reference/` covers how the thing is built and why - what
you need in order to change it safely - while `docs/` covers how it is used. A
developer or library consumer reads both. Where a project publishes a site,
`docs/` is what gets published; the folder means the same thing either way.
`notes/` is neither durable nor binding, which is the whole point of keeping it
separate: a document that may be wrong must not sit where a document that must
be right is expected.

The dependency direction is therefore one-way. `notes/` may cite `docs/` and
`reference/`; nothing durable may cite `notes/` - not a code comment, not
`docs/`, not `reference/`. A code comment must carry its full context, because
it outlives the note.

**Root-level convention files are exempt.** `AGENTS.md`, `CLAUDE.md`,
`README.md`, `LICENSE`, `CHANGELOG.md` and their kin are found by tooling and by
convention at the repository root, and stay there. These folders govern
documents we chose where to put, not files whose location is dictated.

In `notes/`, `docs/` and `reference/` alike, avoid citing source line numbers -
they drift fast.
