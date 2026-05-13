# Røst v2 - Voice Home Assistant (Rust)

Always-on wake word → Norwegian dialect STT → Claude Code → TTS → speaker.
Single Rust binary. CPU-only (5900X, 32GB RAM). No Python. No CUDA.

## Rules

### General rules

- Don't use gremlins! Em-dash, en-dash, strange quotes, whatever - they're all verboten.
- Don't remind the user of the rules. They wrote them, so they know them.
- The user can exempt you from any rule at any time.
- Subagents must always be launched in the foreground, (never use `run_in_background: true`) so the user can approve tool requests.

### Memory rules

Do not use your Memory functionality. Do not read, write, or update memories. Do not suggest saving things to memory. Durable context belongs in CLAUDE.md or the relevant docs.

### Bash rules

- Never use `sed`, `find`, `awk`, `head`, `tail`, or complex bash commands.
- Never run `git` with `-C <path>`
- One Bash() invocation === one command
- Never chain commands with `&&`.
- Never chain commands with `;`.
- Never chain/pipe commands with `|`. Exception: piping into `review` is allowed (writing scratch prompt files is wasteful).
- Never capture stdout into env vars (`UUID=$(...)`).
- Never read or write from `/tmp`. All data lives in the project.
- Never run raw `cargo check`, `cargo clippy`, `cargo test`, `curl`, `pkill`. Use `brokkr`.

### git commit rules

- Never commit markdown changes alone. Bundle them with upcoming code commits.
- When committing other changes: always tag along markdown files if dirty.
- Write substantive engineering-focused commit messages.
- Has `Cargo.lock` changed? Commit it.
- Never `git push` unless the user explicitly asks. Stop after the commit.

## Multi-Agent Orchestration

Do NOT use worktree isolation for parallel agents. Instead, launch agents in the same tree with strict file ownership - zero overlap.

Agent coordination rules:
- Each agent gets exclusive ownership of specific files. No two agents touch the same file.
- Agents must NOT run `cargo` or `brokkr`. The orchestrator validates between agents.

## Commands

Use `brokkr` (not `cargo`) for check/test/clippy. By default output is filtered to changed files and capped at 20 diagnostics per phase.

- `brokkr check` - gremlins + clippy + all tests (changed-files scope)
- `brokkr check --all` - show every diagnostic, no cap, no scope filter
- `brokkr check -p <crate>` - scope to one package (e.g. `-p rtsk`, `-p app`, `-p squeeze`)
- `brokkr check -- --test <file>` - forward args to `cargo test` (args after the second `--` go to the test binary)
- `brokkr test -p <crate> <NAME>` - release-mode focused single-test runner. Always passes `--release --include-ignored --nocapture --test-threads=1`. `<NAME>` is a case-sensitive substring filter (matches both unit and integration tests). Streams the test's own stdout/stderr live and prints a `[test] PASS/FAIL` footer with wall time. Defaults to `--all-features`; runs a second sweep if `[check].consumer_features` is set in `brokkr.toml`. Gated off for litehtml/sluggrs (use `brokkr visual` there).
  - `-p, --package <PKG>` - cargo package. Required in this workspace - no default package, and overrides `[test] default_package` in `brokkr.toml` if set.
  - `-N, --repeat <N>` - run the test N times per sweep (flaky-test hunting).
  - `-j, --jobs <N>` - parallel cargo compile jobs.
  - `--raw` - bypass output filtering, print everything cargo emits.
  - `--debug` - build and run the test in dev profile instead of release. Use this for subprocess-lifecycle / IPC / boot-path tests where release-LTO compile time (3-4 min for the full workspace) dominates wall time and the optimization level doesn't change the behavior under test. `BROKKR_TEST_BIN_DIR` points at `<target>/debug` accordingly.

A healthy `brokkr check` finishes well under 4 minutes. If it does not, something is wrong - kill it and investigate.

Never run `cargo|brokkr fmt`. Formatting is the user's call - leave whitespace, line breaks, and import ordering as written.

## Architecture

```
cpal mic → [crossbeam bounded(64)] → Wake Word (ONNX/ort)
                                          │ wake word detected
                                          ▼
                                     VAD + Capture
                                          │ silence / submit word / cancel word
                                          ▼
                                     nb-whisper STT (whisper-rs + openblas)
                                          │
                                          ▼
                                     Command matching
                                          │
                                     ┌────┴────┐
                                     ▼         ▼
rodio playback ← TTS (espeak-ng + ONNX) ← claude -p
```

## Project Layout

- **src/** - Rust source (the v2 project)
- **research/** - Analysis of 15 Rust voice/STT projects, `SUMMARY.md` has consolidated findings
- **v1/** - Old Python prototype (WebSocket server, phone UI, faster-whisper). Archived, not actively developed.

## Building

```bash
cargo build                              # debug build
cargo run                                # run the voice assistant
cargo run -- enroll --name submit        # enroll a custom word
cargo run -- detect --name submit        # test detection of enrolled word
```

Requires system packages: `libasound2-dev`, `libopenblas-dev`
BLAS include path is set in `.cargo/config.toml`.

## Key Dependencies

| Crate | Purpose |
|-------|---------|
| `cpal` 0.17 | Audio capture |
| `rodio` 0.22 | Audio playback |
| `rubato` 1.0 | Sinc resampling to 16kHz |
| `whisper-rs` 0.16 | whisper.cpp bindings (+ openblas) |
| `ort` 2.0.0-rc.12 | ONNX Runtime (wake word, VAD, TTS) |
| `espeak-rs` 0.1.9 | espeak-ng phonemization for TTS (compiled from source) |
| `crossbeam-channel` 0.5 | Bounded channels between pipeline stages |
| `clap` 4 | CLI subcommands (enroll, detect) |

## Key Concepts

- **Sessions are per-folder**: `claude -p --resume <id>` only works from the same cwd
- **Pipeline stages** connected by bounded crossbeam channels - never block the audio thread
- **`AtomicU64` interrupt counter** for cancellation - all stages check expected value
- **nb-whisper** normalizes Norwegian dialects to written standard (Bokmål)
- **Models**: nb-whisper GGML on HuggingFace, openWakeWord ONNX, Silero VAD ONNX
- **Submit/cancel words** (optional): openWakeWord detectors that end listening early or discard speech
- **Custom word enrollment**: record samples → extract embeddings → DTW matching (no ML training)
- **`EmbeddingExtractor`** in `embedding.rs`: reusable mel+embedding pipeline (stages 1-2 of openWakeWord), shared by `WakeWordDetector` and enrollment/detection CLI
- **User-defined commands** support `{text}` substitution for dictation via `wtype`

## Style

- Rust 2024 edition
- `anyhow` for errors, `tracing` for logging
- Keep modules small and focused - no monolithic files
- Prefer `try_send` / lock-free over `Arc<Mutex<>>` in audio paths
