# Hygiene findings

1. An entry is removed entirely when completely resolved. No historical record
   stays here.
2. Stable IDs never change and are never reused; removal leaves a gap.
3. An entry adjudicated against, verified incorrect, or whose outcome is that no
   action is taken owes comments at the code sites it names - and, where the
   claim touches a documented contract, the relevant `reference/` or `docs/`
   page - before the entry is removed, so the finding is not hunted again.
4. Once all findings are resolved, the file gets deleted.
5. Finding IDs are never written into the code or other documents. They are
   stable only until this document is drained; the next hunt writes new ones,
   and they are never deduplicated through git history. Carry the context
   inline instead.

From nine readings of the source: encoder, decoder step, search, live, threads, always-on, program, files and tooling.
Nothing was run. The entries gather one value, policy, channel or assumption each, with the scopes that reported it, and
are not ranked. Defects found on the way are in `notes/bugs.md` and the `bugs-` files.

Paths: W is `crates/roest-whisper/src`, K is `W/kernels`, R is `crates/roest/src`, A is `crates/roest-dictation/src`, B is
`crates/rost-bench/src`. *Hold it with* says what could enforce the fix.

What the build can enforce today: `brokkr.toml` limits direct dependencies of three crates and has text rules for module
edges and a few constants. `clippy.toml` bans `exit`, `var` and `var_os`. The workspace lints deny unwraps, some casts and
holding a lock across an await. Nothing there catches `expect`, `.ok()` on a send, blocking while a lock is held, unchecked
arithmetic, printing in the libraries, or text in a `Debug`. The text rules match selected spellings, so aliases, `super` paths
and new files can pass.

# One value, more than one owner

## HYG-001 - The sample rate, frames and time grids

All scopes but decoder step. `SAMPLE_RATE` is 16000 in `W/lib.rs` and `R/audio.rs`. That copy is needed, since the engine has no dependencies and
roest can leave the engine out, and a const assertion ties them when `transcribe` is on. 512, 32 ms and `CHUNK_SAMPLES`
already derive from `R/vad/mod.rs`. Literal copies: the refusal text in `R/wav/mod.rs`, `A/pulse/fake.rs` (also 2048),
`A/pulse/tests.rs`, `A/pulse/wire.rs`, `B/engine/whisper_cpp.rs`, `R/vad/silero.rs` tests, W mel and engine tests, the readmes, and
`brokkr.d/speech/make.sh` and `npsc.sh`. `W/lib.rs` frames per second and `FRAME_MILLIS` in `W/units.rs` divide without checking that
it is exact, as `R/audio.rs` does. Three grids are all called frames: 32 ms, 10 ms, and 20 ms positions.

Keep independent wire and format fixtures literal. Format messages and incidental tests from the constant. A bare `f32` slice
cannot show a wrong rate or stereo, so offer a checked input at the boundary.
*Hold it with* const assertions, a text rule for literals in production, and a cross-crate test with the real detector frame.

## HYG-002 - Piece length, margins and preview limits

Search, live, program, files. `CONTEXT_MARGIN` in `R/transcribe/policy.rs` sets `LONGEST_CLIP`, `PIECE_FRAMES` and also the default preview
margin in `R/live/dictation.rs`, which calls itself independent: changing the final default moves previews and cuts. In
`R/segmentation.rs` 10 s is 312 frames both as the shortest piece and the longest preview, 2 s is 62 both as head start and longest
command, 6 s rounds up and 8 s down. Only two of the orderings are asserted. A bad retune of the others can panic or stop previews. Pause
length 3 is spelled there and in `R/vad/policy/cut.rs`. 28 s is repeated in readmes and references.

Give a resolved policy with units, rounding and separate defaults for previews. *Hold it with* const assertions on the orderings,
tests one frame each side, and a fallible constructor for overrides.

## HYG-004 - Nobody can list the tunables

All scopes. `reference/tunables.md` and `reference/whisper-tunables.md` are the index, but leave out:

- Engine: kernel tile and block sizes, weight, cache and instruction choices, prompt budget, retry stream, search order, most recovery
  settings, loader limits, the spin batch of 32.
- Live: the preview constants in `R/segmentation.rs`, preview defaults, feed chunk and polling, capture queue.
- Listening: server discovery and version, every sound server limit and buffer, first-audio and idle limits, reopen wait, sample headroom,
  attempt and fault limits, quiet margin, clip grouping, warm-up.
- Program: diagnostic window, probe cutoffs, synthetic probe, playback limits, fallback screen width.
- Bench: anything beyond `bench.toml`. Experiments in `B/cli.rs`, `B/score/run.rs` and `B/windows.rs` have no list.

The kernel schedule, the loader's budget and the microphone retry have since been added. Separate format facts, resource limits and quality choices.
*Hold it with* a test that compares names and values in the tables to the code, or generates them. No check can tell whether a new literal is a
policy or a rationale still holds.

## HYG-008 - Instruction sets are listed by hand in several places

Encoder, threads, files, tooling. `W/cpu.rs` and `entry!` in `K/simd/mod.rs` spell the same features, since attributes need literals. `KernelLevel::ALL`,
`Isa::all` and the macro list the levels separately, and `B/transcribe.rs` spells Avx and Avx2 and checks nothing on scalar. A missing level could
leave detection and tests blind. Helpers in `K/simd/x86.rs` take no proof value and are safe to call in that module, and a missed inline loses speed silently.

Level names are lowercase in `W/cpu.rs`, historical capitals in `B/report.rs`, and matched as log text by `.github/transcribe.sh`. Each workflow sets
`ROST_TEST_KERNEL_LEVEL`, and three repeat the value as a script argument. Without the variable the check is off. *Hold it with* one macro that
generates checks and attributes, one workflow value for both uses, and a rule keeping both mechanisms in their files.

## HYG-010 - Model geometry spelled where it is used

Encoder, live, always-on, files. The convolution width 3, its padding of two rows and stride two are separate in `W/model.rs`, `W/encoder.rs` and the loader. The
201 frequencies are computed in `W/mel.rs` and `loader/file.rs`, and half the window has two more names. Hidden width four times state is in
`Dims::hidden`, tests and the bench. Query, key, value order and which has a bias depend on loader, stacked views, cache scatter and head numbers
agreeing: a swap keeps every size right. In `R/wake`, 1760, 1280, 512, stride 160, 8 rows, skip 4 and 76 describe one geometry, and `zip`
would hide a mismatch.

Derive from one description each, and give each destination its layer and head. *Hold it with* const assertions, sentinels per role, and
independent expected values in tests.

## HYG-011 - Dictation settings are rebuilt in the program, the bench and the documents

Search, live, program, files, tooling. `R/transcribe/policy.rs` owns the defaults and the program follows it. `bench.toml` must repeat them, since Brokkr
reads it before building, and tests compare beam, margin, fallback and preview values. Not compared: score's literal fallback and cache, engine
weight and cache defaults, language, numeric limits (u16 margins against usize) and readme examples. The policy inherits timing, thresholds and repetition
stop from the engine, so an engine change changes dictation silently. The bench never uses configured vocabulary, language or VAD threshold.

Offer one resolved dictation profile that every consumer builds from. *Hold it with* a snapshot of every effective field and default-equality tests
for each entry point.

## HYG-012 - The word list becomes different prompts

Search, program, files, tooling. `A/config.rs` trims and checks entries, and `A/stt.rs` joins them with commas and always adds a period, so an entry with its
own ending gets two. `Prompt::new` trims a raw text, and `prompt` in `W/decoding/plan.rs` adds a space. The bench passes raw text, and its `words` prompt
has no final period. The readme's account of a list that does not fit is not what the refusal does. The limit is checked only after the whole text
is tokenized. Expose one tested conversion, and bound the bytes first. *Hold it with* a test on the resulting tokens for each entry point.

## HYG-023 - The same line is written in several places

Always-on, program, live. The shared lines now have one owner. What remains is a test: no test runs a whole sequence of events with overlapping dictations through the
commands and checks what is shown.

# Output, logging and errors

## HYG-025 - Log levels and missing context

Live, always-on, program, search, tooling. Speech detection reports every three seconds at info, wake words at debug. A dead worker and a slow consumer are logged as info,
like an ordinary cancel. A lost chunk warns once per chunk, although the driver joins the gap. Each connection logs at info, also for each chime. Typing
failures carry the dictation number only in an info span, so it can vanish at warn. Notes from the cleaner have no dictation, piece, phase or
warm-up mark. Failed previews and diagnostics are off by default. The load line lacks effective frames and why a thread count was
chosen. Whole `WindowReport`s are dumped in one line.

Define levels by effect, log allowed fields, and summarize repeats with a count and recovery. *Hold it with* captured-log tests for sequences.
Whether a line is useful needs a person.

## HYG-028 - The reason for a failure is lost on the way

Decoder step, encoder, search, live, threads, files, tooling. `Split::settle` turns every error but cancel into `DecodeFailed`. Score errors say window, depth and row, but not
operation, temperature or that rows were renumbered. A preview error becomes `None`, a job `Failed`. A failed retry exists only as a callback, which the bench
discards. Bench errors leave out the pass. In `Owner::schedule` and the typing handoff, a failed send is ignored.

Carry a small typed cause with stage, half and attempt, without text. *Hold it with* an exhaustive match on error kinds and tests of a failure in each half.

## HYG-030 - Panics on input a caller controls

Encoder, decoder step, threads, files. The public `bench` feature asserts on shapes, empty rows, ranges and layouts, some inside worker tasks. Attention checks shape first and layout only
inside the task. Public time and unit arithmetic is filed as bugs. Internal assertions are fine as they are. Give public constructors checked errors or
expose only prepared operations. *Hold it with* negative tests through the public feature.

# Policies made up at each site

## HYG-037 - A bad sample means something different at each stage

Always-on, live, files, search, program. Capture takes any value. Wake refuses nonfinite chunks and clips the rest, VAD accepts up to 100 and resets, the spectrogram turns
nonfinite to zero, the pause search filters them but squares in `f32`, where large values overflow, and the WAV dump writes zero or full scale. So 101
clips for wake, is a fault for VAD and reaches Whisper, and a replay hears ordinary sound. Playback checks nothing after mixing.
Check once at capture and at the public entrance, with a stated headroom. *Hold it with* a type for checked audio and one table of values through every
consumer.

## HYG-038 - What reading a file through the driver does not say

Live, search, tooling, program, files. `Dictation::run` is now the one runner, and `B/live/clock.rs` keeps its own loop because it keeps time. What remains: faults in speech
detection are dropped without a word in whole-file mode, and `feed` polls each millisecond and does not say how much it took.

# What the code should have been handed

## HYG-040 - Clocks and waits read directly

Always-on, program, threads, live, tooling. The watchdog, sound phases, typing limit, live-test, the driver's worker and the bench read `Instant` or sleep themselves. Capture
needs `CLOCK_BOOTTIME`, and finds out only after opening. The pool's waits cannot be set, so tests wait on the scheduler. Live-test times events when
it reads them. The bench replay can block its own observer in `feed`, waits forever at the end, and accepts a slowdown that overflows. Pass a clock and
wait policy. *Hold it with* a text rule on `Instant::now` and `sleep` outside named files.

# Shared state and order of calls

## HYG-042 - A caller's code runs while the pool is held

Decoder step, search, threads, live, files, encoder. `Cancel::check` runs inside the region between layers while workers spin, and inside the spectrogram cache's lock. A callback that waits for another
thread using the same engine deadlocks. (Two engines calling each other is filed as a bug.) The advice to be quick is only advice. The contended cache
computes everything again. Read a flag inside, and call the caller's code outside. *Hold it with* a type for the inner token, and a test with two callers.

## HYG-043 - The pool's safety argument spans three files

Threads. A borrowed job is safe only because `pool.rs`, `region.rs` and `task.rs` agree on opening, claiming, closing and acknowledging. Two wake protocols use
different locks. A worker lost outside its catch would hang the next region, and `threads()` counts finished ones. `Base` is safe only if each index
is claimed once. Nesting is tracked in thread-local flags shared by all pools, so owner and helper can choose different plans for the same work. After
stop, a helper can join the same region again. No failure was found on the normal path.

Put publication in one owner with guards, pass nesting as a value, and split slices beforehand where possible. *Hold it with* a model checker outside
the build, a text rule on unsafe code, and an aliasing check on small cases. Stress tests alone prove nothing.

## HYG-044 - A decoder batch is kept in step by position

Decoder step, search. Parents, tokens and requests are separate lists built in different functions, joined in stream order and split again by count. Equal lengths hide a swap,
also between windows. Prefill returns rows whose meaning, 0 first choice and 1 silence, is spelled in three functions. Step and prefill are
told apart by division. Whether a row is ranked or raw is decided twice. Idle streams lose their scores differently on each path. The raw
and ranked reductions implement one rule twice.

Submit one record per row, with named score positions and one entry point. *Hold it with* types, and a test that mixes streams, raw and ranked rows.

## HYG-045 - Caches rely on being reset

Encoder, decoder step, search. After a cancel, storage is half written and safe only because encode, project, reset and prefill always follow. `EncoderState` can be read with another
model's decoder of equal width. Commit does not check that every row and column was written, and the two projection paths publish at different points.
`BeamCache` uses one flag for open, abandoned and empty. Prefix length has two owners. Scratch readers and writers compute offsets separately. Returned views
include old data past the visible end. No fault was seen today.

Return a finished window or a ready stream as a type, and let the destination drive what must be written. *Hold it with* compile-fail tests and poisoned
buffers over shrinking windows.

## HYG-046 - Sizes are worked out again from the weights

Encoder, decoder step, files, threads. `Dims` is validated, but width, layers, heads, context and rows are derived again by division in the encoder, decoder, layers and kernels. Decoder and
audio heads can differ. Pass one checked layout with the model. *Hold it with* private fields and one constructor.

## HYG-047 - The shutdown flag has many writers

Live, always-on, program, threads. The program now has one stop handle that sets the flag and wakes its main thread. The flag in the library still has many writers: the caller, the
driver's drop, its owner and a panicking worker, and setting it wakes nobody. Sharing it between drivers lets one stop the other. Separate the reason from a stop handle that
wakes. *Hold it with* a type whose only operation sets and wakes.

# Growth and memory

# Personal data

## HYG-053 - Types with dictated text can be printed by accident

All scopes but tooling. `Transcript`, `Segment`, `Update`, `Snapshot`, `FinalText`, `Prompt`, `Policy`, `SttConfig`, drafts, token lists, caches, audio buffers and sound messages derive `Debug`.
Nobody logs them today: ordinary logs have counts and lengths only. One new field in `WindowReport` would change that. Dropping memory does not erase it.
Redact `Debug` and log allowed fields. *Hold it with* a marker text through success, failure and cancel, searched for in all output.

# Code nobody needs

## HYG-056 - Dead or test-only parts

By the scopes in parentheses. External users of the libraries cannot be seen from here, so public items need a check with the second program first.

- The second `Devices` branch in `A/lib.rs`, the unread rolling rise count, and the reaper's unused exit status (program).
- `AudioError::NotOpen` and a cached open error, never seen in normal running (always-on).
- The refusal answers of `RecordingHook`, used only by tests, and `seal_rest`, a wrapper (live, always-on).
- `Model.opsets`, read but never checked. That is part of a filed bug, so use it rather than remove it (always-on, files).
- `load` and `Model` in `W/bench.rs`, with no bench user. `observe_cuts`, `CutObserver` and `depth_db`, used only by tests (search, files, tooling, encoder).
- `Decoder::next_window` outside `new`, `Streams::Many` beyond two, `convolve` for quantized weights and the impossible scalar rounded branch in
  `split_heads` (decoder step, encoder).
- `B/wav.rs`, which only forwards, and `live.lua` over `live_replay.lua` (files, tooling).
- `R/lib.rs` silences dead code and unused imports for the whole ONNX module (files, tooling).

Not dead, though they look it: the old kernel case beside `attention-encoder-v2`, the version 1 report adapter, scalar, bf16, `decoder_weights`, the old
cookie path and older Silero networks. *Hold it with* dead-code checks across feature sweeps.

# What it assumes about the machine

## HYG-059 - Ctrl+C can wait for a hung ydotool

Program. After Ctrl+C or SIGTERM, a text that is being typed is finished, so that no half text is left. If `ydotool` hangs, that wait lasts up to the limit for the text, 410 s for
5000 bytes, unless Ctrl+C is pressed again. The log says so while it waits.

# Tests, benchmark and shipping

## HYG-061 - Tests write into the build folder and the sources

All scopes. `W/engine/tests.rs::load` writes `../../target/whisper-PID-thread.bin` by a guessed layout, overwrites, and leaves it after a panic. In an unpacked crate that can be Cargo's own
folder. WAV writer, config, dump and clip tests write in the crate folders and may ignore a failed cleanup. Cargo owns `target`. Use memory where possible, else a new folder per run under one ignored folder of ours, handed in by the runner. The hunters
propose different names for it. CI can use its own temporary folder. *Hold it with* a text rule on `target` and manifest paths, and a run from read-only
sources.

## HYG-062 - Tests that pass without testing

Always-on, tooling, files, decoder step, program. Wake and Silero tests succeed when models are missing, with a hidden message, even when asked for by name. The Whisper loader tests fail instead, and no workflow runs them. The
counting test checks nothing on scalar. Golden comparisons accept short, long or repeated rows. Two helpers resolve the model folder by themselves, and STT has no
override. Text rules cover four files. Make selected fixtures required, with one resolver per crate. *Hold it with* a count of cases that ran and a wider text rule.

## HYG-063 - Tests that depend on time, luck or the desk

Threads, always-on, program, tooling, live, search. Pool tests wait without a limit or judge by milliseconds. Capture, playback and ydotool tests use real delays near real limits, and fake-server writes and
joins can hang. Some assume that "no such file" does not exist, or that `Cargo.toml` does. Cancel sweeps loop until success. Hardware tests can use the real microphone and
speaker when a pattern matches them, fall back to the default on a bad name, and set the global logger. Use barriers, fake clocks, an outer limit, and
explicit hardware settings. *Hold it with* a per-test time limit and separate targets.

## HYG-064 - Test helpers copied, and an oracle that shares code

Encoder, decoder step, threads, live, files, tooling. The same random stream is in `W/reference.rs`, W kernel and mel tests and `B/kernel.rs`. `bits`, compute builders, protobuf writers and synthetic scores are repeated. The reference model
uses the real dequantizer and spectrogram, though it says it shares nothing. `assert_close` fails on all-zero results and lets large values hide small errors. Tests of
kernels run mostly on the best level found. `Box::leak` keeps each test decoder. Six of 25 bench kernels are run by the test named "every kernel". Share the
stream, keep oracles independent, and run each level. *Hold it with* golden bits and tests over all variants.

## HYG-068 - Rules that miss part of what they protect

Tooling, files, live. What remains: the published program leaves out the test sounds, so its unpacked tests compile, but the test of sound formats would fail if run.
