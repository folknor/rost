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

## HYG-004 - Nobody can list the tunables

All scopes. `reference/tunables.md` and `reference/whisper-tunables.md` are the index, but leave out:

- Engine: kernel tile and block sizes, weight, cache and instruction choices, retry stream, search order, most recovery
  settings, loader limits, the spin batch of 32.
- Live: feed chunk and waiting, capture queue.
- Listening: server discovery and version, every sound server limit and buffer, first-audio and idle limits, reopen wait, sample headroom,
  attempt and fault limits, quiet margin, clip grouping, warm-up.
- Program: diagnostic window, probe cutoffs, synthetic probe, playback limits, fallback screen width.
- Bench: anything beyond `bench.toml`. Experiments in `B/cli.rs`, `B/score/run.rs` and `B/windows.rs` have no list.

The kernel schedule, the loader's budget, the microphone retry, the preview constants and the log and dump queues have since been added. Separate format facts, resource limits and quality choices.
*Hold it with* a test that compares names and values in the tables to the code, or generates them. No check can tell whether a new literal is a
policy or a rationale still holds.

# Policies made up at each site

## HYG-037 - A bad sample means something different at each stage

Always-on, live, files, search, program. Capture takes any value. Wake refuses nonfinite chunks and clips the rest, VAD accepts up to 100 and resets, the spectrogram turns
nonfinite to zero, the pause search filters them but squares in `f32`, where large values overflow, and the WAV dump writes zero or full scale. So 101
clips for wake, is a fault for VAD and reaches Whisper, and a replay hears ordinary sound. Playback checks nothing after mixing.
A bare `f32` slice cannot show a wrong rate or stereo either. Check once at capture and at the public entrance, with a stated headroom. *Hold it with* a type for checked audio and one table of values through every
consumer.

# What the code should have been handed

## HYG-040 - Clocks and waits read directly

Always-on, program, threads, live, tooling. The watchdog, sound phases, typing limit, live-test, the driver's worker and the bench read `Instant` or sleep themselves. Capture
needs `CLOCK_BOOTTIME`, and finds out only after opening. The pool's waits cannot be set, so tests wait on the scheduler. Live-test times events when
it reads them. The bench replay can block its own observer in `feed`, and accepts a slowdown that overflows. Pass a clock and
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

## HYG-047 - The shutdown flag has many writers

Live, always-on, program, threads. The program now has one stop handle that sets the flag and wakes its main thread. The flag in the library still has many writers: the caller, the
driver's drop, its owner and a panicking worker, and setting it wakes nobody. Sharing it between drivers lets one stop the other. Separate the reason from a stop handle that
wakes. *Hold it with* a type whose only operation sets and wakes.

# Personal data

## HYG-053 - Types with dictated text can be printed by accident

All scopes but tooling. `Transcript`, `Segment`, `Update`, `Snapshot`, `FinalText`, `Prompt`, `Policy`, `SttConfig`, drafts, token lists, caches, audio buffers and sound messages derive `Debug`.
Nobody logs them today: ordinary logs have counts and lengths only, and `WindowReport` is logged field by field. Dropping memory does not erase it.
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

# Tests, benchmark and shipping

## HYG-061 - Tests write into the build folder and the sources

All scopes. `W/engine/tests.rs::load` writes `../../target/whisper-PID-thread.bin` by a guessed layout, overwrites, and leaves it after a panic. In an unpacked crate that can be Cargo's own
folder. WAV writer, config, dump and clip tests write in the crate folders and may ignore a failed cleanup. Cargo owns `target`. Use memory where possible, else a new folder per run under one ignored folder of ours, handed in by the runner. The hunters
propose different names for it. CI can use its own temporary folder. *Hold it with* a text rule on `target` and manifest paths, and a run from read-only
sources.

## HYG-062 - Tests that pass without testing

Always-on, tooling, files, decoder step, program. Wake and Silero tests succeed when models are missing, with a hidden message, even when asked for by name. The Whisper loader tests fail instead, and no workflow runs them.
Golden comparisons accept short, long or repeated rows. Two helpers resolve the model folder by themselves, and STT has no
override. Text rules cover four files. Make selected fixtures required, with one resolver per crate. *Hold it with* a count of cases that ran and a wider text rule.

## HYG-063 - Tests that depend on time, luck or the desk

Threads, live, search. The program's tests are done. What remains: pool tests in `W/pool.rs` wait without a limit or judge by milliseconds, cancel sweeps such as
`a_cancelled_window_is_no_window` in `W/encoder.rs` loop until success, and the tests of the live driver and the search have not been looked through. Use barriers and bounded waits.
brokkr already stops a test after 20 s.

## HYG-064 - Test helpers copied, and an oracle that shares code

Encoder, decoder step, threads, live, files, tooling. The same random stream is in `W/reference.rs`, W kernel and mel tests and `W/bench/kernel.rs`. `bits`, compute builders, protobuf writers and synthetic scores are repeated. The reference model
uses the real dequantizer and spectrogram, though it says it shares nothing. `assert_close` fails on all-zero results and lets large values hide small errors. Tests of
kernels run mostly on the best level found. `Box::leak` keeps each test decoder. Six of 25 bench kernels are run by `small_cases_give_the_same_output_on_more_threads`. Share the
stream, keep oracles independent, and run each level. *Hold it with* golden bits and tests over all variants.
