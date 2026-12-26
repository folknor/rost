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
are not ranked. Defects found on the way are in `notes/bugs.md`.

Paths: W is `crates/roest-whisper/src`, K is `W/kernels`, R is `crates/roest/src`, A is `crates/roest-dictation/src`, B is
`crates/rost-bench/src`. *Hold it with* says what could enforce the fix.

What the build can enforce today: `brokkr.toml` limits direct dependencies of three crates and has text rules for module
edges, a few constants, and where the libraries have unsafe code. `clippy.toml` bans `exit`, `var` and `var_os`. The workspace lints deny unwraps, some casts and
holding a lock across an await. Nothing there catches `expect`, `.ok()` on a send, blocking while a lock is held, unchecked
arithmetic, printing in the libraries, or text in a `Debug`. The text rules match selected spellings, so aliases, `super` paths
and new files can pass.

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

## HYG-043 - No tool checks the pool's safety argument

Threads. The argument for lending a loop to other threads is in `W/pool/loan.rs`, the one for cutting data between them in `W/pool/split.rs`, and a text
rule keeps unsafe code out of the other files of the pool. Both were argued from the source and stress tested on x86, which orders memory more strictly than the argument
assumes. Nothing explores the interleavings and the weaker orders that it allows, or checks aliasing and lifetimes while the tests run.

*Hold it with* Miri over the tests in `W/pool`, with several seeds, for aliasing, lifetimes and some weak orders, and loom, which explores
interleavings and orders on small cases within its own model, over `loan.rs` and `parking.rs` themselves rather than a copy. loom is a dependency, which the engine may not have, so it needs a harness outside the workspace.
brokkr can run neither yet, which is filed there.

## HYG-045 - Caches rely on being reset

Encoder, decoder step, search. After a cancel, storage is half written and safe only because encode, project, reset and prefill always follow. Only the projected audio refuses to be read before it is whole. `EncoderState` can be read with another
model's decoder of equal width. Commit does not check that every row and column was written, and the two projection paths publish at different points.
`BeamCache` uses one flag for open, abandoned and empty. Prefix length has two owners. Scratch readers and writers compute offsets separately. Returned views
include old data past the visible end. No fault was seen today.

Return a finished window or a ready stream as a type, and let the destination drive what must be written. *Hold it with* compile-fail tests and poisoned
buffers over shrinking windows.
