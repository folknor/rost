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

## HYG-003 - 320 ms and other equal times that mean different things

Live, always-on, program. `MIN_WORD_GAP` accepts exactly ten quiet frames, `MAX_GAP` in `R/vad/policy/attempt.rs` resets on the eleventh, and
the preview lead-in is only padding. `FAULT_LIMIT` and the silence default are both 62 frames. `R/vad/policy/clip.rs` pads 300 ms, and
`B/windows.rs` rolls 256 ms. Name them apart and share only what must agree. *Hold it with* one table test at 9, 10 and 11, and 61 to 63. No lint can
say which should be equal.

## HYG-004 - Nobody can list the tunables

All scopes. `reference/tunables.md` and `reference/whisper-tunables.md` are the index, but leave out:

- Engine: kernel tile and block sizes, weight, cache and instruction choices, prompt budget, retry stream, search order, most recovery
  settings, loader limits, the spin batch of 32.
- Live: the preview constants in `R/segmentation.rs`, preview defaults, feed chunk and polling, capture queue.
- Listening: server discovery and version, every sound server limit and buffer, first-audio and idle limits, reopen wait, sample headroom,
  attempt and fault limits, quiet margin, clip grouping, warm-up.
- Program: diagnostic window, probe cutoffs, synthetic probe, playback limits, fallback screen width.
- Bench: anything beyond `bench.toml`. Experiments in `B/cli.rs`, `B/score/run.rs` and `B/windows.rs` have no list.

The tables also have a wrong name, `LATEST_FIRST_STEP`, already filed. Separate format facts, resource limits and quality choices.
*Hold it with* a test that compares names and values in the tables to the code, or generates them. No check can tell whether a new literal is a
policy or a rationale still holds.

## HYG-005 - Panel, group, line and lane sizes in the kernels

Encoder, decoder step, threads. `LANES` 8, `LINE` 16, `PANEL` as another name for `LINE`, and `GROUP` 8 are used for vector width, cache rows, q5
groups and beam history. `beams.rs` counts `PANEL`, attention counts `LINE`, `TextCache::panel` reserves `LINE` even for scalar, and
`tiles.rs` checks its 1024 against `PANEL` where it needs `GROUP` and `LANES`. Alignment 64 is spelled in `buffer.rs`, in the pool's signal and in a
test, for different reasons. The fused output strip works only while `STRIP` equals one 32-value block: 64 would pass today's assertion and
break it. *Hold it with* distinct names, a common cut derived from both products, and equality assertions where exactly one block is
assumed. Alignment attributes must stay literal, so assert them.

## HYG-006 - Tile, depth and task sizes

Encoder, decoder step, threads. `POSITIONS` 48 and `LINEAR_BLOCK` 48, `BLOCKS` 16 and `INTEGER_DEPTH` 32, `FLOAT_DEPTH` 256, `QUERIES` 24 and
`ATTENTION_BLOCK` 24, encoder `POSITIONS` 64 and `TOGETHER` of four lines, `PRODUCT_BLOCK` 12 and `SERIAL` 12, `FEWEST` 4, `TASK` 256. Equal numbers
have different reasons and need not move together. Some change rounding: the 64-position tile, and `WHOLE` 256 with `PIECES` 3, chosen for
six cores and now part of the answer. The rest is scheduling, which the comments do not say at each site. Nested loops choose their
own thresholds. Several checks accept zero.

Put schedule sizes in one typed plan, apart from numerical ones, so tests can vary them. Tests that spell 65, 257, 53, 101 and 1500 can
stop crossing the boundary after a change: generate neighbors from the constants. *Hold it with* nonzero and divisibility assertions, and bit
comparisons across schedules. No check proves a size fits a cache.

## HYG-007 - Two limits of eight, and five with several meanings

Decoder step, search, threads, files. `BeamWidth::MAX` and `FALLBACK_BATCH_CAP` in `W/options.rs` are both 8. `Plan::new` takes the larger of beam and batch, and
`Session::next` schedules by it, so raising only the beam limit silently raises the retry batch. Keep allocated rows and scheduling width
apart, and test unequal limits. The beam default 5 lives in `R/transcribe/policy.rs`, and is repeated on purpose in `bench.toml` and shown in readmes.
`PACKED_INPUTS` 5 and the five-query path in `score_keys` are separate speed choices. *Hold it with* the existing CLI test, extended to
readme examples, and a test that the default still uses the fast path if that is wanted.

## HYG-008 - Instruction sets are listed by hand in several places

Encoder, threads, files, tooling. `W/cpu.rs` and `entry!` in `K/simd/mod.rs` spell the same features, since attributes need literals. `KernelLevel::ALL`,
`Isa::all` and the macro list the levels separately, and `B/transcribe.rs` spells Avx and Avx2 and checks nothing on scalar. A missing level could
leave detection and tests blind. Helpers in `K/simd/x86.rs` take no proof value and are safe to call in that module, and a missed inline loses speed silently.

Level names are lowercase in `W/cpu.rs`, historical capitals in `B/report.rs`, and matched as log text by `.github/transcribe.sh`. Each workflow sets
`ROST_TEST_KERNEL_LEVEL`, and three repeat the value as a script argument. Without the variable the check is off. *Hold it with* one macro that
generates checks and attributes, one workflow value for both uses, and a rule keeping both mechanisms in their files.

## HYG-009 - The q5_0 and half-float layouts are written out several times

Encoder, files. 32 weights, 22 bytes, nibble masks, offset 16 and the quad order are in `K/q5_0.rs`, `K/matrix.rs` and `K/micro/integers.rs`, with
shapes repeated in `K/simd/x86.rs`. Finite scales are checked by widening in the loader and by bit mask in `matrix.rs`. Half to float is implemented in
`q5_0.rs` and again for vectors, only for finite values. bf16 word order is in `K/buffer.rs` and `x86.rs`. 127 and the scale rule are in the scalar and
vector quantizers. The safe integer range depends on all of them.

Share one checked block view and range constants, and keep specialized masks and independent test fixtures. *Hold it with* const assertions on the
bounds, one-hot bit tests through both products, and all half values against an independent table.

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

## HYG-013 - The retry temperatures are copied into the whisper.cpp adapter

Search, files, tooling. That interface takes a start and an increment, so `B/engine/whisper_cpp.rs` spells the five values, their count, the 0.2 step and the
range in its message. The copy has a reason. Tests check acceptance and refusal, not the increment passed. *Hold it with* a mapping test and one source
for increment and message.

## HYG-014 - Model files: names, places, versions and hashes

Always-on, program, files, tooling, encoder, search. The names and layout are in `config.toml`, `A/config.rs`, `R/wake/front_end.rs`, R and W test helpers, `B/transcribe.rs`,
`bench.toml`, three Lua tests, `.github/actions/download/action.yml`, the notices and the readmes. The library examples use other folders. CI pins
revisions and SHA-256, the bench pins xxhash with the source only in a comment, medium has no source, and the program readme downloads from a moving
`main` with no checksum. An installed model can thus differ from the tested one.

The install text says four files and downloads five. `wget -O` can truncate a good model on failure, `-P` can leave the old one in use, and it always
installs under `~/.config` even when `XDG_CONFIG_HOME` is elsewhere. The download action writes the final path before checking it, and treats any
switch but exactly `true` as false.

Keep one manifest with role, revision, size and hashes, and generate or check the rest against it. Download to a staging folder and publish a complete
set. *Hold it with* a consistency test. It cannot prove that the source stays available.

## HYG-015 - Three meanings of a model fingerprint

Always-on, files, tooling. `fnv1a` has one owner and a text rule. The recognized network hash ignores weights, the file hash does not, and the bench hashes
text. The Silero golden test calls the network hash, shared by 5.1 to 6.2.1, proof of 6.2.1. Changed weights can pass, and a repacked equal network can be refused.
The hash is printed in three ways. Give the kinds separate types, bind goldens to exact bytes, and test equal networks with other weights.

## HYG-016 - Versions and toolchain pins

Program, tooling, threads. `=0.1.0` is repeated in two manifests, although roest re-exports the engine and the program's direct edge could go. 1.97 is in three
readmes and read from `Cargo.toml` by a line pattern in `action.yml`. The checkout hash, permissions, flags and steps are copied in five workflows, and
`release.yml` lists them by hand. Shared dependency versions are repeated. Use workspace dependencies and a common workflow. *Hold it with* a check of
packaged manifests, pins, documented versions and that release includes every workflow.

## HYG-017 - Home, config and cookie lookup

Always-on, program, files, live, tooling. `A/config.rs` takes an absolute `XDG_CONFIG_HOME`, else `HOME/.config`, then the current folder only if nothing is there.
`A/pulse/discover.rs` accepts relative values and tries `HOME` even with XDG set. Help leaves out XDG, and the documents say less than the rule. A run from a
checkout can use the installed config without saying so, and one from another folder can pick up a stray one. Relative dump and WAV paths follow the
current folder, model paths the config, and words `models_dir`.

Cookies, sockets, machine ID and environment are read again at each open and each sound. Errors on implied cookies vanish and a zero cookie is sent.
Relative or empty sockets are allowed, candidates repeat, and the system server can be chosen when the user's is missing.

Resolve once at startup into typed, validated paths, say which source won, and reread only cookie contents. Keep the product's rule and Pulse's
compatibility rule apart, by name. *Hold it with* a pure resolver and a table test, and a text rule on who may call `env::var`.

## HYG-018 - Settings no list explains

Program, always-on. `ROST_DUMP_WAV` is read only by the main command, and live-test ignores it with the sound settings. `RUST_LOG` overrides `--quiet`, which hides
info but not warnings. The readme does not say either, nor does it describe the Pulse variables. `devices` ignores even a bad `--config`. Which command needs which section
depends on which accessor runs first, and some load files before finding a section missing. Resolve each command to a typed plan. *Hold it with* a
command by section table test that also generates the documentation.

## HYG-019 - Sound protocol numbers and limits

Always-on, program, tooling. Refusal codes are mapped twice in `A/pulse.rs`, and tests spell 5. `MAX_FRAME` and `MAX_PENDING_BYTES` are both 16 MiB for different
things. The fake server repeats rate and buffer sizes and answers any version with 35. Its limit equals the real one, five seconds, so they can race. Human and
program names, `røst` and `rost`, are repeated in the wire properties, manifests and scripts, and the server remembers routing by them. Generate both refusal
directions from one table, as commands are. Keep recorded replies independent. *Hold it with* round-trip tests for every code.

## HYG-020 - Wake, submit and cancel are written out one by one

Always-on. `R/listen/roles.rs` has six functions that each list the three roles. `A/config.rs`, `A/wakeword.rs` and `A/listener.rs` list them again. Startup calls every
one a wake word. The same model may be given to two roles without a warning. Use one keyed iterator and name the role in logs and errors.
*Hold it with* round-trip tests over all combinations, and a check for repeated models.

## HYG-021 - The word threshold and its file

Always-on, program, files. The order manifest, config, 0.5 is in `R/wake/threshold.rs`. The JSON path is built there and in `A/wakeword.rs`. A misspelled or null key counts
as absent, although unknown keys in the config are refused, and the log does not say which source won. Numbers are parsed as `f32` before the range check,
so a value just outside can round in. Return source and path together. *Hold it with* tests of real sidecar files.

## HYG-022 - The gap mark, spaces and what counts as text

Live, program, tooling. `[...]` is a constant in `A/stt.rs` and a literal in `B/score/run.rs`, tests and documents. The one-space rule is in `R/transcribe/text.rs` and again
in `A/live_test.rs`. The main command and one probe type nothing when every piece failed, two others print marks. `B/live/screen.rs` ignores gaps. Three
places decide differently what a failed piece means. Define one result with text, deliverability and failures. *Hold it with* one test of empty, mixed and
all-failed through every command.

## HYG-023 - The same line is written in several places

Always-on, program, live. "Listening for wake word..." is in `A/commands/run.rs` and `A/output.rs`, and can appear while another recording runs or the microphone is
closed. Phrases for forced cuts are in the probe and live-test, and the listener also warns about the same cut. Fault text is repeated in
`R/listen/outcome.rs`. "Loaded WAV" differs between commands. The driver setup in the main command and live-test is written twice. Use one renderer that
knows the state. *Hold it with* event sequence tests with overlapping dictations.

# Output, logging and errors

## HYG-024 - Printing that can panic or fail silently

Live, always-on, program, files, tooling, threads. `report::line` and `say` in live-test use `println!`, which panics on a closed pipe, while drawing discards write errors. Log setup and
the emergency exit use `eprintln!`, which can block. The bench prints directly from six modules. The libraries print nothing in production, but nothing
prevents it. Use writers that can fail, one per purpose. *Hold it with* `print_stdout` and `print_stderr` denied outside the adapters, and a failing writer in
tests.

## HYG-025 - Log levels and missing context

Live, always-on, program, search, tooling. Speech detection reports every three seconds at info, wake words at debug. A dead worker and a slow consumer are logged as info,
like an ordinary cancel. A lost chunk warns once per chunk, although the driver joins the gap. Each connection logs at info, also for each chime. Typing
failures carry the dictation number only in an info span, so it can vanish at warn. Notes from the cleaner have no dictation, piece, phase or
warm-up mark. Failed previews and diagnostics are off by default. The load line lacks threshold source, effective frames and why a thread count was
chosen. Whole `WindowReport`s are dumped in one line.

Define levels by effect, log allowed fields, and summarize repeats with a count and recovery. *Hold it with* captured-log tests for sequences.
Whether a line is useful needs a person.

## HYG-026 - Probes and diagnostics keep their own numbers

Always-on, program, files, tooling. VAD prints above a bare 0.05 whatever the configured threshold, wake above a named 0.01. The synthetic probe says 30 in two
places while `AGENTS.md` says three frames, and turns a missing result into zero. Its results go to the log, the rest to stdout. Times are
frame start, embedding end or relative to the recording, unlabeled. The rolling rise count is never read. Use one accumulator with real
span, successes and failures. *Hold it with* snapshots of probe output with logging off.

## HYG-027 - live-test assumes one kind of terminal

Program, always-on, live. It always writes ANSI codes and bells, assumes 80 columns if asking fails, and counts characters as columns. Redirected output
gets the codes. Log lines share the cursor. Model text can contain control characters. Add a plain mode and escape the text. *Hold it with* recorded
screens at several widths. The redraw errors are filed as a bug.

## HYG-028 - The reason for a failure is lost on the way

Decoder step, encoder, search, live, threads, files, tooling. `Split::settle` turns every error but cancel into `DecodeFailed`. Score errors say window, depth and row, but not
operation, temperature or that rows were renumbered. A preview error becomes `None`, a job `Failed`. A failed retry exists only as a callback, which the bench
discards. Bench errors leave out the pass. In `Owner::schedule` and the typing handoff, a failed send is ignored.

Carry a small typed cause with stage, half and attempt, without text. *Hold it with* an exhaustive match on error kinds and tests of a failure in each half.

## HYG-029 - Errors print in different ways

Files, always-on, program. Engine errors keep the cause in `source`, so printing only the error hides it, also for WAV and threads. `R/wake/error.rs` turns some causes into text, others
print a whole chain. Sound errors skip a level to avoid repeats, losing the type. WAV and VAD repeat the same path wrapper. ONNX and GGML errors
lose offsets, tensor names or which side. Names from files, devices and paths are printed raw, with newlines and any length.

Use one chain renderer, one path wrapper in roest, and escape and cap foreign text. *Hold it with* the existing "said once" tests over every
route, checking types too.

## HYG-030 - Panics on input a caller controls

Encoder, decoder step, threads, files. The public `bench` feature asserts on shapes, empty rows, ranges and layouts, some inside worker tasks. Attention checks shape first and layout only
inside the task. Public time and unit arithmetic is filed as bugs. Internal assertions are fine as they are. Give public constructors checked errors or
expose only prepared operations. *Hold it with* negative tests through the public feature.

## HYG-031 - Exit status is nobody's decision

Program. 0, 1 and 2 come from anyhow and the argument parser, 130 from the second Ctrl+C. A panicked output thread is a warning and status 0. Ctrl+C is handled
only after loading, SIGTERM never, and file commands have no handler. Define the outcomes and map them in one place. *Hold it with* subprocess tests.

# Policies made up at each site

## HYG-032 - How much of a file is read before it is refused

Files, always-on, program, live, tooling, encoder. WAV, ONNX, config, sidecar, cookie, machine ID and bench corpus files are read whole before any check, even the 256-byte cookie. A pipe
can block startup, outside every deadline. WAV then holds bytes and floats, about 12 GiB near its limit. The ONNX fingerprint copies the file, and small
files can expand through many nodes or huge shapes. The model loader checks lengths first, but indexes any number of extra tensors, starts
workers before finding a tensor missing, and caps each dimension alone, so valid sizes can still need many gigabytes.

Use one bounded reader in roest, a table of required tensors from the header, and a byte plan with fallible reservation. *Hold it with* fake sources one byte
over, a small injected budget, and a text rule against whole-file reads elsewhere. The engine must keep its own, having no dependencies.

## HYG-033 - What the model file may contain is decided in several places

Files, encoder. `Dims::validate` allows vocabularies and audio contexts that `vocab.rs` and `check_contexts` then refuse, with different ranges in the errors. The header's
file type is ignored if unsupported, trailing ones in shapes are dropped, and roles are checked after payloads are read. Empty vocabulary pieces load
and can be scored as words that write nothing. An all-zero filter bank loads and loses all sound. The text context needed at load differs by one from what
the search accepts. Make one validated shape and slot table. *Hold it with* tests just outside each supported set.

## HYG-034 - Time limits against the sound server

Always-on, program. `SERVER_LIMIT` is five seconds per phase, not in all: opening a named microphone can take about 15 s before the first-audio wait, and a
sound about 20 s plus its length. Discovery is outside all of it. Buffered data is taken before the clock is checked, and expiry is strict in
one place and not in another. Pass one deadline down with named parts. *Hold it with* a fake clock and slow but successful phases.

## HYG-035 - Four ways to try again

Always-on, program. Startup fails once, a loss reopens at once and then every two seconds forever, a sound waits for the next wake word, and a hardware test tries each 500 ms
with no end. `same_cause` groups unlike failures and repeats unknown ones. A permanent setting error is treated as a passing one.
Use one recovery state machine with backoff until sound has lasted. *Hold it with* flapping and permanent failure sequences.

## HYG-036 - Every sound path sorts messages by itself

Always-on, program. `record.rs`, `play.rs` and `wait_reply` each list what to ignore, refuse or keep. They check channels differently: any kill ends a playback, and moves
and suspends ignore the channel. Replies are read as prefixes, channel maps and property lengths are not compared, and invalid text in a device name is
replaced, which can make two names equal. A pinned speaker may be absent from the reply without an error, unlike a microphone. Use one dispatcher that knows
the phase. *Hold it with* tests of foreign, late, repeated and malformed messages.

## HYG-037 - A bad sample means something different at each stage

Always-on, live, files, search, program. Capture takes any value. Wake refuses nonfinite chunks and clips the rest, VAD accepts up to 100 and resets, the spectrogram turns
nonfinite to zero, the pause search filters them but squares in `f32`, where large values overflow, and the WAV dump writes zero or full scale. So 101
clips for wake, is a fault for VAD and reaches Whisper, and a replay hears ordinary sound. Playback checks nothing after mixing.
Check once at capture and at the public entrance, with a stated headroom. *Hold it with* a type for checked audio and one table of values through every
consumer.

## HYG-038 - Reading a file through the driver is written five times

Live, search, tooling, program, files. `A/stt.rs` and `B/score/run.rs` feed and read at once, `B/windows.rs` and the readme feed first. Chunks are a detector frame, a
second or everything. Faults in speech detection are dropped without a word in whole-file mode, and a stream already used is not reset. `feed` polls
each millisecond and does not say how much it took. Offer one runner in the library that feeds, reads, stops and joins. *Hold it with* tests of long,
empty and failing input, and by removing the copies.

## HYG-039 - Milliseconds become frames without saying so

Live, always-on, program. 250, 2000 and 5000 ms are counted as 224, 1984 and 4992. The library makes zero one frame, the config refuses it. Settings longer than the recording
limit are accepted. Show the effective values at startup and choose rounding per setting. *Hold it with* a test that parses `config.toml` and the readme
example and checks the effective policy.

# What the code should have been handed

## HYG-040 - Clocks and waits read directly

Always-on, program, threads, live, tooling. The watchdog, sound phases, typing limit, live-test, the driver's worker and the bench read `Instant` or sleep themselves. Capture
needs `CLOCK_BOOTTIME`, and finds out only after opening. The pool's waits cannot be set, so tests wait on the scheduler. Live-test times events when
it reads them. The bench replay can block its own observer in `feed`, waits forever at the end, and accepts a slowdown that overflows. Pass a clock and
wait policy. *Hold it with* a text rule on `Instant::now` and `sleep` outside named files.

## HYG-041 - The random numbers in retries have no caller

Search, threads. `Random::for_attempt` is fixed and does not depend on threads, which is documented and good. Every window, clip, half and full retry gets the same draws, and
no caller can choose others. Tests compare the generator to itself. Make the stream an explicit choice with today's as default. *Hold it with* a
test of fixed output bits.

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

Live, always-on, program, threads. The caller, the driver's drop, its owner, a panicking worker and the microphone all set it, and setting it wakes nobody. Sharing it between drivers lets one stop
the other. Its bad effects are filed as bugs. Separate the count of signals, the reason and a stop handle that wakes. *Hold it with* a type
whose only operation sets and wakes.

## HYG-048 - Logging while holding the playback lock

Always-on, program, tooling. `AudioPlayer` holds the `PlaybackStop` lock while it formats and logs, and drop needs that lock to stop the sound. A blocked log blocks the stop. Take what is
needed out first. *Hold it with* a test with a blocked writer. No lint covers this.

## HYG-049 - Detectors and numbers carry over between sessions

Always-on, live. A `Listener` accepts detectors that have already heard audio, but starts its clock at zero. Dictation numbers restart at one for each listener, so one driver's number can cancel
in another. A successful empty chunk clears the front end's error mark. Require a fresh session or an explicit continuation, and scope the number to its driver.
*Hold it with* types and a test with two drivers.

# Growth and memory

## HYG-050 - Queues without a limit

Live, always-on, program, search, encoder, threads, files. The typing queue is unbounded: behind a slow ydotool, text waits and can be typed much later, into another window. Lost, cancel and
end messages to the driver are not counted, nor are many one-sample pushes. (Kept audio and unread updates are in `notes/performance.md`.) Bound bytes,
count and age, join repeated losses, and report what was not typed. *Hold it with* a stalled typist in tests and a text rule on unbounded channels.

## HYG-051 - Nobody adds up the engine's memory

Encoder, decoder step, threads, files, search. Caches reserve the model's whole context even for short clips, about 111 MB of audio per stream on small, and recovery keeps a second. Each concurrent
call can create a workspace, and only the idle one is limited to one. Scratch stays per thread after the engine is gone. Clips, reports and temperature ladders have no
limit. Reservation cannot fail politely, and the comment that untouched memory is free depends on the host. bf16 saves nothing on scalar.
Give an estimate, a budget and admission. *Hold it with* a planner tested on small budgets. No test guarantees the host's memory.

## HYG-052 - The benchmark keeps everything

Tooling, live, files. Every clip, join, pass and screen change is held until the end, joins grow with the square of the corpus, and 65536 diagnostics can overflow with no count. Validate the
size of a run before loading models. *Hold it with* tests at the largest accepted values.

# Personal data

## HYG-053 - Types with dictated text can be printed by accident

All scopes but tooling. `Transcript`, `Segment`, `Update`, `Snapshot`, `FinalText`, `Prompt`, `Policy`, `SttConfig`, drafts, token lists, caches, audio buffers and sound messages derive `Debug`.
Nobody logs them today: ordinary logs have counts and lengths only. One new field in `WindowReport` would change that. Dropping memory does not erase it.
Redact `Debug` and log allowed fields. *Hold it with* a marker text through success, failure and cancel, searched for in all output.

## HYG-054 - Bench and probes print what was said

Tooling, search, live, program, threads, files. `score` always prints prompt, key and transcript, and puts partial text in an error. `windows` always prints. `probe-dictation` prints each piece. The timed
runs keep to digests, though equal digests link equal text. `capture_env` in `bench.toml` stores everything starting with `OPENBLAS`, `GGML` or `WHISPER`,
and misses `OMP_NUM_THREADS`. Lua keeps any value in a known field, text included. Make text a choice, list variables by name, and check
types. *Hold it with* marker tests on both streams and stored records.

## HYG-055 - Names, paths and devices in the log

Always-on, program, files. Every device is listed when none matches, and model, config, cookie and socket paths are logged on success. They can show user names and hardware. Escape, shorten and
keep full lists for the `devices` command. *Hold it with* snapshot tests of long and strange names.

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
- `Cargo.toml` of the program says that libc stops a process group, but only the child is killed (program).
- `R/lib.rs` silences dead code and unused imports for the whole ONNX module (files, tooling).

Not dead, though they look it: the old kernel case beside `attention-encoder-v2`, the version 1 report adapter, scalar, bf16, `decoder_weights`, the old
cookie path and older Silero networks. *Hold it with* dead-code checks across feature sweeps.

# What it assumes about the machine

## HYG-057 - Core count and thread budget

All scopes but always-on. Any missing or odd file in `/proc` or `/sys` silently gives logical CPUs, or one. Sibling lists are compared as text, reversed ranges count as nothing, and
large ones are expanded. No cache groups, core kinds, NUMA or later changes are seen. The program has no thread setting, and logs no reason. Several engines
each take a full team. Workers are named `whisper-1` for every engine, feeders have no name, and stack and priority are the host's. (Reading the wrong
thread's mask and the panic on huge counts are filed as bugs.) The bench uses six, one or automatic by command, and reports the team, not who worked.

Return the count with its source and reason, inject the files in tests, and add an optional setting. *Hold it with* table tests of the probe. The best number needs
measurement.

## HYG-058 - Cache, vector and floating-point assumptions

Encoder, threads, decoder step. Block sizes assume a given first-level cache, four chunks at once assume eight ways, and 64 bytes is taken as a line. Elsewhere it is slower, not wrong. Quantizing uses the
thread's rounding mode, and one path needs subnormals: a host that changes either changes results. All CPUs are assumed to have the same instructions, and a build
for a newer CPU fails even with scalar chosen. State the environment and record compiler flags with measurements. *Hold it with* the Sandy Bridge check
and a known subnormal in a test.

## HYG-059 - ydotool and its host

Program, tooling. Each dictation finds `ydotool` in `PATH` again, with the current folder and environment. No check for program, version, daemon or access before listening. Success means that the child
read the bytes, not that the letters arrived. `memfd_create` is needed. The time limit grows without a ceiling, 410 s for 5000 bytes, and Ctrl+C can wait for it. Only
the child is killed. If the wait thread cannot start, every later text is refused as "yet". The readme's udev command overwrites a rule file that may exist, and
its test does not use the options røst uses. Probe at startup and model the states. *Hold it with* a fake child and clock. No check can prove what the window
received.

## HYG-060 - Linux sound servers only, unspoken details

Always-on, program, tooling. It needs Unix sockets, `SO_PASSCRED`, protocol 14 and one of two machine ID files, whose absence looks like no match. An old server, a timeout and a
refused cookie all say "did not let us in". The first socket that connects wins even if login then fails. Playback needs a rate the server takes, and the speaker is
first tried at a wake. Overlapping sounds are skipped. Clips are capped at ten seconds and 1.92 million samples, so a high rate fails earlier than the readme says, and
broken packets are skipped quietly. Name the phase and document the needs. *Hold it with* fake servers of each kind.

# Tests, benchmark and shipping

## HYG-061 - Tests write into the build folder and the sources

All scopes. `W/engine/tests.rs::load` writes `../../target/whisper-PID-thread.bin` by a guessed layout, overwrites, and leaves it after a panic. In an unpacked crate that can be Cargo's own
folder. WAV writer, config, dump and clip tests write in the crate folders and may ignore a failed cleanup. `.github/transcribe.sh` uses fixed names in `target`.
Cargo owns `target`. Use memory where possible, else a new folder per run under one ignored folder of ours, handed in by the runner. The hunters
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

## HYG-065 - The benchmark measures other things than the program

Tooling, threads, live, encoder, search. The live bench has previews and no wake word, røst the reverse. Fixed contexts skip the pause planning. Kernel cases run outside the decoder's region. `encode`
prepares only the beam's rows. Timers include different setup and printing. whisper.cpp makes new state each pass. Comparisons across commits can carry the working tree's version over
old work. Name the mode in the report, add a profile like røst, and keep old cases as they are. *Hold it with* call-trace tests. No test proves a comparison
fair.

## HYG-066 - Reports are checked for presence, not sense

Tooling, threads, encoder. Lua accepts a count of 9 where 2,500,000 was asked, a best pass below the smallest, wrong thread counts and missing `mel_us`. Its own tests contain such cases. Reports
leave out weights, preview settings, context mode, model identity, revision and compiler flags. The counters are added by hand in two places. Compare each answer
with the request. *Hold it with* turning those fixtures into negative tests and summing every counter.

## HYG-067 - Building the bench needs a Debian machine

Encoder, threads, program, tooling. `.cargo/config.toml` sets a Debian x86_64 BLAS path for the whole workspace, and a plain build brings in whisper.cpp even for `score`. Make the comparison an optional feature. *Hold it with* a
dependency rule and a build without native tools.

## HYG-068 - Rules that miss part of what they protect

Tooling, files, live. Dependency rules see direct edges of three crates, not what those bring. A new crate can lack lints and rules. Feature names are repeated in the manifest, `lib.rs`, readme and
Linux workflow, which only compiles each alone. Packages leave out test fixtures, so an unpacked test build fails, and only the program turns off automatic targets. Check the
resolved tree, each feature's docs and tests, and archive contents. *Hold it with* exactly those checks.

## HYG-069 - Workflows and release

Tooling, threads. The smoke test greps log text and two words of a phrase, and prints both files before deciding. The emulator is named twice and its instruction list checks only some. Release does not run text rules,
Lua tests or a dry run, nor tie the result to the published commit: those are manual steps. Installing takes fresh dependencies, while CI tests the locked ones. Use a
structured compute line and a checklist by commit. *Hold it with* a parallel run test and a fresh install.

## HYG-070 - Speech files and what git accepts

Tooling. `make.sh` and `npsc.sh` overwrite committed clips one by one, repeat the format and do not check the source. `NPSC.md` says to update the digest, `bench.toml` to use a new name.
No test checks that all nine files are present. `.gitignore` allows any WAV in that folder, and texts or other formats elsewhere. Stage and verify new clips, and list what is
allowed. *Hold it with* a build check of tracked audio. No rule can tell whether a recording is private.
