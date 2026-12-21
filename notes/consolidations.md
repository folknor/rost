# Consolidations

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

Filed from the design hunt (scopes whisper-kernels, whisper-model, vad,
wake-listen, live, cli-io, cli-app, bench). One entry per question answered in
more than one place: every site answering it, whether they disagree, and where
the single owner should live. Shape and placement findings are in
`notes/structural.md`, defects in `notes/bugs.md`. Where an existing hygiene
entry already covered the mechanism, this hunt's account was added to it
instead: WSP-005, WSP-009, WSP-010, WSP-011, WSP-012 and WSP-013 in
`notes/hygiene-whisper.md`, VL-006 in `notes/hygiene-vad-live.md`,
APP-015 and APP-020 in `notes/hygiene-app.md`, BEN-006 in
`notes/hygiene-bench.md`. Each entry names the scope reports it came from, in
parentheses. Unverified: hunters read the code and did not run it.

## CON-010 - Whether the last partial frame is judged

`Silero::probabilities` pads the last partial frame with zeros, so the clip path
can turn a ragged ending into an extra quiet frame that gives padding. `live`
and `listen` hand the partial tail to `finish` unscored. Both deliberate, two
answers. (vad lateral)

## CON-020 - The shared wake front end is configured on one classifier

`wakeword::load` reads mel and embedding from `wake.models_dir`, though all
words share them, and each word has a `models_dir` of its own. Another directory
can never supply a different front end, since the loader accepts only the exports
it knows. The defect is who owns the setting, not what the models compute.

The design is settled: one table for the subsystem in the CLI's config.

    [words]
    models_dir = "models/wake_word"
    [words.wake]
    model = "hey_jarvis_v0.1"
    [words.submit]
    model = "custom/thank_you"

- `WordsConfig` holds `models_dir`, a required `wake` and optional `submit` and
  `cancel`, and refuses unknown keys at each level. `Config` holds it as an
  option, `ListenConfig` borrows it, and the borrowed `WakeConfig` goes. The
  sections `[wake_word]`, `[submit_word]` and `[cancel_word]` go.
- The front end and every classifier come from `words.models_dir`, resolved
  against the config file's folder also when it is omitted, as with a lone
  `[words.wake]`. `model` is a name, or a path without `.onnx` relative to that
  directory. An absolute path works too, so a classifier can live elsewhere.
- Append `.onnx` as now: `with_extension` would cut `hey_jarvis_v0.1` short.
- `[words.submit]` without `[words.wake]` fails for every command that reads the
  config. That is intended.
- Fold `embedding.rs` into `wakeword.rs`, and update `config.toml` and README.

It has to change the parameter of `run_probe_wakeword` in
`roest-cli/src/commands/probe.rs`, and a needless borrow in `listener.rs`.
(wake-listen 2.7)

## CON-032 - Whether text is too long to have been said: two crates, two units

`roest_whisper::engine::recovery::credible` (`letters * FRAMES_PER_SECOND <=
frames * MAX_LETTERS_PER_SECOND`, letters by `char::is_alphanumeric`) and
`roest::transcribe::filter::is_impossibly_long` (`letters(text) * SAMPLE_RATE >
MAX_LETTERS_PER_SECOND * n_samples`, with its own `letters`). They share the
constant and re-implement the count and comparison, in frames against samples,
and agree on the boundary today. Owner: one public `is_plausible_speech(text,
duration)` in roest-whisper. (whisper-model 2.9)

## CON-034 - Three rules for turning segments into text

`Transcript::text` concatenates the segments and trims the result;
`filter::join_and_filter` trims each segment and joins with `" "`;
`transcribe.rs::whisper_cpp` reimplements concatenate-and-trim on whisper.cpp
segments so its digest matches rost's. The cross-engine verdict holds only
because the third copy matches the first, and the raw benches use the first
while the product uses the second, so whitespace alone can split raw from clean
text. `stt.rs`'s warm-up also runs `join_and_filter` only to log, while
dictations go through `Cleaner`: a small third copy of "how a report becomes
text". Owner: `roest_whisper::transcript::join(segments)` serving the engine and
the whisper.cpp adapter, with the filter stating where it differs. (bench 1.8;
live lateral)

## CON-035 - Check the benchmark's beam bounds with the selected harness

`brokkr.d/bench.toml` has static beam bounds checked by
`rost-bench/src/cli.rs`. Once brokkr#283 allows validation with the
selected harness, use its beam parser for that check. Keep early
validation for dry runs.

## CON-039 - Interrupting a sound server connection from another thread is done two ways

`Capture` clones the socket after open (`Connection::socket`) and shuts it down
on drop; `AudioPlayer` uses `Connection::open_with(on_connect)` and a
`Mutex<PlaybackStop { stopping, socket }>` so it can also interrupt the
handshake. Capture has the same exposure without the cure: the main thread
blocks in `Capture::start` up to `SERVER_LIMIT` on a hung server, and the first
Ctrl+C only sets a flag, so only the second exits. Owner: an `Interrupt` handle
minted by `pulse` before connect (the socket clone plus a stopped flag), used by
both. (cli-io 2.6)

## CON-043 - Two GEMM drivers and two integer tiles are held bit-equal by pairwise tests

`products.rs` (decoder: few rows, threads split weight rows) and `gemm.rs`
(encoder: a task owns a strip for all positions) drive the same micro-kernels,
and `gemm.rs`'s header promises "Each sum follows the decoder kernel's K order,
including across slices", a cross-file bitwise contract held by
`window_products_match_row_blocks_bit_for_bit`,
`single_tile_window_layers_match_the_decoder_operations_bit_for_bit` and
`stacked_audio_matches_independent_products_bit_for_bit`, which catch drift only
on the shapes they try. Inside `products.rs`, `integers` picks
`packed_products` (5 rows or fewer) or unpack plus `integer_products` by
`sums.len()`, a row count that comes from `Compute::for_blocks` and so from the
thread count; the two are bitwise-equal by construction and held by
`packed_and_scratch_tiles_agree_at_the_integer_limits`, and if they drifted
results would depend on thread count, which the module docs forbid, while no
test runs one input through both thread counts at the 5/6 boundary unless
`products_of_any_shape` happens to. Owner: one K-loop abstraction both drivers
call, with the summation order in one place, and one generic integer tile over a
`WeightSource` (`Group` or `Packed`) so the packed and scratch paths are the same
code, chosen for speed only; and the thread-independence property harness of
STR-010. The duplicated `FLOAT_DEPTH = 256` is in WSP-012. (whisper-kernels 2.6)

## CON-044 - Quantized activations and q5_0 scales each have two representations

`Matrix` documents the activation rule (`max|x| / 127`, `SMALLEST_ACTIVATION`),
and `scalar::quantize` and `vector::quantize_body` implement it, held by
`every_kernel_quantizes_activations_alike`. That is the module's stated
reference-against-fast design, but the scalar side produces `Block` (i8 plus f32
scale) and the vector side `InputBlock` (with the pair `correction`), with no
conversion, so the test compares through products; a test-only `From<InputBlock>
for Block` would compare them directly. q5_0 decoding is in `q5_0::unpack`,
`Packed::set_file_block`, `Packed::get` and `vector::quads`, pinned by
`packed_file_blocks_match_unpack_then_pack_bit_for_bit` and
`packed_scales_widen_exactly`; deliberate, but `q5_0::f16_to_f32` and
`Simd::scales` are two binary16 decoders, and the non-finite guard in
`from_q5_0` (`b[1] & 0x7c == 0x7c`) exists because `Simd::scales` is wrong for
infinities and NaNs, a precondition that lives far from the code that needs it.
Owner: a `FiniteF16` newtype held by `Packed::scales`, next to `scales`.
(whisper-kernels 2.8, 2.9)

## CON-053 - Run transcribe validation from the selected harness before measurement

Brokkr validate is pure and preflight runs before the selected harness is
built. Once Brokkr supports invoking that harness for untimed validation,
share the engine restrictions with the Rust CLI while retaining early
refusal for incompatible benchmark parameters. Tracked in brokkr#283.

## CON-057 - The speech files are pinned by two hashes

`bench.toml` pins each WAV with an xxhash and `fasit.json` pins the same files
with an FNV-1a `digest`, checked in `score::load_clip`. Owner: one;
`fasit.json` could name a recording key from `bench.toml`, or drop its digest and
trust brokkr's. (bench 2.11)

## CON-058 - How a VAD load failure reads is decided in the bench, twice

`score.rs` and `live.rs` both special-case `roest::vad::Error::Io` so its
context is not doubled, and decide from it whether a missing VAD is fatal, which
works only because the caller knows which variants are possible. Owner:
`roest::vad::Error`'s `Display`, or a `Silero::load` whose error already carries
the path, as roest-whisper's loader does in `Error::Io`. (bench 1.6;
vad 1.4)

## CON-310 - roest-whisper lists its ISA levels beside `Level::ALL`

`Level::ALL` and `Level::name()` are in `kernels/isa.rs`, away from the enum in
`cpu.rs`. `Isa::detect`, `Isa::all`, a test in `cpu.rs` and one in
`engine/tests.rs` still write the levels out. Move the two beside the enum and let the others
iterate `ALL`, with `detect` going from the last. A level missing from `ALL` is
then never detected either. The spellings in `rost-bench/src/report.rs::build`
stay as they are, for stored records. (kernel bench lateral)

## CON-360 - The CLI's config repeats the endpoint defaults of the library

`EndpointOptions::default()` in `crates/roest/src/vad/policy/endpoint.rs` owns
the dictation policy, the longest recording included. In
`crates/roest-cli/src/config.rs`, `default_silence`, `default_min_speech` and
`default_no_speech_timeout` write three of its values again: take them from it.
`VadConfig::endpoint` takes the longest recording as an argument, which
`listener.rs` fills from the default. Drop the argument and end the struct with
`..EndpointOptions::default()`, so that no caller has to know which fields the
config leaves out. `live/listener/tests.rs` copies the values too, with a 90 s
onset timeout on purpose. (lateral)

## CON-361 - Benchmark versions do not say that WAV samples changed scale

`roest::wav` now divides 16-bit samples by 32768, before that by 32767. So
`transcribe`, `encode` and `live` compute on samples that are 0.003 percent
quieter than before, from the same files, and a text digest can differ for that
reason alone. The digests in `fasit.json` are of the files and stay valid.
`kernel` reads no WAV.

Give the three benches in `brokkr.d/bench.toml` a new version, with a changelog
entry that names the commit titled "Give 16-bit samples one scale and WAV files
typed errors" and warns that a build from before it decodes the same file
differently. Brokkr uses the working tree's bench definitions for `--commit`
too, so the version number alone does not tell the two apart. (lateral)
