# Bugs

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

Filed from the hygiene hunt (scopes app-host, app-pipeline, wake, whisper-engine,
whisper-kernels, vad-onnx, live, bench-tooling). The hygiene findings are in
`notes/hygiene-app.md`, `notes/hygiene-whisper.md`, `notes/hygiene-vad-live.md`
and `notes/hygiene-bench.md`. Unverified: hunters read the code and did not run it.

The entries from BUG-101 on were filed from the design hunt (scopes
whisper-kernels, whisper-model, vad, wake-listen, live, cli-io, cli-app, bench),
whose structural findings are in `notes/structural.md` and `notes/consolidations.md`.
Each entry names the scope reports it came from, in parentheses. Unverified:
hunters read the code and did not run it.

## BUG-103 - An error after a held, above-threshold score gives the same word a second rise

`RisingEdge` owns "was this word heard", and "a high first score counts as a
rise". Three other sites reset it: `Detector::reset` on a classifier error,
`WakeWords::reset_classifiers` on a front-end error, and `WakeWords::reset` on
lost audio. A transient inference error in the middle of a held score therefore
produces a second rise for one utterance, which during a dictation could be a
second submit or cancel. The window is reset too, so the next score arrives only
after it refills (about 1.3 s), which hides this most of the time. Nothing
states the policy. Decide once whether the first score after an error-reset
counts as a rise (probably not for submit and cancel during a recording).

Related, suspected: when a classifier has a verifier, `score >= threshold` runs
the verifier and returns its score, so the score `RisingEdge` sees jumps between
two networks as the first crosses its cutoff, and a rise can come from the
switch alone. Worth a test with a verifier at the edge. (wake-listen 2.8, other)

## BUG-107 - A failed reaper spawn makes every later dictation fail with a message that says "yet"

`Reaper::failed` in `ydotool.rs` is permanent: once spawning the reaper thread
fails, every later dictation fails with "Previous ydotool process could not be
reaped yet", for a state that never clears. Suggested: a typed
`TypeError::Stuck` with an honest message, or a retry of the reaper join.
(cli-io 3.4)

## BUG-109 - `probe-vad` on an empty WAV reports NaN RMS

`run_probe_vad` guards the average against an empty recording but not
`global_rms`, which comes out as 0/0. (cli-app lateral)

## BUG-114 - `probe-wakeword` hides the inference failures the main loop warns about

`run_probe_wakeword` discards `WakeFaults` (its comment: "The probe never logged
the failure totals of a window"), so a probe run hides classifier and front-end
failures that the live main loop reports. (cli-app lateral)

## BUG-188 - No kernel benchmark runs the encoder's feed-forward block

The encoder's product driver, `kernels/gemm/encoder.rs`, can quantize GELU
output directly for the next matrix. `expand-f32` and `expand-q5_0` run the
decoder's driver, so a regression in the encoder's shows in neither. It cannot
be benchmarked from outside: `EncoderScratch::feed_forward` in
`layers/encoder.rs` is the operation to time, and it is `pub(crate)`.

Expose `EncoderScratch` and that method. Its fields, `Inputs`, `Gemm` and
`Consumer` stay private. Then add `feed-forward-encoder-f32` and
`feed-forward-encoder-q5_0` to `rost-bench/src/kernel.rs` and to
`[data.kernels]`, and leave the two expand cases as they are.

- The block adds to its input, so copy the same input back before every
  repeat, within the time as for `gelu`. Otherwise the digest depends on the
  number of repeats, and so on the threads.
- Make the scratch before the clock starts.
- In the q5_0 case both matrices are q5_0. The second one decides whether GELU
  writes blocks directly.
- The names say feed-forward since the time covers the norm and both products.
  It does not compare with that of the expand cases.

## BUG-189 - Mel test noise claims to use the PCM reference scale

`roest-whisper/src/mel/tests.rs::noise` calls 32768 the reference PCM
scale. It generates synthetic noise in [-1, 1) while the WAV reader
divides by 32767. Describe the synthetic range and keep the test inputs
unchanged. (whisper-kernels lateral)
