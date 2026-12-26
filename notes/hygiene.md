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

# Shared state and order of calls

## HYG-043 - No tool checks the pool's safety argument

Threads. The argument for lending a loop to other threads is in `W/pool/loan.rs`, the one for cutting data between them in `W/pool/split.rs`, and a text
rule keeps unsafe code out of the other files of the pool. Both were argued from the source and stress tested on x86, which orders memory more strictly than the argument
assumes. Nothing explores the interleavings and the weaker orders that it allows, or checks aliasing and lifetimes while the tests run.

*Hold it with* Miri over the tests in `W/pool`, with several seeds, for aliasing, lifetimes and some weak orders, and loom, which explores
interleavings and orders on small cases within its own model, over `loan.rs` and `parking.rs` themselves rather than a copy. loom is a dependency, which the engine may not have, so it needs a harness outside the workspace.
brokkr can run neither yet, which is filed there.

## HYG-072 - A dropped submission lets the search read the scores of the wrong pass

Search, from the work on reused storage. `Session::next` in `W/decoding/batch.rs` moves the attempts on (paths, depth and row
numbers) before it returns the `Submission` that makes the model catch up. A caller that drops that submission and calls `next`
again gets the attempts moved on once more, over the scores of the pass before. If the row numbers happen to fit, nothing
panics and the search goes on with wrong scores. `Session::new` has the same kind of rule in prose: the model must just have
read the prompt of the plan. It takes a new caller or a change to one: `decode_one` and `decode_pair` run every submission that
is not idle and give the session up on an error. `Submission` is `#[must_use]`, which catches a forgotten one but not `let _ =`.

A session that `next` consumes, and that the pass that ran gives back, would rule it out. The difficulty is that a `Submission`
borrows the rules of the search through its `Selection`.

# Failures that look like ordinary results

## HYG-073 - A value that is not a number can vanish inside the small networks

Wake words. In `R/wake/embedding.rs` the pooling takes the `max` of two values, which drops one that is not a number, and
the activation turns negative infinity into -0.4, so the finiteness check on the embedding can pass. A computation that
went wrong then counts as a feature that is absent, and nothing is reported. It takes an overflow in the arithmetic, which audio within the accepted range
is not known to cause, and it has not been seen.

In speech detection a value that is not a number now reaches the state and is reported. Negative infinity still becomes 0 in
`Convolution::run` in `R/vad/network.rs`.

# Measurements that do not show what they seem to

## HYG-074 - No kernel benchmark times how a decoder step scores the vocabulary

Decoder step, from the work on scoring in units. `logits-q5_0`, `logits-f32` and `logits-one-q5_0` in
`W/bench/kernel.rs` time the plain product through `Compute::linear`, and `log-sum-exp` one reduction on one thread. A
search scores through `Tiles::score` in `W/token_model/scoring/tiles.rs`, which divides the work otherwise, masks, sums
up and ranks, and on vector kernels every decoder pass goes that way, sampling included. So a change to the ranking, or
a loss of balance between threads, shows only in `transcribe` and `live`, where it is one or two percent of a step.

*Hold it with* a kernel case over a vocabulary of 51,865 tokens, with five rows after words and with one row.
`Vocab::scripted`, which could make one, is for tests only today.

## HYG-076 - No kernel case times the encoder's projection into heads together with attention

Encoder. In `W/bench/kernel.rs`, `attention-encoder-v2` fills `WindowHeads` before timing starts.
The encoder's product writes directly into those tiles. A layout that makes attention faster can
cost more to write, and the first cost shows in this case while the second shows only in larger
runs such as `encode`, alongside the other products, spectrogram and audio cache.

*Hold it with* a separate case from the input of the query, key and value projection through
attention, using the encoder's band writers. Keep the existing case to time the read side alone.
