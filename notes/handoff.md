# Handoff, 2026-12-20

Only what is not written down elsewhere. The rest is in these files. Everything under `research/` and
`recordings/` is ignored by git and exists only on bygg.

| File | What it has |
|---|---|
| `research/swarm/ledger.md` | **Start here.** The user's rulings, the roster, what landed, and every ruling |
| `notes/findings.md` | Open problems |
| `notes/stt-engine.md` | The goal and the requirements of the engine |
| `notes/pure-rust-deps.md` | The first research report. Section 5 describes the speech detector and wake word networks, section 8 audio without libasound |
| `notes/stt-alternatives.md` | Other engines and models, from another session |
| `reference/whisper-omissions.md` | Why Whisper loses speech, and what was tried |
| `brokkr.d/bench.toml` | How to run and read the benchmarks, in its comments |
| `crates/rost-whisper/THIRD-PARTY-NOTICES.md` | What was adapted from whom. Must go along with the customer's program |
| `research/nordlyd.md` | The Nordlyd model: license, published accuracy, cost, how to run it |
| `research/rust-primitives.md` | New Rust features, and the two compiler bugs |
| `research/rost-portability.md` | The small networks in full detail, and the audio options |
| `research/*.md` | One report per cloned project |
| `research/swarm/parallel-rules.md` | Goes in every brief when several agents share the tree |
| `research/swarm/account-1.md`, `account-2.md` | Side findings already dealt with |
| `recordings/manus.md`, `fasit.json` | The recording script and its answer key |

`research/BRIEF.md` is the brief for the first research round. It is outdated; do not use it.

## Why, and by when

The user wants to show a customer something before Christmas, on the 24th. The idea: speak dialect, get
proper Bokmål, on the customer's old machine (kdbrain), with nothing sent to the cloud. røst itself is
the user's own tool, on plantasjen. An agent guessed that natle is the customer's program; the user has
not said so.

## How the user wants to be talked to

- Plain words. No item codes (E3, F190) and no swarm jargon in messages. This caused real anger.
- Do not repeat what they know: caveats about a command they ordered, or the state of kdbrain.
- Check an agent's claims yourself before passing them on. Two false ones about brokkr went through.
- If an agent says brokkr lacks something, bring it to the user. Do not act on it.
- A question is a question. Answer it, start nothing.
- They are fixing the TLS problem on kdbrain themselves and want no help with it.

## Waiting for the user

1. **Recordings** from `recordings/manus.md`, into `recordings/` on bygg, or wherever they say. They do it
   when they have time; just wait. If they used other words than the script, correct `fasit.json`.
2. **kdbrain**: they say when brokkr works there. Then run `cowbell --apply -p røst` (already authorized, it
   pushes; run it without discussion), then `brokkr bench transcribe` with both engines at 4 and 6 threads.
   All kdbrain numbers so far are unstored. whisper.cpp was never timed there at 6 threads.
   - An agent left copied, uncommitted engine sources in kdbrain's røst folder, so cowbell may call that
     checkout dirty.
   - kdbrain's cargo config lacks `target-cpu=native`. I asked whether to add it, with no answer.
3. **plantasjen**: none of today's røst fixes are there yet; the same cowbell run brings them. Untested with
   a real microphone: wake word, 30 s pieces, lost microphone, submit and cancel words.
4. **Norwegian letters**: plantasjen has ydotool 1.0.4, which by its source cannot type æ, ø and å. I asked
   them to run `sleep 5; ydotool type 'blåbær og rømme, er det greit?'` there and say what appears. No
   answer yet. If the letters are lost, røst needs another way to type.

`LLM.md` is the user's own statement. An agent changed it in 5a2418c; the user had it reverted. Do not edit it.

## When the recordings arrive

Nothing scores them yet: a program has to read `fasit.json` and count wrong, missing and invented words
separately. Run the same clips through nb-whisper small and medium, their verbatim versions, and Nordlyd.
The verbatim models are already in `research/nordlyd/weights` and our engine reads them. They write lower
case without punctuation. The result also decides whether the recovery of skipped speech can be less
strict. No agent may see the clips before that test.

## Offered, not approved

1. A speech detector of our own, shared by røst and the customer's program. The engine writes words for
   silence, so that program needs one. I recommended this first.
2. The wake word on our own code, which with 1 removes ONNX Runtime and OpenSSL from røst.
3. transcribe.cpp and faster-whisper in the benchmark. Do this before telling the customer how fast we are.
4. Live text while speaking.

## Loose ends

- 19 commits on master are not pushed. Uncommitted: the copyright line in `README.md`, the removal of F210
  from `notes/findings.md`, the revert of `LLM.md`, and this file. They go with the next code commit.
- An accountant is due. Not accounted: F121+F150, F180+F91, F130+F1, F190 and F92. Their scout reports, where
  there were any, are scout-F130.md and scout-F92.md.
- The orchestrator watch has to be armed again in a new session. The procedures are printed by
  `orchestrate resolve swarm` and `orchestrate resolve spar`.
- codex through hrafnar: the brief goes in single quotes, so it may not contain an apostrophe. Every launch
  needs a fresh `--launch-id`, but `hrafnar interrupt` takes none.
- Two open compiler bugs, rust-lang/rust 165204 and 164295, reproduce on bygg's rustc and can hit the user's
  other projects. They have been told.
