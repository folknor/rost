# Handoff, 2026-12-21

What is not written down elsewhere. Open work is in `notes/findings.md`, the remaining work items in
`notes/stt-engine.md`. Nothing open lives only in ignored files any more.

| File | What it has |
|---|---|
| `notes/findings.md` | Every open problem and decision, one entry each |
| `notes/stt-engine.md` | The goal and requirements of the engine, and what is left of the speech detector and live text |
| `notes/pure-rust-deps.md` | The first research report: the networks, audio, TLS, licenses |
| `notes/stt-alternatives.md` | Other engines and models |
| `reference/whisper-omissions.md` | Why Whisper loses speech, what was tried, the margin and recovery evidence |
| `brokkr.d/bench.toml` | How to run and read every benchmark, in its comments |
| `brokkr.d/speech/` | The committed benchmark speech: flite English and five NPSC clips with human keys |
| `THIRD-PARTY-NOTICES.md`, and one per crate | What was adapted from whom |
| `research/` (ignored, bygg only) | Clones and reports per project, the swarm's ledger and probes, Nordlyd notes and weights |
| `recordings/` (ignored, bygg only) | The user's own recordings and their answer keys |

## Where things stand

røst and the customer's program build no native code. What runs is our own Rust: the Whisper engine
(`crates/rost-whisper`), Silero speech detection (`crates/rost-vad`, reading ONNX files with
`crates/rost-onnx`), the openWakeWord networks (`crates/rost-wake`), live text (`crates/rost-live`) and a
PulseAudio protocol client (`src/pulse.rs`). whisper.cpp is left only in `crates/rost-bench`, to compare with.

Accuracy, from the user's recordings scored against their keys: on standard Bokmål medium gets about 4 words in
100 wrong and small about 8; on the user's Jæren dialect every model gets about 3 in 10 wrong, mostly place
names and dialect words. The user's answer is live text, so the speaker sees mistakes and corrects them; no
fine-tuning. A word list given to the model barely helps.

Speed on kdbrain, 6 threads, a 27 s clip at beam 5: small 3.2 s, medium 9.6 s a pass. Our engine is about five
times as fast as whisper.cpp with small. Medium against whisper.cpp and medium live text are not measured there
yet (F510).

## Machines

- **bygg**: development. Ryzen 9950X3D2, 16 cores, 192 MB L3. Benchmarks run here.
- **plantasjen**: where røst runs, the user's own working machine. Ryzen 5900X. Never benchmark or build
  there; the user runs things there themselves. The natle servers on it are not to be touched.
- **kdbrain**: the customer's machine. Xeon E5-1650, Sandy Bridge: AVX, no AVX2, FMA or F16C, 6 cores, 12 MB L3.
  brokkr and bz work there. A non-interactive ssh shell needs `PATH=$HOME/.cargo/bin:$PATH`. The user shut it
  down on 21 December; nothing runs there until the user says it is back.

Code reaches other machines only through `cowbell --apply -p røst`, never by copying files. The user allows that
command at any time, always scoped with `-p røst`. Models are not in git and are copied by hand, with the user's
yes, until the download tool (F331) exists.

## How the user wants things done

- Plain words. No item codes or swarm jargon in what the user reads.
- A question is a question: answer it, start nothing.
- Check an agent's claims before passing them on.
- If an agent says brokkr lacks something, bring it to the user; never work around brokkr. One such remark
  is open: comparing runs pairs them across bench versions, so compare walls within one version.
- `brokkr.toml` sets `[bin] debug = true` on purpose. Never pass `--release` to `brokkr run`; the dev profile
  builds the engine crates at full optimisation.
- The brokkr lock serializes demanding work across all the user's projects. Before any benchmark, work out
  rounds x arms x the time of one run, and keep it to what the spread needs, usually one to three rounds. On
  kdbrain a run takes 3 to 4 times as long as on bygg, and whisper.cpp far longer. A six-hour series there
  was stopped by the user.
- Every benchmark measures at least 30 s of work per run on bygg, and reads only committed input files.
- The user's recordings never go into git: no audio, no texts. Paths in notes are fine.
- `LLM.md` is the user's own document. Agents do not edit, compare or file about it.
- Do not read the notes the user's own hunts file; they are not the swarm's concern.
- Implementers run on codex through hrafnar, no spar partner, `write-l4` for engine work and `write-l2` for
  small items, with disjoint file ownership when several run at once. The rule file for parallel agents is
  `research/swarm/parallel-rules.md`, and the procedure text is in `research/swarm/spar-loop.md`.

## Loose ends

- The orchestrator watch must be armed again in a new session.
- codex through hrafnar: the brief goes in single quotes, so it may not contain an apostrophe. Every launch
  needs a fresh `--launch-id`.
- Two compiler bugs, rust-lang/rust 165204 and 164295, reproduce on bygg's rustc and can hit the user's other
  projects. The user has been told.
