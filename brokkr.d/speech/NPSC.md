# Norwegian speech from NPSC

The `npsc-*.wav` clips and their texts in `fasit.json` are from the Norwegian Parliamentary Speech
Corpus (NPSC), version 1.1, made by Språkbanken at the National Library of Norway (Nasjonalbiblioteket)
from recordings of Stortinget. Språkbanken publishes it under CC0 1.0 (public domain), catalogue ID
oai:nb.no:sbr-58: https://www.nb.no/sprakbanken/en/resource-catalogue/oai-nb-no-sbr-58/

CC0 asks for no credit; we give it anyway. The corpus is described in Per Erik Solberg and Pablo
Ortiz, "The Norwegian Parliamentary Speech Corpus", LREC 2022 (arXiv 2201.10881).

`npsc.sh` says where in the corpus each clip comes from and how it was cut. The clips are resampled
to 16 kHz mono and otherwise unchanged. The texts are the transcribers' verbatim `sentence_text`,
joined with spaces.

Run `npsc.sh PATH/TO/20170110-095504.wav TRUSTED_SHA256` with the lowercase SHA-256
of the complete WAV from an independently verified copy of NPSC 1.1. We have
no pinned digest for the sitting yet. Hashing the candidate itself would accept
any recording with the expected name and format.

The other clips here (`short`, `window`, `long`, `counting`) are synthetic English from flite; see
`make.sh`.

`rost-bench score --folder brokkr.d/speech` reads the language and clip list
from `fasit.json`. Each clip's `digest` is the 16-digit lowercase hexadecimal
FNV-1a 64-bit hash of the complete WAV file. Give changed bytes a new filename and digest in the
score list and a new name in bench.toml where used. Scoring stops before loading a model if any listed file is missing,
differs from its digest, or cannot be decoded. Supply `--model` for each model
to score, and `--clean --live` with a Silero model to score through the live
pipeline. A clip with a piece that fails to transcribe stops the scoring.

Both scripts leave candidates in a unique ignored directory here and compare
them with the committed inputs. Review any difference and check the source
against the corpus before accepting it. List approved paths in .gitignore and
their SHA-256 sums in audio.sha256. Run bash .github/audio.sh from the root
after staging to check the index. Review transcripts separately for privacy.
