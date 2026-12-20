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

The other clips here (`short`, `window`, `long`, `repeat`) are synthetic English from flite; see
`make.sh`.
