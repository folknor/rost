# Which audio is decoded and which text is typed

`Dictation::cut` discards a quiet piece while leaving capture open.
`Dictation::finish` discards the remaining audio when all complete frames
are quiet. These decisions keep quiet audio pieces out of the transcriber.

Whisper can discard a window based on its silence and text confidence scores.
Decoder non-speech suppression masks specific tokens. The app examines each
complete rendered segment as well. It drops known hallucination phrases
using ASCII case-insensitive matching and drops fully bracketed or
parenthesized segments shorter than 30 bytes. It joins the surviving segments,
may retry implausibly fast text with full audio context, and removes consecutive
word loops before returning the piece.

`pipeline::join` omits empty pieces and marks failed pieces when some piece
produced text. If every piece is empty or failed, there is nothing to type.
