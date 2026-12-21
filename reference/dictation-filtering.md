# Which audio is decoded and which text is typed

For each piece, including the last one, the live driver skips transcription
when all its complete frames are known to be quiet. A failed detector frame
counts as unknown.

Whisper can discard a window based on its silence and text confidence scores.
Decoder non-speech suppression masks specific tokens. `roest::transcribe::Cleaner`
examines each complete rendered segment as well. It drops known hallucination phrases
using ASCII case-insensitive matching and drops fully bracketed or
parenthesized segments shorter than 30 bytes. It joins the surviving segments,
may retry implausibly fast text with full audio context, and removes consecutive
word loops before returning the piece.

A dictation's final text comes as `roest::transcribe::FinalText`, the text of each
piece or its failure. `FinalText::render` joins the texts with one space,
leaving out empty ones, and puts a mark (`[...]` in `rost`) where a piece
failed. `FinalText::has_text` is false when every piece is empty or failed, and
then `rost` types nothing. Every consumer renders the same way, so live-test
shows what `rost` types.
