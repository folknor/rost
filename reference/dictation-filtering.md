# Which audio is decoded and which text is typed

For each piece, including the last one, the live driver skips transcription
when all its complete frames are known to be quiet. A failed detector frame
counts as unknown.

The last piece is transcribed up to 37 detector frames (1.2 s) after its last sound. What comes after that is not
transcribed, whether the dictation ended by silence, a submit word, the length limit, lost audio or the end
of the input. The same goes for a rest of less than a frame, which the detector never judged. With less
silence than that at the end, everything is transcribed. The audio before a removed submit word ends in the
same way. This depends on the detector's scores alone, so the text is the same whether or not the final
began before the end was certain.

Silence is stricter than clear quiet here: a score of 0.1 or more is a trace of speech and counts as sound,
and so does a failed frame. A word so soft that the detector finds no trace of it, more than 1.2 s after
everything else that was said, is lost. See [how much of the silence at the end to
transcribe](whisper-omissions.md#how-much-of-the-silence-at-the-end-to-transcribe). The speech rate below is
judged by the audio that is transcribed.

Whisper can discard a window based on its silence and text confidence scores.
Decoder non-speech suppression masks specific tokens. `roest::transcribe::Cleaner`
examines each complete rendered segment as well. It drops known hallucination phrases
using ASCII case-insensitive matching and drops fully bracketed or
parenthesized segments shorter than 30 bytes after trimming. The opening
delimiter must first balance at the end, counting nested pairs of the same
kind. Thus `[a [b]]` drops out and `[a] keep me [b]` survives. It joins the surviving segments with
`roest_whisper::transcript::join`, may retry implausibly fast text with full audio
context, and removes consecutive word loops before returning the piece.

The retry is the same search on the same spectrogram, with only the audio context replaced
(`roest_whisper::Attempt::again_in`). A window that comes out with the same start, length and
remaining audio is taken from the first attempt. One that recovery tried in two parts is taken
only if both contexts give the same length for any audio, and is otherwise decoded again whole. If
every window can be taken, as with options that already ask for the full context, nothing is decoded
and the first text stays. The second text is used only if it has fewer letters and is not empty. A
retry that fails keeps the first text.

That join is the one rule for turning segments into text. The engine's
`Transcript::text`, the check of a recovered window and the whisper.cpp comparison in
the benchmarks use it too. It keeps the spacing the model wrote and only trims the two
ends of the whole, so that a word split over two segments stays one word. A character
split by a timestamp belongs to the segment where it begins. Spaces alone between two
timestamps go with the next words, or with the last ones at the end of a window. The filter
never adds or removes a space between segments: where it leaves nothing out, a piece
has the engine's own text until loops are removed.

Finals and previews scan left to right for the shortest group of 3 to 10
whitespace-separated words repeated at least three times consecutively.
Words match exactly, including case and punctuation. Nine identical words
collapse to three. An eleven-word group of distinct words repeated three
times survives. The filter keeps the first copy and cuts from its last
word's end through the last repeated word, preserving all other spacing.

A dictation's final text comes as `roest::transcribe::FinalText`, the text of each
piece or its failure. `FinalText::failures` gives the zero-based piece index and
the Whisper error for each gap. The program warns for each of these at `Done`.
A failed prediction that succeeds once the cut is known leaves no gap.
`FinalText::render` joins the texts with one space,
leaving out empty ones, and puts a mark (`[...]` in `rost`) where a piece
failed. `FinalText::has_text` is false when every piece is empty or failed, and
then `rost` types nothing. `live-test` says "(nothing to type)" there, and
`probe-dictation --show-text` says it too. `transcribe` shows the gap marks
even when there is nothing to type. It prints the text it has, and
then exits with an error if any piece failed, so that a script never takes a
text with a gap for a whole one.
