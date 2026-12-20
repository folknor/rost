# Findings

## F10. Custom word matching has not been tried since the embeddings changed

`src/detect.rs`, `src/enroll.rs`. The extractor now gives 12.5 embeddings per second instead of 7.8,
with different values. The default `detect --threshold` of 0.4 and the length slack of 3 embeddings
(240 ms) were carried over from the old rate, not measured. Enrollment needs a microphone, so this
was not run. Enroll a word, run `detect --verbose`, and compare distances for the word and for other
speech. `README.md` should also say that words enrolled before format version 2 must be recorded
again; `load` already refuses them with that message.

## F11. Audio dropped under load is spliced without telling the wake word front end

`src/audio.rs` drops a chunk when its capture channel is full and skips a block when the resampler
fails. `EmbeddingExtractor` then treats the audio on both sides as consecutive, so mel windows span
the gap. The effect is a possible missed or false wake word just after an overload. Read from the
code, not observed.

## F72. Losing and reopening a real microphone is untested

`AudioStream` in `src/audio.rs` is tested with a fake device only. Unplug the microphone during a
dictation and while idle: røst should type what it heard, and the wake word should work within a few
seconds of plugging it in again. Ctrl+C should work in between. Also check that a `ROST_DUMP_WAV` file
from that session opens.

## F40. The engine does not notice repetition in a text of 32 tokens or fewer

`crates/rost-whisper/src/decoding/search.rs`. Both the early stop and the entropy threshold need more
than 32 tokens, as in whisper.cpp. A short clip typed three times over stays below that and
passes if the model is confident. A lower limit for short clips would catch it, but must not reject
something that was really said several times. `Transcriber::transcribe` in `src/stt.rs` decodes a clip
again if it gives more letters than can be said in its length. Read from the code, not observed with
the engine.

## F92. The engine crate carries no license notices

`crates/rost-whisper` has no license file or source credit, and nothing in its sources names the
clones in `research/`. The Goal in `notes/stt-engine.md` says notices are kept for code taken from
them. Establish whether anything was ported (the q5_0 layout, the mel, the beam bookkeeping), and add
the notices that apply.

## F140. ydotool does not type Norwegian letters, as far as its source shows

`README.md` says `ydotool type` falls back to Unicode keysym injection for them. The upstream source
of 1.0.4 (and of its main branch) has no such fallback. It looks every byte up in a table of 128 ASCII
keys, and the bytes of "æ", "ø" and "å" are outside it: a negative index where `char` is signed. 0.1.8
drops the rest of the 128 bytes it has read when it meets an unknown character. The table also assumes
a US layout, so some punctuation comes out wrong on a Norwegian one. Read from the source, not run.
Find out which version or patch is installed where røst runs, and what arrives in the window. If the
letters are lost, røst needs another way to type, and the README is wrong either way.

## F120. Cross-attention reads the keys and values of the whole audio at every decoder step

`crates/rost-whisper/src/kernels/key_values.rs` keeps them as `f32`. With the small model and a full
window that is 110 MB over the twelve layers, read once per step for all beams together, next to about
100 MB of weights. It should cost a good part of each step wherever the caches do not hold it. Keeping
them in 16 bits would halve it, but changes the arithmetic, and the Xeon cannot convert half precision
in hardware. Sizes calculated, the share of the time not measured.

## F190. Whisper can end its text early, and the rest of the piece is lost

The model sometimes ends its text after a finished segment, long before the audio ends.
`segments::cut` in `crates/rost-whisper/src/decoding/segments.rs` then skips the rest of the window, as
whisper.cpp and OpenAI's code do. What is typed looks complete. `brokkr run -- probe-dictation dump.wav`
shows it: the dictation is cut off by the end of the file, and what follows the first three phrases is
missing. whisper.cpp got that one right, but has the same fault on other cuts.

Measured with the small model and beam 5 at ea9b63c. Of 579 cuts of 15 to 27 s at arbitrary places, 64
gave under 60% of the words that neighbouring cuts gave, and 57 with whisper.cpp, mostly the same ones. Of
194 made like real dictations, from the wake word or a pause to the end of the speech plus about 2 s of room
sound, 8 and 7 gave under 75% of the words due, and none under 60%. So it matters most where a piece ends without silence:
at a forced cut, a submit word, a lost microphone. One speaker and eight sentences read aloud.

Candidate: if røst's VAD heard speech well after the last segment ends, transcribe the rest again. To
test first: words typed twice when the last timestamp is too early, and text made up when the VAD took
noise for speech, since nb-whisper makes up text for silence and never reports it.
`reference/whisper-omissions.md` describes a different loss, inside a text.
