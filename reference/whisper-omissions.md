# When a timestamp changes the words

On bygg at ea9b63c, nb-whisper medium q5_0 missed one of seven repetitions on
`dump.wav`. The speaker supplied the count. Both engines saw the whole recording
in one window. The omission is already in the chosen tokens, before segment
cutting, silence detection or any cleanup in the application.

## Greedy decoding

With the bench settings, four threads and 1286 audio positions, the first eight
tokens agree. Token nine ends the first segment. These are natural log
probabilities at the same prefix. Higher wins.

| Scorer | 4.52 s | 5.72 s | Repetitions |
|---|---:|---:|---:|
| rost-whisper, AVX2 | -1.449 | -1.332 | 6 |
| whisper.cpp via whisper-rs 0.16 | -1.374 | -1.436 | 7 |
| whisper.cpp, one thread | -1.436 | -1.272 | 6 |

Force just token nine to the other engine's choice and resume greedy decoding.
The complete texts swap. After 4.52 s the next segment starts at 4.54 s and
ends at 7.78 s. After 5.72 s it starts at 5.82 s and ends at 9.26 s. The
different segment boundaries change what the decoder sees before the run of
four repetitions. Both paths cover that audio. Only one emits all four.

Replaying each completed sequence in both decoders gives a second check.
Apply the same Rust token restrictions to both rows of logits after each
prefix. On the 65-token Rust path the only disagreement about the next
best token is at token nine. On the 73-token whisper.cpp path there is one
more at token 46, another timestamp. Both paths are legal in both engines.

## Beam search

At width five the winning paths differ from the very first timestamp. Rust's
winner starts at 0.06 s, whisper.cpp's at 0.02 s. The latter is the most
likely first token in both engines. Both paths survive in Rust until token
20. Here is what happens if the Rust search runs first on its own decoder,
then on whisper.cpp's decoder via `TokenModel`, with the same search rules.
The scores are cumulative log probabilities, before length normalization.

| Decoder | Best continuation of the 4.52 s path | Rank among candidates | Fifth place |
|---|---:|---:|---:|
| rost-whisper | -7.457 | 9 | -7.014 |
| whisper.cpp | -7.339 | 11 | -6.818 |

Neither keeps that path. The two runs return identical tokens. The
whisper.cpp beam search draws candidates with replacement. It can
miss higher scoring alternatives and keep this path.

Restricting token nine to 4.52 s in Rust recovers the seven-repetition text
at width five too. Its mean log probability is -0.26661, just below the
unrestricted winner's -0.26537. That winner passes the entropy test and
comfortably clears the -1 fallback threshold. A confident omission gives
the retry logic no signal. Even keeping both completed paths would leave
the six-repetition text ahead under the current ranking rule.

## Independent arithmetic check

Rust's packed q5_0 products quantize blocks of activations too. To check
the model without that rounding, expand both sets of weights to f32 with
`WeightFormat::F32`. In a probe copy of whisper.cpp, use ggml's own q5_0
reader to expand the same matrices, use f32 convolutions and attention
caches, and evaluate GELU with erf. Feed both encoders the same Rust mel
window. This checks the network independently of differences in the audio
front ends. It cannot recover precision already lost in the model file.

At eight threads the norm of the encoder difference divided by the norm
of whisper.cpp's output was 0.000017. With the Rust search and each decoder
in turn, all 65 greedy tokens and all 66 beam-5 tokens agreed. Replaying
these paths with the same token restrictions gave maximum absolute
differences in chosen-token log probabilities below 0.0001. Both still
gave six repetitions. This rules out the packed kernels as a necessary
cause. It does not single out one rounding operation in the stock engines.

## Sensitivity to context

These are counts on the same recording and model at four threads. Each cell
gives rost-whisper followed by whisper.cpp. Turning temperature fallback on
or off made no difference to any of these texts.

| Audio positions | Greedy | Beam 5 |
|---:|---:|---:|
| 1186 | 7 / 6 | 6 / 6 |
| 1236 | 6 / 6 | 6 / 6 |
| 1286 | 6 / 7 | 6 / 7 |
| 1336 | 7 / 7 | 6 / 7 |
| 1500 | 6 / 7 | 6 / 6 |

The counts alone say nothing about the accuracy of the other words. Neither
full context nor agreement between engines establishes the correct count.
With 1286 positions Rust also returns six at widths 2, 3, 4, 6 and 8.
At widths 1 and 5 the Rust texts were unchanged at 1, 4 and 12 threads.

## Controls

On the eight complete FLEURS recordings, greedy decoding with the fitted
context and fallback off gave identical trimmed text across engines on
both small and medium. Beam 5 with fallback agreed on all eight for small
and seven for medium. Switching Rust from the fitted context to 1500
positions changed six of eight texts for small and two for medium at beam
5. These comparisons measure agreement, without a reference transcript.

On the 1.26 s cut starting just before the first repetition, medium with
beam 5 and fallback gave 61 words with 163 positions and two with 1500,
before application filters. Choosing the longer text would keep the error.

## What to test before changing the search

Use speaker-verified counts or transcripts. Include genuine repetition,
short clips, silence, several voices and both model sizes. Measure omissions
and insertions separately. For example, a second decode with different
context can expose a disagreement, but preferring more words also rewards
hallucinations. Test whether independent evidence of speech in the disputed
interval can select the better result. A timestamp spanning that interval
does not tell how many words were said.
