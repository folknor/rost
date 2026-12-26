#!/bin/sh
# Cuts the Norwegian speech the benches transcribe out of the Norwegian Parliamentary Speech Corpus
# (NPSC) 1.1 from the National Library of Norway, CC0; NPSC.md has the credit. Every clip comes
# from one recording of the sitting of 10 January 2017, `20170110/20170110-095504.wav` in the
# archive `NPSC_1.tar.gz` (48 kHz stereo PCM-16). The times, in seconds, are the start of the first
# and the end of the last sentence of a run: `start_time` and `end_time` in
# `20170110/20170110_sentence_data.json`, which are in ms. There is no padding, since the next
# sentence often starts within 50 ms. Each clip is one speaker, and fasit.json holds the
# sentences' `sentence_text`, the transcribers' verbatim text.
#
# The WAV files in git are the input, not this script: another ffmpeg may give other bytes, and a
# file whose bytes change is a new recording with a new name in bench.toml.
#
# Usage: npsc.sh PATH/TO/20170110-095504.wav TRUSTED_SHA256
set -eu
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 PATH/TO/20170110-095504.wav TRUSTED_SHA256" >&2
    exit 1
fi
sitting=$(realpath "$1")
cd "$(dirname "$0")"

test "${sitting##*/}" = 20170110-095504.wav
actual=$(sha256sum < "$sitting")
if [ "${actual%% *}" != "$2" ]; then
    echo "NPSC sitting differs from the expected SHA-256" >&2
    exit 1
fi
ffprobe -v error -show_entries stream=codec_name,sample_rate,channels -of csv=p=0 "$sitting" |
    grep -Fx "pcm_s16le,48000,2"
. ./stage.sh

cut() {
    render "$1" -ss "$2" -to "$3" -i "$sitting"
}

# Margunn Ebbesen, Northern Norway, one sentence.
cut npsc-short 9522.094 9526.467
# Odd Omland, Southern Norway, one sentence.
cut npsc-short-south 12701.215 12705.390
# Line Henriette Hjemdal, Eastern Norway, one sentence.
cut npsc-short-east 10716.627 10719.714
# Pål Farstad, Western Norway, three sentences: fits in one window.
cut npsc-window 11082.322 11107.752
# Jorodd Asphjell, Trøndelag, six sentences: needs at least two windows.
cut npsc-long 9686.454 9731.760
verify
