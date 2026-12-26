# Sourced by both generators from this directory. Keep candidates for review.
sample_rate=16000
stage=$(mktemp -d .candidates.XXXXXXXX)
echo "Candidates: $PWD/$stage" >&2

render() {
    name=$1
    shift
    ffmpeg -nostdin -hide_banner -loglevel error -n "$@" \
        -ar "$sample_rate" -ac 1 -c:a pcm_s16le -map_metadata -1 -fflags +bitexact -flags:a +bitexact "$stage/$name.wav"
    ffprobe -v error -show_entries stream=codec_name,sample_rate,channels -of csv=p=0 "$stage/$name.wav" |
        grep -Fx "pcm_s16le,$sample_rate,1"
}

# Name every clip that differs, not only the first.
verify() {
    differs=0
    for candidate in "$stage"/*.wav; do
        cmp "$candidate" "${candidate##*/}" || differs=1
    done
    return "$differs"
}
