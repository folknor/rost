#!/bin/sh
# Makes the speech the benches transcribe, with flite, CMU's speech synthesizer, through ffmpeg:
# 16 kHz mono PCM-16 WAV. The texts are written for these benches. The WAV files in git are the
# input, not this script: another flite or ffmpeg may give other bytes, and a file whose bytes
# change is a new recording with a new name in bench.toml.
set -eu
cd "$(dirname "$0")"

say() {
    ffmpeg -hide_banner -loglevel error -y -f lavfi -i "flite=voice=slt:text='$2'" \
        -ar 16000 -ac 1 -c:a pcm_s16le -map_metadata -1 -fflags +bitexact -flags:a +bitexact "$1.wav"
}

say short 'Send a message to Anna and tell her that I will be home at six tonight.'

say window 'Tomorrow morning the team meets at nine in the small room on the second floor. \
Please bring the numbers from last week, the plan for the new office, and the list of people \
who still need a key card. After the meeting we will walk over to the station together, \
because the train to the airport leaves at half past eleven and nobody wants to miss it again. \
If you cannot come, write to me before eight, and say who will take your place. \
Thank you all, and see you there.'

# A few words over and over, which the engine takes for a loop and decodes again at higher
# temperatures. How often they are said matters: with a few more or fewer, some settings accepted
# the first text. It stays on one line, since a line break in the text reaches flite and gives other
# bytes.
say counting 'One, two, three. One, two, three. One, two, three. One, two, three. One, two, three. One, two, three. One, two, three. One, two, three. One, two, three. One, two, three. One, two, three. One, two, three.'

say long 'The old harbour was quiet when the boats came in after the storm. Most of the fishermen \
had stayed at home that week, but three of them had gone out anyway, because the price of cod \
was higher than it had been for years. They came back tired and wet, with less fish than they had \
hoped for, and one of the boats had lost its radio. In the evening everyone met at the cafe by the \
water. They talked about the weather, about the new rules for the fishing grounds in the north, and \
about the young woman from the city who wanted to buy the empty warehouse and turn it into a \
school for boat builders. Nobody knew whether she would really do it.'
