# røst

Dictation for Norwegian on Linux. Say "Hey Jarvis", speak, and when you stop, the text is typed into the
window that has focus. The package is `roest-dictation`, and the program it installs is `rost`.

Everything runs on your own CPU. There is no cloud service, no GPU and no Python. røst opens no network
connections: it talks only to the sound server on your machine and to `ydotool`, which does the typing.

**Know this first: typing "æ", "ø" and "å" probably does not work.** By its source, `ydotool` 1.0.4 has
keys for ASCII characters only, and nothing it falls back on for others. It also types as if your keyboard
layout were US, so some punctuation comes out wrong on a Norwegian one. The text itself is right:
`rost live-test` shows it in the terminal instead of typing it, and needs no `ydotool`. Start with that.

## What you need

- Linux with PulseAudio, or PipeWire with `pipewire-pulse`, and a microphone
- Rust 1.97 or newer, and a linker (`build-essential` on Debian and Ubuntu)
- About 180 MB for the smallest of the speech models below
- For typing: `ydotool` 1.0.4 with its daemon `ydotoold`

A processor with AVX, or better AVX2 and FMA, is much faster than one without. On a six-core Xeon E5-1650
from 2012 (Sandy Bridge, AVX only), 25 seconds of speech take the small model under 3 seconds and the medium
model about 8.

The models write standard Bokmål, or Nynorsk if you ask for it, also when you speak dialect. Expect
mistakes, and many more of them in dialect than in standard speech.

## Install

```bash
cargo install roest-dictation
```

### Models

røst needs five files: nb-whisper-small, which turns speech into text (175 MB), two files that every wake word
needs and "Hey Jarvis" itself, and Silero VAD, which detects speech. Paste all of this at once. It downloads them
to a folder of their own, checks them, and only then puts them beside the config file, where røst looks for them:

```bash
(
set -e
mkdir -p "${XDG_CONFIG_HOME:-$HOME/.config}/rost"
cd "${XDG_CONFIG_HOME:-$HOME/.config}/rost"
if [ -e models ] || [ -L models ]; then
  echo "Nothing done: $PWD/models is there already"
  exit 1
fi
new=$(mktemp -d models.XXXXXX)
cd "$new"
mkdir stt wake_word vad
wget -O stt/nb-whisper-small-q5_0.bin https://huggingface.co/NbAiLab/nb-whisper-small/resolve/e9bb5cb83cb74c96239fd506163aa97cff2fce4c/ggml-model-q5_0.bin
wget -O wake_word/melspectrogram.onnx https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx
wget -O wake_word/embedding_model.onnx https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx
wget -O wake_word/hey_jarvis_v0.1.onnx https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_jarvis_v0.1.onnx
wget -O vad/silero_vad.onnx https://github.com/snakers4/silero-vad/raw/v6.2.1/src/silero_vad/data/silero_vad.onnx
sha256sum -c - <<'EOF'
2a9025afb6e825fc4ae6a46671e0cb2f43e62f1dec87270deea6fe61b5285a20  stt/nb-whisper-small-q5_0.bin
ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f  wake_word/melspectrogram.onnx
70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f  wake_word/embedding_model.onnx
94a13cfe60075b132f6a472e7e462e8123ee70861bc3fb58434a73712ee0d2cb  wake_word/hey_jarvis_v0.1.onnx
1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3  vad/silero_vad.onnx
EOF
cd ..
mv -T "$new" models
echo "The models are in $PWD/models"
)
```

If it stops before the last line, no models were installed, and what it downloaded is in a folder named `models.`
and six characters, which you can delete. It never touches a `models` folder that is there already. To add or
replace a file in one, use the address and checksum above for that file alone.

The models are not part of røst and have their own licenses:

- nb-whisper: Apache 2.0.
- Silero VAD: MIT.
- openWakeWord's pretrained models, "Hey Jarvis" among them:
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), so **not for commercial use**.
  Its README does not say whether that includes the two files that every wake word needs.

### Config file

Save this as `config.toml` beside the folder `models`, which is `~/.config/rost/config.toml` unless you have set
`XDG_CONFIG_HOME`:

```toml
[audio]
input_device = "default"

[words.wake]
model = "hey_jarvis_v0.1"

[vad]
model_path = "models/vad/silero_vad.onnx"

[stt]
model_path = "models/stt/nb-whisper-small-q5_0.bin"
```

### Try it without typing

```bash
rost live-test
```

Wait for "waiting for the wake word", say "Hey Jarvis", and speak. The line comes about two seconds after the
microphone opens, when the detector has heard enough to give its first score. The text shows up while you speak. Two
seconds of silence end the dictation, and the final text follows. Ctrl+C quits. `--quiet` keeps warnings and errors.

If nothing happens, see [When it does not hear you](#when-it-does-not-hear-you).

### Typing

`ydotoold` needs to write to `/dev/uinput`, which normally only root may do.

On Debian testing, and on Ubuntu from 26.04, the package `ydotool` has all that is needed. It runs `ydotoold`
as a service of your user, and lets the group `input` use `/dev/uinput`:

```bash
sudo apt install ydotool
sudo usermod -aG input $USER
```

Reboot, so that both take effect. Programs run by members of `input` can also read every key you press, in
any window.

Debian 12, and Ubuntu before 26.04, have `ydotool` 0.1.8. Do not use it: by its source it drops text after a
character it does not know, such as "å". Debian 13 has 1.0.4 in backports.

On other systems, install `ydotool` 1.0.4. If `/dev/uinput` still belongs to root alone after that, add the
rule that Debian uses, then add yourself to `input` as above and reboot:

```bash
echo 'KERNEL=="uinput", GROUP="input", MODE="0660", OPTIONS+="static_node=uinput"' \
  | sudo sh -C -c 'cat > /etc/udev/rules.d/80-uinput.rules'
```

If the file already exists the command fails. Inspect the existing rules before adding one.

If no service starts `ydotoold`, run it as your own user, not as root: only the user that started it may use
its socket.

Check that typing works. This should put "hello" on your command line:

```bash
printf hello | ydotool type --file -
```

## Use

```bash
rost
```

1. Wait until the log says "Waiting for the wake word", then say "Hey Jarvis". The log says that it is
   listening, and you can also have it [play a sound](#sounds).
2. Speak. A dictation can last up to 5 minutes. If you say nothing for 5 seconds, røst goes back to waiting.
3. Stop for 2 seconds. røst types the text into the window that has focus.

Nothing is typed before the dictation is over. Keep the window you want focused until the typing is done,
since the text goes to whatever window has focus at that moment. You can start the next dictation before the
last one is typed. They are typed in order, and none is dropped for having waited. `ydotool` needs about 40 ms
for each character, so a dictation of five minutes can take a few minutes to type, and what you say next comes
after that. Up to 64 texts of at most 64 KiB can wait, far more than anyone says meanwhile. If a text does not
fit, røst logs an error and does not type it.

If a piece fails, røst logs why and types `[...]` in its place if another piece yielded text. If every piece failed or
was empty, røst types nothing.

If the microphone disappears, røst keeps the interrupted dictation only if the speech detector has
already counted enough speech in one attempt (by default seven 32 ms frames). It tries to open the microphone
again at once, and then every 2 seconds for as long as it is gone. A microphone that opens but gives no lasting
sound is tried less and less often, at most 16 seconds apart. røst cannot hear the wake word until the log says
"Waiting for the wake word" once more. If the sound server sends numbers that cannot be sound, røst treats that as
an interruption too and opens the microphone again.

Ctrl+C stops røst and drops the texts it has not started to type. A text that `ydotool` is already typing is
finished first, so that you are not left with half of it. A second Ctrl+C exits at once, and `ydotool` can then
go on typing on its own. Then a `ROST_DUMP_WAV` recording may also be left incomplete. SIGTERM works like
Ctrl+C. While røst is starting, and in the commands that read a file, the first one exits at once.

If røst crashes while it listens, it stops listening but first types the finished texts that wait, in order, and
ends with the error after that. So text can still come after the error shows, for minutes if much waits: keep the
window focused, or press Ctrl+C to drop the texts it has not started to type. The dictation you were speaking, and
any that had no final text yet, are lost. `live-test` likewise shows what is finished before it ends.

If the part of røst that types or shows the text fails, røst stops listening too. If it was the typing itself,
the texts that wait are lost.

If you run røst as a systemd service, set `KillMode=mixed`, or systemd stops `ydotool` in the middle of a text
too, and a `TimeoutStopSec` long enough for the texts you dictate. After a crash, systemd can start røst again only
when the old one is done typing.

røst discards what `ydotool` prints, to keep dictated text out of the log. If the log says that `ydotool`
failed, the check above can show its diagnostics.

Each dictation starts `ydotool type --file -` using PATH, the working directory and environment
inherited by røst. Typing needs Linux `memfd_create` for stdin. Success means a clean exit and the
shared file position reaching the end. Check the receiving window to see which letters arrived.
If `ydotool` is not done after 10 seconds plus 80 ms per input byte, twice what it normally needs, røst takes
it to be hanging and kills its process group, then goes on with the next text. The same limit holds after
Ctrl+C or SIGTERM. For 5000 bytes that can mean waiting up to 410 seconds from dispatch.
Already queued keystrokes can still arrive. If the wait thread cannot start, restart røst to resume typing.

## Configuration

røst reads the first of these that it finds:

1. The file given with `--config FILE`
2. `$XDG_CONFIG_HOME/rost/config.toml`, or `~/.config/rost/config.toml` if `XDG_CONFIG_HOME` is not set
3. `config.toml` in the current directory

An explicit file must be readable. røst looks in the current directory only if the installed file does not exist, or
if neither variable is an absolute path. An empty or relative `XDG_CONFIG_HOME` counts as not set. The log shows
which file was read. Relative command-line paths and `ROST_DUMP_WAV` start in the current directory.
Relative paths in TOML count from the config folder, except word models below. No tilde expansion.
Every supplied section is validated, including unused sections. Unknown keys are errors.

| Command | audio | words.wake | vad | stt |
|---|---|---|---|---|
| rost | required | required | required | required |
| live-test | required | required | required | required |
| probe-dictation | ignored | required | required | required |
| probe-wakeword | ignored | required | ignored | ignored |
| probe-vad | ignored | ignored | required | ignored |
| transcribe | ignored | ignored | optional | required |
| devices | ignored | ignored | ignored | ignored |

`devices` skips even an explicit config file. `transcribe` uses VAD defaults when omitted.
Only plain `rost` uses wake sounds, output settings and `ROST_DUMP_WAV`. A valid `RUST_LOG`
overrides the info log level and `live-test --quiet`. Empty environment values count as unset.

For microphone, playback and device listing, `PULSE_SERVER` selects a whitespace-separated list of
local Unix sockets (absolute paths or `unix:/path`, optionally prefixed with this machine's ID in braces).
Otherwise røst tries `$PULSE_RUNTIME_PATH/native`, `$XDG_RUNTIME_DIR/pulse/native`,
`/run/user/<uid>/pulse/native` and `/run/pulse/native` in order. `PULSE_COOKIE` selects a required
256-byte cookie file. Otherwise røst tries `$XDG_CONFIG_HOME/pulse/cookie`, `~/.config/pulse/cookie`
and `~/.pulse-cookie`, then sends a zero cookie. The home cookies remain candidates even with XDG set.
Use absolute paths for Pulse variables. A relative `PULSE_COOKIE` is an error. Relative directories
and relative or empty socket addresses are skipped. At least one usable address is required when
`PULSE_SERVER` is set. The first audio connection fixes the search order for the process, skipping
duplicate paths. Each connection reads cookie files afresh. Debug logs show skipped cookie errors.

røst reads only regular files, up to a limit: 1 MiB for the config file and for the JSON file beside a word model,
16 MiB for each ONNX model and 64 MiB for the wake sound. So the config cannot come from a pipe. A speech model
must be a regular file too.

The client uses Unix domain sockets on Linux with `SO_PASSCRED` and requires PulseAudio protocol 14 or newer.
For addresses tagged with a machine ID, røst reads the first nonempty ID from `/etc/machine-id` or
`/var/lib/dbus/machine-id`. If neither is readable and nonempty, it skips all tagged addresses.
Once a socket connects, the search stops. If the handshake then fails, the error says with which socket and
cookies, and whether the server did not answer, is too old or refused. Later sockets are tried only if the
connection itself fails.

### Microphone and speaker

```toml
[audio]
input_device = "default"
output_device = "default"   # only for the wake sound
```

`"default"` is the default of the sound server. Otherwise give the internal name of a device, or a part of its
name or description. Upper and lower case count. `rost devices` lists them all, and works without a config
file. Empty names are invalid. An exact internal name wins silently. Otherwise røst keeps the previous
match on reconnect if possible, then falls back to the first match in server order. It logs multiple
matches when choosing a new device. Monitor sources are excluded from microphone selection.

### Sounds

```toml
[audio]
wake_sound = "wake.wav"   # played when røst hears the wake word
sound_volume = 1.0        # 0 to 1
```

The sound can be WAV, MP3, Ogg Vorbis, FLAC, MP4 or AAC, in a regular file of at most 64 MiB. It
must fit both limits after mixing to mono, 10 seconds and 1,920,000 samples. At 384 kHz that allows 5 seconds.
The decoder skips damaged packets and logs them at debug level. røst does not start if the mix has numbers in it that
cannot be sound.

røst tries the speaker for the first time when it hears the wake word. The server must accept the file's sample rate.
røst listens while the sound plays and skips a new sound if the previous one is still playing.

### Wake, submit and cancel words

```toml
[words]
models_dir = "models/wake_word"

[words.wake]
model = "hey_jarvis_v0.1"
threshold = 0.5            # 0 to 1, use a positive value

# Optional, and only if you have models for them
[words.submit]
model = "my_submit_word"

[words.cancel]
model = "my_cancel_word"
```

The submit word ends a dictation at once, without waiting for silence, and keeps it however little you said. The
shortest speech under [End of speech](#end-of-speech) does not apply to it. The cancel word throws away the
dictation you are in the middle of. Neither is set up unless you configure it.

`model` is the name of an openWakeWord classifier in `models_dir`, without `.onnx`. Relative paths start
in `models_dir`. Absolute paths bypass that directory. Both always get the suffix appended. The
two files `melspectrogram.onnx` and `embedding_model.onnx` must be in `models_dir`. The
[community collection](https://github.com/fwartner/home-assistant-wakewords-collection/tree/main/en) has many
other words. Check the license of each. røst refuses a classifier built in another way than these.

If there is a JSON file beside the model, with the same name and a `probability_cutoff` from 0 to 1 at its top
level, that value is used instead of `threshold`, and the log says which one won. Other fields, such as author
and version, are ignored. So is everything under `micro` in the files of the community collection: it belongs to
the `.tflite` model of the same name. røst does not start if the cutoff is not a number from 0 to 1, or if a
field looks like a misspelled cutoff.

Lower values trigger more easily. Zero fires on the first score after warm-up, even in silence, and cannot rise
again until reset. This can leave submit or cancel unavailable.

If two of the words use the same model, røst logs a warning. It does not start if submit and cancel do, since
cancel wins and every dictation would be thrown away.

Pause briefly, about a third of a second, before the submit word. That helps røst leave it out of the text. røst
listens again to what was said since the last pause, if that is at most about two seconds. It leaves all of that out
only if it hears the submit word there, and no longer hears it without the beginning. If it does, something else may
have been said first. Then, and whenever røst cannot tell, everything stays and the submit word may be typed too.

That check can be wrong. Something very short right before the word, such as a "ja", can go with it. At worst about
two seconds go, which can be a whole short dictation. So always pause after something short. It has only been tried
on recordings of one person saying "Hey Jarvis". Long phrases, or words that sound like themselves without their
beginning, may be typed more often. The log says what was left out, or why the word stays.

### End of speech

```toml
[vad]
model_path = "models/vad/silero_vad.onnx"
speech_threshold = 0.5
silence_duration_ms = 2000     # a dictation ends after this much silence
min_speech_duration_ms = 250   # 7 frames of 32 ms (224 ms) after rounding down
no_speech_timeout_ms = 5000    # go back to waiting if nobody has spoken by then
```

These are the defaults. Each time is a whole number from 1 to 300000 ms, the longest dictation, and is rounded down
to frames of 32 ms, but at least one. The log shows the times that are used. A dictation needs the shortest speech in
one go to be kept, unless the submit word ends it.

Silero VAD 5.0 to 6.3 work. The `silero_vad.onnx` that comes with openWakeWord is older and does not.

### Speech to text

```toml
[stt]
model_path = "models/stt/nb-whisper-small-q5_0.bin"
language = "no"    # "no" is Bokmål, "nn" is Nynorsk
beam_size = 5      # how many versions of the text it weighs at a time, 1 to 8. 1 is fastest
vocabulary = ["Varhaug", "Vigrestad"]   # names to expect, spelled as they should be typed
```

Only `model_path` is required. Keep `vocabulary` short and to the point. In tests on a few recordings it fixed
some names and missed others, and a list that did not suit what was said added
mistakes. An empty list gives no prompt. røst trims each entry, rejects blank
entries and commas at either end, then joins the entries with a comma and a space. It adds a period
unless the last entry already ends in a period, question mark or exclamation mark.

The result must fit in 4096 UTF-8 bytes. Whisper adds a leading space before counting tokens.
If the list exceeds either the byte limit or the model's token limit, røst refuses to start.
Shorten the list and try again.

A larger model takes longer. In a small test, medium made about half as many mistakes as small in standard
Bokmål, but no fewer in dialect.

| Model | Size | Download |
|---|---|---|
| small | 175 MB | [ggml-model-q5_0.bin](https://huggingface.co/NbAiLab/nb-whisper-small/resolve/e9bb5cb83cb74c96239fd506163aa97cff2fce4c/ggml-model-q5_0.bin) |
| medium | 540 MB | [ggml-model-q5_0.bin](https://huggingface.co/NbAiLab/nb-whisper-medium/resolve/d3a8e74ee398b63facc4a79ae9d0466cf807fe0c/ggml-model-q5_0.bin) |
| large | 1.1 GB | [ggml-model-q5_0.bin](https://huggingface.co/NbAiLab/nb-whisper-large/resolve/78cb1b6fd47d697cdd7f3106d64138a0009c5b76/ggml-model-q5_0.bin) |

All three files have the same name, so save each under a name of its own. The links are to fixed versions. If you
save medium and large under these names, run `sha256sum` in the folder `models` and compare:

```
18733de634af639a43b0f8c5f5a2ea0920de4c5b32a5570ec130981581c0e5e7  stt/nb-whisper-medium-q5_0.bin
feb5951ae694a62cfeb81fb501f6cfa8cc50d96bcddb1e4e8215f7006bac23a2  stt/nb-whisper-large-q5_0.bin
```

The file must be in whisper.cpp's GGML format, as q5_0 or without quantization. Other quantizations do not
load. [OpenAI's multilingual models](https://huggingface.co/ggerganov/whisper.cpp) have the same format and
should work, also for other languages with `language` set to match, but røst is not tested with them.

Whisper tends to make up certain phrases from silence, such as "Takk for at du så på." røst leaves them out
when they stand alone, also when you really said them.

## When it does not hear you

Record what røst hears, say the wake word and a sentence, and stop it with Ctrl+C:

```bash
ROST_DUMP_WAV=dump.wav rost
```

The file must not exist. røst never replaces one, and does not start if the name is taken, so remove the old dump
or choose a new name each time. The dump has everything the microphone picked up while røst ran, also what you
said outside dictations and in cancelled ones. Delete it when you are done.

If the microphone was gone for a while, the sound from before and after is back to back, with no mark in the
file. If the disk falls more than a minute behind, chunks are left out in the same way, and the log says how
many. The dump also has sound that røst itself had to skip because the computer was too slow. So what the
commands below find can differ from what røst did when it listened.

Play `dump.wav`. If your voice is not in it, or sounds wrong, choose another `input_device`. If it sounds
fine, see what each step makes of it:

```bash
rost probe-wakeword dump.wav    # the score of the wake word, near 1 when it is heard
rost probe-vad dump.wav         # where there is speech
rost transcribe dump.wav        # the text of the whole file
rost probe-dictation dump.wav   # everything but the microphone and the typing
```

`probe-wakeword` prints every score above 0.01 and marks each rise across the threshold. `probe-vad` prints every
frame above 0.05 and every frame it takes for speech. These two cutoffs do not follow the config, so that you see
weak scores too.

`probe-dictation` prints when each dictation starts, is cut and ends, but not what was said. Add `--show-text`
for the text of each piece and what would be typed.

These also take recordings of your own, as 16 kHz mono WAV files with 16 bits per sample. Audio is read in blocks.
The VAD probe keeps one score per frame for its summary. A file read error can come after earlier results.
`RUST_LOG=debug rost` logs more. While røst listens, at most 256 log lines wait for a slow terminal. If more
come, they are left out and counted.

## Thanks to

- [The National Library of Norway](https://www.nb.no/) for the [nb-whisper](https://huggingface.co/NbAiLab) models
- [OpenAI Whisper](https://github.com/openai/whisper) and [whisper.cpp](https://github.com/ggml-org/whisper.cpp)
  for the model, its decoding rules and the file format
- [Silero VAD](https://github.com/snakers4/silero-vad) for the speech detection
- [openWakeWord](https://github.com/dscripka/openWakeWord) for the wake words
- [pulseaudio-rs](https://github.com/colinmarc/pulseaudio-rs), which the PulseAudio code is adapted from

## License

Copyright (c) 2026 folknor. MIT, see `LICENSE` in the package. Parts are adapted from other projects.
`THIRD-PARTY-NOTICES.md`, in this package and in `roest` and `roest-whisper`, has their notices, which must go
along with every copy, also a compiled one.

røst is built with LLMs.
