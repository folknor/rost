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
from 2012, which has AVX only, the small model takes about 3 seconds for 27 seconds of speech.

The models write standard Bokmål, or Nynorsk if you ask for it, also when you speak dialect. Expect
mistakes, and many more of them in dialect than in standard speech.

## Install

```bash
cargo install roest-dictation
```

### Models

Download these four files. The commands put them beside the config file, where røst looks for them:

```bash
mkdir -p ~/.config/rost/models/{stt,wake_word,vad}
cd ~/.config/rost

# Speech to text: nb-whisper-small, 175 MB
wget -O models/stt/nb-whisper-small-q5_0.bin \
  https://huggingface.co/NbAiLab/nb-whisper-small/resolve/main/ggml-model-q5_0.bin

# Wake word: two files that every wake word needs, and "Hey Jarvis" itself
wget -P models/wake_word \
  https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx \
  https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx \
  https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_jarvis_v0.1.onnx

# Speech detection: Silero VAD
wget -O models/vad/silero_vad.onnx \
  https://github.com/snakers4/silero-vad/raw/v6.2.1/src/silero_vad/data/silero_vad.onnx
```

The models are not part of røst and have their own licenses:

- nb-whisper: Apache 2.0.
- Silero VAD: MIT.
- openWakeWord's pretrained models, "Hey Jarvis" among them:
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), so **not for commercial use**.
  Its README does not say whether that includes the two files that every wake word needs.

### Config file

Save this as `~/.config/rost/config.toml`:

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

Wait for "waiting for the wake word", say "Hey Jarvis", and speak. The text shows up while you speak. Two
seconds of silence end the dictation, and the final text follows. Ctrl+C quits. `--quiet` hides the log.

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
  | sudo tee /etc/udev/rules.d/80-uinput.rules
```

If no service starts `ydotoold`, run it as your own user, not as root: only the user that started it may use
its socket.

Check that typing works. This should put "hello" on your command line:

```bash
ydotool type hello
```

## Use

```bash
rost
```

1. Say "Hey Jarvis". The log says that it is listening, and you can also have it
   [play a sound](#sounds).
2. Speak. A dictation can last up to 5 minutes. If you say nothing for 5 seconds, røst goes back to waiting.
3. Stop for 2 seconds. røst types the text into the window that has focus.

Nothing is typed before the dictation is over. Keep the window you want focused until the typing is done,
since the text goes to whatever window has focus at that moment. You can start the next dictation before the
last one is typed. They are typed in order.

If part of a dictation could not be transcribed, røst types `[...]` in its place and logs why. If the
microphone disappears, røst types what it heard until then and keeps trying to open it again.

Ctrl+C stops røst and drops what is not typed yet. røst checks for it right before it starts `ydotool`. Once
it has passed that check, `ydotool` can go on typing after røst has stopped. If the part of røst that types
or shows the text fails, røst stops listening too.

røst discards what `ydotool` prints, to keep dictated text out of the log. If the log says that `ydotool`
failed, `ydotool type hello` shows why.

## Configuration

røst reads the first of these that it finds:

1. The file given with `--config FILE`
2. `$XDG_CONFIG_HOME/rost/config.toml`, or `~/.config/rost/config.toml` if `XDG_CONFIG_HOME` is not set
3. `config.toml` in the current directory

Relative paths in the file count from the folder it is in. `~` is not expanded. Unknown sections and keys are
errors, so a typo does not go unnoticed. `rost` and `live-test` need the sections `[audio]`, `[words.wake]`,
`[vad]` and `[stt]`.

### Microphone and speaker

```toml
[audio]
input_device = "default"
output_device = "default"   # only for the wake sound
```

`"default"` is the default of the sound server. Otherwise give the internal name of a device, or a part of its
name or description. Upper and lower case count. `rost devices` lists them all, and works without a config
file. If several match, røst uses the first and logs the others. What the speakers play (a "Monitor of") is
never used as a microphone.

### Sounds

```toml
[audio]
wake_sound = "wake.wav"   # played when røst hears the wake word
sound_volume = 1.0        # 0 to 1
```

The sound can be WAV, MP3, Ogg Vorbis, FLAC, MP4 or AAC, and up to 10 seconds long. røst listens while it plays.

### Wake, submit and cancel words

```toml
[words]
models_dir = "models/wake_word"

[words.wake]
model = "hey_jarvis_v0.1"
threshold = 0.5            # 0 to 1, lower triggers more easily

# Optional, and only if you have models for them
[words.submit]
model = "my_submit_word"

[words.cancel]
model = "my_cancel_word"
```

The submit word ends a dictation at once, without waiting for silence. The cancel word throws away the
dictation you are in the middle of. Neither is set up unless you configure it.

`model` is the name of an openWakeWord classifier in `models_dir`, without `.onnx`. It can also be a path. The
two files `melspectrogram.onnx` and `embedding_model.onnx` must be in `models_dir`. The
[community collection](https://github.com/fwartner/home-assistant-wakewords-collection/tree/main/en) has many
other words. Check the license of each. røst refuses a classifier built in another way than these.

If there is a JSON file beside the model, with the same name and a `probability_cutoff` in it, that value is
used instead of `threshold`.

Pause briefly, about a third of a second, before the submit word. røst then leaves it out of the text. Without
a pause it cannot tell where the word begins, and types it too.

### End of speech

```toml
[vad]
model_path = "models/vad/silero_vad.onnx"
speech_threshold = 0.5
silence_duration_ms = 2000     # a dictation ends after this much silence
min_speech_duration_ms = 250   # anything shorter does not count as speech
no_speech_timeout_ms = 5000    # go back to waiting if nobody has spoken by then
```

These are the defaults. Silero VAD 5.0 to 6.3 work. The `silero_vad.onnx` that comes with openWakeWord is
older and does not.

### Speech to text

```toml
[stt]
model_path = "models/stt/nb-whisper-small-q5_0.bin"
language = "no"    # "no" is Bokmål, "nn" is Nynorsk
beam_size = 5      # how many versions of the text it weighs at a time, 1 to 8. 1 is fastest
vocabulary = ["Varhaug", "Vigrestad"]   # names to expect, spelled as they should be typed
```

Only `model_path` is required. Keep `vocabulary` short and to the point. In tests on a few recordings it fixed
some names and missed others, and a list that did not fit added mistakes.

A larger model takes longer. In a small test, medium made about half as many mistakes as small in standard
Bokmål, but no fewer in dialect.

| Model | Size | Download |
|---|---|---|
| small | 175 MB | [ggml-model-q5_0.bin](https://huggingface.co/NbAiLab/nb-whisper-small/resolve/main/ggml-model-q5_0.bin) |
| medium | 540 MB | [ggml-model-q5_0.bin](https://huggingface.co/NbAiLab/nb-whisper-medium/resolve/main/ggml-model-q5_0.bin) |
| large | 1.1 GB | [ggml-model-q5_0.bin](https://huggingface.co/NbAiLab/nb-whisper-large/resolve/main/ggml-model-q5_0.bin) |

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

Play `dump.wav`. If your voice is not in it, or sounds wrong, choose another `input_device`. If it sounds
fine, see what each step makes of it:

```bash
rost probe-wakeword dump.wav    # the score of the wake word, near 1 when it is heard
rost probe-vad dump.wav         # where there is speech
rost transcribe dump.wav        # the text of the whole file
rost probe-dictation dump.wav   # everything but the microphone and the typing
```

These also take recordings of your own, as 16 kHz mono WAV files with 16 bits per sample.
`RUST_LOG=debug rost` logs more.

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
