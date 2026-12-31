# Your voice sample

The story engine writes better when it can see how **you** talk. This little tool listens to a recording of you, writes
down 200-300 of your words, and saves them where the app looks for them. You do it once.

## 1. Record (about 3 minutes)

- Use the voice recorder app on your phone.
- Sit in a quiet room, with the fan and the TV off. Hold the phone about a hand's length from your mouth.
- Tell **one true story to a friend**, in English, out loud: something that happened to you. A night you got lost, a
  strange thing you saw, a day that went wrong.
- Talk for 2 to 3 minutes. The tool needs at least 200 words.
- **Do not read from paper.** Reading sounds like writing. Say "um", stop, start again: all of that is fine.
- Leave out private things (full names, addresses, phone numbers). See "What stays private" below.

## 2. Put the recording on this PC

Send it to yourself, or connect the phone with a cable, and save it in your **Downloads** folder.
It can be an `.m4a`, `.mp3`, `.wav` or `.ogg` file.

## 3. Run one command

Open the `yt_shorts` folder in File Explorer, click the address bar at the top, type `powershell` and press Enter.
Then type this, with your own file's name:

```powershell
.\.venv\Scripts\python.exe tools\voice_sample\voice_sample.py "$HOME\Downloads\my story.m4a"
```

It asks whether the voice is yours, or whether the speaker has agreed. Type `yes` and press Enter.
Then wait: a recording of 1.5 minutes took about 2 minutes on this PC.

At the end it prints how you talk (sentence length, joining words, contractions, speed, pauses) and shows the saved words.
Read them once. To correct a word, open `youtuber\data\voice_sample.txt` in Notepad, change it and save.
That is all: the app finds the file by itself.

## If it says...

| It says | Do this |
|---|---|
| Only 140 words were heard | Record a bit more and give both files: `... voice_sample.py "one.m4a" "two.m4a"` |
| There is no file at ... | Check the name. Keep the quote marks. |
| sounds like the language "te" | Is it in English? Then add `--language en` at the end. |
| could not be read | Save or export the recording as mp3 and try again. |

Running it again replaces the sample. The one before stays beside it as `voice_sample.previous.txt`.

Extras, added at the end of the command: `--keep-fillers` keeps "um" and "uh" in the sample. `--gpu` uses the graphics card,
which is faster, but do not use it while the app is making a video.

## Cutting long recordings into clips (for later)

This is only for the day you want to train a voice or a style. It trains nothing by itself.

```powershell
.\.venv\Scripts\python.exe tools\voice_sample\voice_sample.py --clips "$HOME\Downloads\long recording.m4a"
```

It cuts the recording into clips of 3 to 12 seconds, always in a silence, and writes down the words of each one. Clips that
are noisy, too loud or unclear are left out, and it tells you how many. They go to `models\voice_training\`, with the
words in `metadata.csv`. For this, more is better: 20-30 minutes, always in the same quiet room.

## What stays private

- The recording never leaves this PC. The words are written down by the speech model that is already here, offline.
- `models\voice_training\` is private: the app never shows it, uploads it or puts it in a video. Do not share it.
- `voice_sample.txt` is different. Its 200-300 words are **sent to Claude** as an example each time a story is written.
  So nothing private should be in it.
- Only use your own voice, or the voice of somebody who has clearly said yes to this. Never a YouTuber's.
