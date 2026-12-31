Add only audio you own or have permission to use. No music or effects are downloaded.

Built-in sounds: `generated/` holds music beds (upbeat, chill, dramatic,
inspiring, mysterious) and effects (whoosh, pop, ding, impact) that this app
synthesizes itself with `python sounds.py`, so they are royalty-free and safe to
post. Autopilot always uses them. Clips use them only when `music/` or `sfx/`
has no files of your own; turn that off with `CLIP_GENERATED_MUSIC` and
`CLIP_GENERATED_SFX` in `config.py`. `python sounds.py --force` makes them again.

Music: put WAV, MP3, M4A, AAC, OGG or FLAC tracks in `music/`. One random track
per clip is looped/trimmed, played quietly and ducked under the source voice.

Effects: put files in `sfx/`, named by category: `whoosh_1.wav`, `pop_1.wav`,
`ding_1.wav`, `impact_1.wav`, `meme_laugh_1.wav`. Variants are selected randomly.
Meme effects are selected only when the LLM identifies a joke. Missing categories
are skipped and recorded in `sfx_plan.json`. Use short, clean effects; playback
is capped at 1.5 seconds with a fade. Default effect level is low.

The plan stores clip-relative seconds, original source seconds, the chosen file,
the trigger word, selection reason, and rendered/missing status. Very short or
sparse clips may have fewer than two events to avoid inventing speech or crowding.

Fear videos (murder mysteries, true crime, ghost and scary stories): put your own
beds in `music/dread/`, `music/suspense/` or `music/eerie/`, and your own effects
in `sfx/boom/`, `sfx/swell/`, `sfx/heartbeat/`, `sfx/static/`, `sfx/roomtone/` or
`sfx/wind/`. Your files are used ahead of the made ones. Use only CC0 or YouTube
Audio Library files; see `README-licences.txt`.
