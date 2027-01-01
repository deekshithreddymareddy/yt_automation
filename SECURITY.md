# Security

Local Shorts is made for one person on one computer. This page says what it protects, how, and what it does not try to do.

## What leaves the computer

| Goes to | What | When |
| --- | --- | --- |
| Anthropic | The text Claude works on: transcripts, scripts, the source text of a story. Never video, audio or pictures. | Only with `ANTHROPIC_API_KEY` set. |
| Google (YouTube Data API) | The search words of a niche or topic. | Only with `YOUTUBE_API_KEY` set. |
| Pexels, Pixabay, Coverr | The search words for stock video. | Only with their keys set. |
| Wikipedia, Wikimedia Commons, Library of Congress, NASA, the Met, Openverse, Internet Archive | The search words for a story's facts, photos and film. | When a true story is made. |

Voice, pictures, transcription, editing and every check run on the PC. Without any key the app still cuts Shorts from a
video with a local model.

## Keys

- Keys live only in `.env`, which git ignores. `.env.example` is a template and a test checks that no key is ever filled in.
- Each key is sent only to its own service, in a request header where the service allows it.
- Keys never go to the browser, to logs, to reports or into error messages. An unexpected error is shown as its first line only.
- Requests to the free archives carry a generic client name. A contact is added for Wikipedia only when the owner puts one
  in `WIKI_CONTACT`; an e-mail address given there is never sent.

## The website

- It listens on `127.0.0.1` only. The host name of every request is checked (`TrustedHostMiddleware`), so another site
  cannot reach it through a DNS trick.
- A request that changes something must come from the app's own page: another origin is refused with 403. There is no
  wildcard CORS.
- The pages build their content with `textContent`, never with `innerHTML`; tests check that. Titles and descriptions
  from YouTube or Claude can therefore not run as script.
- No other site can show a page of the app inside its own: every page, file and API answer carries `X-Frame-Options: DENY` and
  `frame-ancestors 'none'`, so a hidden frame cannot collect the clicks that start a video.
- Every answer carries `X-Content-Type-Options: nosniff`, API answers are never cached, and SEO Studio has a strict
  Content-Security-Policy. SEO requests are limited to 2 MB and can be protected with `SEO_ACCESS_TOKEN`.
- Files are served only from inside the outputs folder, and only as finished videos and pictures.

## Sharing a link

`start_share.ps1` can show the site to somebody else for a while. In that mode:

- Nothing that spends the owner's money works: finding videos, Autopilot and History are refused ("works only on the
  owner's computer"). Jobs from visitors use the local model, unless the owner sets `LOCAL_SHORTS_PUBLIC_CLAUDE=1`.
- Only the one exact HTTPS address the owner gave is accepted as a second origin.
- Visitors get a separate workspace for SEO Studio.
- A visitor cannot fill the owner's disk: an uploaded video may be 4 GB at most (`SHARED_UPLOAD_LIMIT_GB` in `config.py`),
  and it is refused before a byte of it is kept. On the owner's own PC only the room on the disk limits a file; in both
  cases 5 GB of the disk stays free.

## Spending

- One long video may cost at most `CLAUDE_RUN_HARD_CAP` (4 US dollars) in Claude calls. A call that could cross the limit is
  not made.
- One video is made at a time. Nothing starts by itself.
- The YouTube quota and the Claude dollars of the market research are counted per day in a ledger (`market/quota.py`).

## Content rules

- A true story needs a source. The topic rules (`topicbank.py`) refuse stories the safety rules do not allow, for
  example cases with child victims or with living private people. The refusal says why, and nothing is spent on it.
- Every script is read by a free check (`fearcheck.py`) before it is voiced: nobody living and uncharged is made to
  look guilty, and a child of the story is never painted.
- Every real photo keeps its maker, licence and credit. A photo without a known licence is not used.

## What it does not do

There are no user accounts, no roles and no encryption of the files on disk: whoever can use the PC can use the app. It is
not made to be put on the open internet as it is.

## Reporting a problem

Open an issue on GitHub. If it is about a leaked key or something that should not be public, say only that in the issue and
ask for a private way to send the details.
