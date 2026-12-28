# Offline captions and translation in all eight languages

Ubuntu AMD64, 16 logical CPUs, 2026-12-28. This report supersedes the offline
speech and translation results in [SHIP_FAST_ACCEPTANCE.md](SHIP_FAST_ACCEPTANCE.md).

## What was wrong

Measured on the previous version at real speed, four FLEURS clips per language:

- Whisper Tiny re-transcribed an eight-second window, and every differing
  hypothesis was kept. Captions were 4.6 times (VI), 7.4 times (JA), 6.5 times
  (ES) and 2.3 times (DE) as long as the speech.
- A fixed volume gate silenced quiet speech. In EN, ZH, KO and FR a clip got no
  caption at all.
- The capture queue held eight chunks. On a busy CPU it dropped speech: 64
  chunks in a 50 s run. With 256 chunks the same run dropped none.
- Translation covered four pairs, needed a named spoken language, and was weak.

## Speech

Nemotron 3.5 streaming, 1120 ms, int8; LILOPOP's own adapter; 15 FLEURS dev
clips per language. JA, ZH and KO are errors in characters, the rest in words.
KO ignores spaces.

| | EN | JA | VI | ZH | KO | ES | FR | DE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Language chosen | 10.3% | 15.2% | 12.8% | 19.4% | 12.8% | 4.0% | 11.5% | 7.6% |
| Auto | 9.5% | 15.3% | 13.3% | 19.2% | 13.0% | 3.5% | 11.5% | 8.6% |

Captions were 0.94–1.00 times the reference length and no clip was empty.
Shown text was never rewritten.

**These scores are optimistic.** The model card lists FLEURS among the training
data. The clips are also clear read-aloud speech.

## Translation

Hy-MT2 1.8B Q4_K_M in llama.cpp b13753. chrF on clean parallel sentences,
higher is better.

| 15 sentences | JA→EN | VI→EN | EN→JA | EN→VI |
| --- | --- | --- | --- | --- |
| OPUS-MT (before) | 47.9 | 50.3 | 30.3 | 45.9 |
| Hy-MT2 (now) | 51.5 | 58.1 | 42.5 | 54.9 |

New pairs, through the shipped worker, 8 sentences each: ES→EN 58.2, DE→EN
69.0, EN→ES 53.0, EN→FR 65.2, EN→DE 55.6, EN→KO 36.5, ZH→VI 41.7, KO→VI 36.8,
VI→JA 28.3. Scores of different target languages are not comparable. These are
small samples; no person fluent in each language has judged the output.

## Live speech to translation

38 s of speech at real speed through the recognizer and the translator
(`real_speech_is_translated_live_without_gaps`). Every source sentence had to
have exactly one translation.

| CPUs | Pairs | Result | Stop |
| --- | --- | --- | --- |
| 4 | VI→JA, JA→EN, FR→JA, DE→VI, Auto(KO)→EN | 5 of 5 pass | 0.0–2.8 s |
| 2 | ZH→EN, Auto(ES)→VI | 2 of 2 pass | 1.0–1.1 s |
| 4, with two busy loops | EN→VI, VI→EN | 2 of 2 pass | 1.2–1.3 s |

These runs translated finished sentences only, so the first translation came
8.5–21 s after the start. Unfinished sentences are now drafted as well. Same
speech, one session at a time on four CPUs, all passing:

| Pair | First translation before | Now |
| --- | --- | --- |
| EN→VI | 8.5 s | 3.0 s |
| VI→JA | 14.3 s | 2.9 s |
| JA→EN | 14.9 s | 4.1 s |
| VI→EN | 15.0 s (busy CPU) | 2.8 s |
| Auto (KO)→EN | 13.0 s | 2.9 s |

After that the translation was refreshed every 1–3 s in most places; the
longest gap was 9.6 s (JA→EN).

With four translation threads instead of two, it
took 31 s instead of 9 s on the busy CPU, so the worker uses two.

## The application

- The extracted Debian package ran GTK → PipeWire system audio → captions and
  translation for VI→EN on a virtual X11 display: exit 0, no dropped audio.
  A development build did the same for Auto→JA.
- Both runs were traced: neither the app, the worker nor the engine opened an
  Internet socket. No process was left afterwards.
- With real mouse clicks on that display: Start (listening after 2.6 s), the
  original lane replaced by Japanese and English changed to French during
  speech, the original shown again, and Stop (5.2 s with two languages). The
  saved history held every sentence and translation, with no gap.
- Peak memory: app 1.15 GB, translation engine 1.31 GB (1.1 GB of it is the
  mapped model file).
- The package is 1.57 GB (1.9 GB installed).

## Not verified

- Real conversations, accents, music, several speakers, microphones.
- A computer with 4 GB of memory or less, or a slow disk. CPU limits above are
  affinity on a fast processor, not old hardware.
- Installation on another computer, and CI.

## Known weaknesses

Numbers are often spelled out; Chinese captions occasionally contain another
script; very quiet audio is misheard (EN error 67% at an extra −20 dB); a
misheard sentence is translated as misheard.
