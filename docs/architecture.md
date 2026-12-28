# Application Architecture

LILOPOP keeps portable application behavior in `lcrt-core` and implements host
technology behind small adapter boundaries.

The V1 data path is:

```text
platform audio adapter -> AudioCapture -> CaptionPipeline -> Transcriber
                                              |
                                         CaptionState
                                              |
                                          CaptionSink -> native UI adapter
```

## Portable core

- `audio`: validated PCM chunks, source metadata, and the bounded capture port.
- `transcription`: incremental/final transcript updates and the replaceable STT
  port.
- `caption`: monotonically revisioned caption state and immutable UI snapshots.
- `ui`: a non-blocking native presentation sink boundary.
- `config`: explicit pipeline limits and shutdown responsiveness settings.
- `pipeline`: lifecycle, error propagation, structured tracing, and guaranteed
  audio-stop attempts.

The core contains no PipeWire, GTK, Wayland, WASAPI, or speech-engine APIs.
CI compile-checks this crate for Ubuntu ARM64 and Windows x64 targets. These
checks prove portable Rust type-checking only: they do not link a distributable
application, exercise platform adapters, or validate runtime behavior.

## Platform adapters

Linux adapters own PipeWire capture, local speech recognition, and
GTK4/libadwaita presentation. The `lcrt-app` binary enumerates sources and owns
only lifecycle orchestration: a controller thread starts a cancellable pipeline
worker while the GTK main thread remains dedicated to presentation. Adapters
translate native failures into actionable typed boundary errors. Windows
adapters can later implement the same ports with WASAPI and a native Windows UI
without changing caption domain logic.

Audio adapters must bound their queues and honor the requested poll timeout.
Transcription work must not run on a UI thread. The GTK sink coalesces partial
captions into replaceable state, retains at most one unobserved final across an
utterance rollover, and keeps lifecycle/error state independent of caption
pressure. It performs no speech inference.

On Stop, the portable pipeline ends PipeWire capture before flushing the final
STT window. This prevents new audio from filling queues during inference while
still allowing the last buffered utterance to become a final caption.

The Linux UI selects overlay placement by compositor capability. When the
Wayland compositor advertises `zwlr_layer_shell_v1` protocol v4 or newer, the
window uses the overlay layer, a bottom anchor, no exclusive zone, and on-demand
keyboard focus. Explicit width and height controls preserve resizing for layer
surfaces, which have no compositor resize handles. Other compositors retain the
same translucent GTK presentation as a normal window and surface that
limitation to the user instead of claiming always-on-top behavior.

## Deferred lifecycle work

The application controller cancels an active pipeline and detaches its worker
when the window closes, so UI closure never waits on native inference. A worker
permanently blocked in model loading or inference cannot be force-terminated
safely; cancellable model loading is a later STT lifecycle milestone.

Also deferred: PipeWire source refresh and capture-error final transcript
flushing.

### Local translation

Offline Translation wraps the selected speech adapter with an independent CPU
worker. Source updates return immediately. Each accepted sentence is translated
in order; one is in flight and at most eight wait. While none waits, the stable
start of the unfinished sentence gets a draft translation at the end of the
lane. The accepted translation replaces it; if the draft already covered the
whole sentence it is accepted as it is. Drafts never reach caption history. Live target changes
use the existing target control and revision numbers to discard results from
before a pause, removal, or resume.

The worker (`scripts/offline-translate.py`, Python standard library only) runs
a pinned llama.cpp `llama-server` with the Hy-MT2 model and talks to it over a
Unix socket in a directory only the user can enter. The app ends the worker
with SIGKILL; the engine is bound to the worker's life by the kernel, so it
ends too, and the next worker removes the leftover socket directory. The
prompt names only the target language, so the spoken language may be unknown.
The Rust adapter bounds a segment to 512 bytes, responses to 8 KiB, start-up to
60 seconds and one translation to 30 seconds. Stop waits up to eight seconds for
the last sentences.

The package contains the worker, the engine and the model, all fetched and
verified at build time. Offline paths never construct an online transcriber,
and vocabulary cloud lookups are disabled while an offline session is active.

### Streaming speech

`lcrt-app::models::speech_model` chooses `lcrt-stt-sherpa` for every language
and Auto. Only a custom Whisper path uses `lcrt-stt-whisper`. The controller
feeds either adapter into the same pipeline and local translation wrapper.

The streaming adapter verifies the pinned model hashes before native loading.
One pipeline thread owns the recognizer and stream, feeds 20 ms increments, and
performs greedy decoding with at most two CPU threads. The spoken language is a
per-stream option; without one the model detects it. Decoding only appends, so
text already shown is reported as stable, endpoints finalize an utterance once,
and Stop flushes the tail. An utterance without a pause is closed after 60 s.

The model decodes about 1.1 s of audio at a time, so the PipeWire queue holds
256 chunks: with the former eight, a busy CPU made it drop speech.

Measurements: [offline language report](OFFLINE_LANGUAGES_ACCEPTANCE.md).
