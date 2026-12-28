//! Local MT runs independently of speech recognition; source captions never
//! wait for it.
//!
//! Accepted speech is sentences the recognizer will not rewrite, and the rest
//! of an utterance once it is final. Each accepted segment is translated in
//! order, one at a time, and appended to the lane, where it never changes.
//!
//! While nothing accepted is waiting, the sentence still being spoken gets a
//! draft translation at the end of the lane, so the viewer need not wait for
//! the sentence to end. Newer drafts and finally the accepted translation
//! replace it.
use std::{
    collections::VecDeque,
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::sync_channel,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use lcrt_core::{
    AcceptedText, AudioChunk, CaptionLane, CaptionStatus, Language, TargetStatus, TargetText,
    Transcriber, TranscriptUpdate, TranscriptionError, TranslationLanes,
};
use lcrt_openai::{
    lanes::{TargetControl, TargetStatusCallback},
    protocol::bounded_tail,
    translation::MAX_LANE_BYTES,
};
use tracing::warn;

pub(crate) const UNSUPPORTED: &str =
    "The translation language is the spoken language. Choose another translation language.";
/// Loading the model from a slow disk takes far longer than one sentence.
const START_TIMEOUT: Duration = Duration::from_secs(60);
const DECODE_TIMEOUT: Duration = Duration::from_secs(30);
/// The longest Stop waits for the last sentences. It ends as soon as they are
/// translated, so only a slow or busy computer needs all of it.
const STOP_WAIT: Duration = Duration::from_secs(8);
/// One request's source text: well inside the worker's 2,048-byte input and
/// 256-token output limits, so no accepted speech is cut off.
const MAX_SEGMENT_BYTES: usize = 512;
/// Accepted segments waiting for the worker before the oldest is skipped.
const MAX_QUEUED_SEGMENTS: usize = 8;
/// The shortest unfinished sentence worth a draft, in characters.
const MIN_DRAFT_CHARS: usize = 4;
/// Marks speech left untranslated.
const GAP: &str = "…";

/// Files of the installed translation bundle.
const BUNDLE: [&str; 3] = ["worker.py", "model.gguf", "engine/llama-server"];

/// Any language translates into any other. An unknown (Auto) source goes with
/// every target.
pub(crate) fn supports(source: Option<Language>, target: Language) -> bool {
    source != Some(target)
}

struct Request {
    id: u64,
    revision: u64,
    targets: Vec<Language>,
    text: String,
}
struct Response {
    id: u64,
    revision: u64,
    targets: Vec<TargetText>,
    /// The targets tried; one without a translation has none.
    requested: Vec<Language>,
    error: Option<String>,
    /// It was abandoned before every target was tried.
    cut_short: bool,
    /// The worker stopped: no later request will be answered.
    fatal: bool,
}
#[derive(Default)]
struct Pending {
    request: Mutex<Option<Request>>,
    changed: Condvar,
    stopped: AtomicBool,
    /// The request whose remaining targets are no longer wanted.
    abandoned: AtomicU64,
}

/// Owns a local child, so cancellation kills native inference as well as
/// retiring Rust work. The pipe reader has a byte cap and a bounded mailbox.
struct Worker {
    pending: Arc<Pending>,
    child: Arc<Mutex<Option<Child>>>,
    results: Arc<Mutex<Option<Response>>>,
    thread: Option<JoinHandle<()>>,
}

struct Process {
    input: std::process::ChildStdin,
    lines: Option<std::sync::mpsc::Receiver<Vec<u8>>>,
    reader: Option<JoinHandle<()>>,
    child: Arc<Mutex<Option<Child>>>,
}
impl Process {
    fn start(
        root: &Path,
        child_slot: &Arc<Mutex<Option<Child>>>,
        pending: &Pending,
    ) -> Result<Self, TranscriptionError> {
        let mut child = Command::new("/usr/bin/python3")
            .args(["-I", "-u"])
            .arg(root.join("worker.py"))
            .arg(root)
            .arg(std::process::id().to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| {
                TranscriptionError::new("Couldn't start local translation. Reinstall LILOPOP.")
            })?;
        let input = child.stdin.take().expect("piped stdin");
        let output = child.stdout.take().expect("piped stdout");
        let mut slot = child_slot.lock().expect("MT child mutex");
        if pending.stopped.load(Ordering::Acquire) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(TranscriptionError::new("Translation cancelled."));
        }
        *slot = Some(child);
        drop(slot);
        let (lines_tx, lines) = sync_channel(1);
        let reader = thread::spawn(move || {
            let mut reader = BufReader::new(output);
            loop {
                let mut line = Vec::new();
                // Read at most one byte beyond the protocol limit, even if a
                // corrupt child never emits a newline.
                match (&mut reader).take(8193).read_until(b'\n', &mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) if line.len() > 8192 => break,
                    Ok(_) => {
                        if lines_tx.send(line).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        let ready = lines
            .recv_timeout(START_TIMEOUT)
            .ok()
            .and_then(|line| serde_json::from_slice::<serde_json::Value>(&line).ok())
            .is_some_and(|message| message["ready"] == true);
        let process = Self {
            input,
            lines: Some(lines),
            reader: Some(reader),
            child: child_slot.clone(),
        };
        if !ready {
            return Err(TranscriptionError::new(
                "Local translation runtime or model is missing or damaged. Reinstall LILOPOP.",
            ));
        }
        Ok(process)
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.lock().expect("MT child mutex").take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.lines.take();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

impl Worker {
    fn start(root: &Path) -> Result<Self, TranscriptionError> {
        let pending = Arc::new(Pending::default());
        let child = Arc::new(Mutex::new(None));
        let mut process = Process::start(root, &child, &pending)?;
        let work = pending.clone();
        let child_slot = child.clone();
        let root = root.to_owned();
        let results = Arc::new(Mutex::new(None));
        let delivered = results.clone();
        let worker = thread::spawn(move || {
            while !work.stopped.load(Ordering::Acquire) {
                let request = {
                    let mut slot = work.request.lock().expect("MT request mutex");
                    while slot.is_none() && !work.stopped.load(Ordering::Acquire) {
                        slot = work.changed.wait(slot).expect("MT request mutex");
                    }
                    slot.take()
                };
                let Some(request) = request else { break };
                let mut response = Response {
                    id: request.id,
                    revision: request.revision,
                    targets: Vec::new(),
                    requested: Vec::new(),
                    error: None,
                    cut_short: false,
                    fatal: false,
                };
                for target in request.targets {
                    if work.stopped.load(Ordering::Acquire)
                        || work.abandoned.load(Ordering::Acquire) == request.id
                    {
                        response.cut_short = true;
                        break;
                    }
                    response.requested.push(target);
                    let message =
                        serde_json::json!({"target": target.code(), "text": request.text});
                    let result = (|| {
                        writeln!(process.input, "{message}")
                            .and_then(|()| process.input.flush())
                            .map_err(|_| "Local translation worker stopped.")?;
                        let line = process
                            .lines
                            .as_ref()
                            .expect("MT reader")
                            .recv_timeout(DECODE_TIMEOUT)
                            .map_err(|_| "Local translation timed out. Stop and start again.")?;
                        let value: serde_json::Value = serde_json::from_slice(&line)
                            .map_err(|_| "Invalid local translation response.")?;
                        value["text"]
                            .as_str()
                            .map(str::to_owned)
                            .ok_or("Local translation failed. Stop and start again.")
                    })();
                    match result {
                        Ok(text) if !text.trim().is_empty() => response.targets.push(TargetText {
                            language: target,
                            text,
                        }),
                        Ok(_) => {}
                        Err(error) => {
                            response.error = Some(error.to_owned());
                            break;
                        }
                    }
                }
                let failed = response.error.is_some();
                // Never block Stop behind a full result mailbox.
                *delivered.lock().expect("MT result mutex") = Some(response);
                if failed {
                    // Work that follows a failure means the session goes on:
                    // the failure was a draft's, or its targets had changed.
                    let (next_id, next_revision) = {
                        let mut slot = work.request.lock().expect("MT request mutex");
                        while slot.is_none() && !work.stopped.load(Ordering::Acquire) {
                            slot = work.changed.wait(slot).expect("MT request mutex");
                        }
                        match slot.as_ref() {
                            Some(next) if !work.stopped.load(Ordering::Acquire) => {
                                (next.id, next.revision)
                            }
                            _ => break,
                        }
                    };
                    // The failed decode may have broken the pipe. Recreate it
                    // on this worker thread, never on the source caption path.
                    drop(process);
                    match Process::start(&root, &child_slot, &work) {
                        Ok(replacement) => process = replacement,
                        Err(error) => {
                            // Answer the request the adapter is waiting for.
                            *delivered.lock().expect("MT result mutex") = Some(Response {
                                id: next_id,
                                revision: next_revision,
                                targets: Vec::new(),
                                requested: Vec::new(),
                                error: Some(error.to_string()),
                                cut_short: false,
                                fatal: true,
                            });
                            return;
                        }
                    }
                }
            }
        });
        Ok(Self {
            pending,
            child,
            results,
            thread: Some(worker),
        })
    }

    fn submit(&self, request: Request) {
        *self.pending.request.lock().expect("MT request mutex") = Some(request);
        self.pending.changed.notify_one();
    }

    /// Skips the targets of request `id` that have not been started.
    fn abandon(&self, id: u64) {
        self.pending.abandoned.store(id, Ordering::Release);
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        let mut slot = self.pending.request.lock().expect("MT request mutex");
        self.pending.stopped.store(true, Ordering::Release);
        slot.take();
        drop(slot);
        self.pending.changed.notify_one();
        if let Ok(mut child) = self.child.lock()
            && let Some(child) = child.as_mut()
        {
            let _ = child.kill();
        }
        if let Some(worker) = self.thread.take() {
            let _ = worker.join();
        }
    }
}

/// Accepted source speech waiting for translation. The recognizer no longer
/// rewrites it, so it is translated once and its translation only appended.
struct Segment {
    /// The accepted source segment this translates.
    id: u64,
    text: String,
    /// Older accepted speech was skipped because translation fell behind.
    after_gap: bool,
}

/// What the worker is translating.
enum Work {
    Accepted(Segment),
    /// The sentence still being spoken, as far as it is known.
    Draft(String),
}

/// The translation of an unfinished sentence.
struct Draft {
    text: String,
    languages: Vec<Language>,
    targets: Vec<TargetText>,
}

pub(crate) struct LocalTranslation {
    speech: Box<dyn Transcriber>,
    /// The spoken language, or `None` when the recognizer detects it.
    source: Option<Language>,
    control: TargetControl,
    status: TargetStatusCallback,
    worker: Option<Worker>,
    original: String,
    /// Each target's accepted translation. It is only ever appended to, so
    /// a finished sentence is never rewritten by a newer hypothesis.
    targets: Vec<TargetText>,
    revision: u64,
    /// Bytes of the current utterance accepted for translation: sentences of
    /// the recognizer's stable prefix, then the rest once the utterance is final.
    /// The replaceable hypothesis is shown as source captions only.
    accepted: usize,
    /// The text of the latest accepted segment, to find `accepted` again
    /// after the recognizer trims the front of a very long utterance.
    anchor: String,
    /// Accepted segments in speech order. Never replaced, only bounded.
    queue: VecDeque<Segment>,
    /// The one text being decoded, with its request id.
    in_flight: Option<(u64, Work)>,
    /// Stable speech after `accepted`: the start of an unfinished sentence.
    unfinished: String,
    draft: Option<Draft>,
    /// A draft failed: none are made until a sentence is translated again.
    drafts_failed: bool,
    submitted: u64,
    /// Accepted source segments and their translations, not yet taken.
    accepted_texts: Vec<AcceptedText>,
    segments: u64,
    /// Source speech was skipped since the last accepted segment.
    source_gap: bool,
}

impl LocalTranslation {
    pub(crate) fn new(
        speech: Box<dyn Transcriber>,
        source: Option<Language>,
        control: TargetControl,
        root: &Path,
        status: TargetStatusCallback,
    ) -> Result<Self, TranscriptionError> {
        let targets = control
            .targets()
            .ok_or_else(|| TranscriptionError::new("Translation controls unavailable."))?;
        if targets.iter().any(|target| !supports(source, target)) {
            return Err(TranscriptionError::new(UNSUPPORTED));
        }
        if BUNDLE.iter().any(|file| !root.join(file).is_file()) {
            return Err(TranscriptionError::new(
                "LILOPOP's offline translation model is missing. Reinstall LILOPOP.",
            ));
        }
        let worker = Worker::start(root)?;
        for target in targets.iter() {
            status(target, TargetStatus::Active);
        }
        Ok(Self {
            speech,
            source,
            control,
            status,
            worker: Some(worker),
            original: String::new(),
            targets: Vec::new(),
            revision: 0,
            accepted: 0,
            anchor: String::new(),
            queue: VecDeque::new(),
            in_flight: None,
            unfinished: String::new(),
            draft: None,
            drafts_failed: false,
            submitted: 0,
            accepted_texts: Vec::new(),
            segments: 0,
            source_gap: false,
        })
    }

    fn reconcile(&mut self) -> Vec<Language> {
        let Some((revision, targets, stopped)) = self.control.snapshot() else {
            return Vec::new();
        };
        if revision != self.revision {
            self.revision = revision;
            // Lanes that stay keep their draft until the next one.
            self.drop_drafts(|language| !targets.contains(language) || stopped.contains(&language));
            self.targets.retain(|text| targets.contains(text.language));
            // A paused lane's speech goes untranslated: say so where it stops.
            let paused: Vec<_> = self
                .targets
                .iter()
                .filter(|lane| stopped.contains(&lane.language) && !lane.text.is_empty())
                .map(|lane| lane.language)
                .collect();
            self.mark_missing(&paused);
            for target in targets.iter() {
                (self.status)(
                    target,
                    if stopped.contains(&target) {
                        TargetStatus::Paused
                    } else {
                        TargetStatus::Active
                    },
                );
            }
        }
        targets
            .iter()
            .filter(|target| !stopped.contains(target) && supports(self.source, *target))
            .collect()
    }

    /// Publishes the in-flight translation, at most once.
    fn collect(&mut self) -> Result<bool, TranscriptionError> {
        let Some(worker) = &self.worker else {
            return Ok(false);
        };
        // Asked before looking for its answer, which it may give last.
        let ended = worker.thread.as_ref().is_none_or(JoinHandle::is_finished);
        let response = worker.results.lock().expect("MT result mutex").take();
        let Some(response) = response else {
            if ended && self.in_flight.is_some() {
                return Err(TranscriptionError::new(
                    "Local translation stopped unexpectedly. Stop and start again.",
                ));
            }
            return Ok(false);
        };
        // A result for no outstanding request, such as a duplicate.
        let Some((_, work)) = self.in_flight.take_if(|(id, _)| *id == response.id) else {
            return Ok(false);
        };
        if response.revision < self.revision && !response.fatal {
            // The targets changed during the decode: translate the segment
            // again for the current targets instead of losing it.
            if let Work::Accepted(segment) = work {
                self.queue.push_front(segment);
            }
            return Ok(false);
        }
        if let Some(error) = response.error {
            if matches!(work, Work::Draft(_)) && !response.fatal {
                // Only a preview is lost; the finished sentence is still
                // translated, by a worker that starts afresh.
                warn!("Offline translation could not draft an unfinished sentence");
                self.drafts_failed = true;
                return Ok(false);
            }
            return Err(TranscriptionError::new(error));
        }
        if response.cut_short {
            // The last whole draft stays until the finished sentence arrives.
            return Ok(false);
        }
        let changed = !response.targets.is_empty();
        match work {
            Work::Accepted(segment) => {
                self.drafts_failed = false;
                self.publish_segment(&segment, response.targets);
            }
            Work::Draft(text) => {
                self.draft = Some(Draft {
                    text,
                    languages: response.requested,
                    targets: response.targets,
                });
            }
        }
        Ok(changed)
    }

    /// Appends an accepted segment's translations, in place of any draft.
    fn publish_segment(&mut self, segment: &Segment, translations: Vec<TargetText>) {
        self.draft = None;
        for translated in translations {
            if segment.after_gap {
                self.publish(translated.language, GAP);
            }
            self.publish(translated.language, &translated.text);
            if !translated.text.trim().is_empty() {
                self.accepted_texts.push(AcceptedText {
                    segment: segment.id,
                    lane: CaptionLane::Target(translated.language),
                    text: translated.text.trim().to_owned(),
                    after_gap: false,
                });
            }
        }
    }

    fn publish(&mut self, language: Language, text: &str) {
        let index = self
            .targets
            .iter()
            .position(|lane| lane.language == language)
            .unwrap_or_else(|| {
                self.targets.push(TargetText {
                    language,
                    text: String::new(),
                });
                self.targets.len() - 1
            });
        append(&mut self.targets[index].text, language, text);
    }

    fn drop_drafts(&mut self, dropped: impl Fn(Language) -> bool) {
        if let Some(draft) = &mut self.draft {
            draft.targets.retain(|text| !dropped(text.language));
            // Without its text a language is no longer covered by the draft.
            draft.languages.retain(|language| !dropped(*language));
        }
    }

    /// Ends each lane with a gap marker, once, instead of leaving a
    /// translation that looks complete when speech went untranslated.
    fn mark_missing(&mut self, languages: &[Language]) {
        self.drop_drafts(|language| languages.contains(&language));
        for &language in languages {
            let marked = self
                .targets
                .iter()
                .any(|lane| lane.language == language && lane.text.ends_with(GAP));
            if !marked {
                self.publish(language, GAP);
            }
        }
    }

    fn update(&self, status: CaptionStatus) -> Vec<TranscriptUpdate> {
        let targets = self
            .control
            .targets()
            .map(|targets| {
                targets
                    .iter()
                    .map(|language| {
                        let find = |texts: &[TargetText]| {
                            texts.iter().find(|text| text.language == language).cloned()
                        };
                        let mut lane = find(&self.targets).unwrap_or(TargetText {
                            language,
                            text: String::new(),
                        });
                        if let Some(draft) =
                            self.draft.as_ref().and_then(|draft| find(&draft.targets))
                        {
                            append(&mut lane.text, language, &draft.text);
                        }
                        lane
                    })
                    .collect()
            })
            .unwrap_or_default();
        TranscriptUpdate::lanes(
            TranslationLanes {
                original: self.original.clone(),
                targets,
            },
            status,
        )
        .ok()
        .into_iter()
        .collect()
    }

    fn consume(
        &mut self,
        updates: Vec<TranscriptUpdate>,
        active: &[Language],
    ) -> Vec<TranscriptUpdate> {
        let mut result = Vec::new();
        for update in updates {
            self.original = update.text().to_owned();
            self.accept(&update, active);
            // The source lane is returned immediately, before translation.
            result.extend(self.update(CaptionStatus::Partial));
        }
        result
    }

    /// Queues the newly accepted part of `update`: the complete sentences of
    /// its stable prefix, or everything left once the utterance is final.
    fn accept(&mut self, update: &TranscriptUpdate, active: &[Language]) {
        let text = update.text();
        let closed = update.status() == CaptionStatus::Final;
        // Dispatching an accepted segment below must not draft old speech.
        self.unfinished.clear();
        let end = if closed {
            text.len()
        } else {
            update.stable_text().len()
        };
        if !text
            .get(..self.accepted)
            .is_some_and(|accepted| accepted.ends_with(&self.anchor))
        {
            // The recognizer trimmed the front of a very long utterance, which only
            // moves accepted text towards the start.
            let mut limit = self.accepted.min(end);
            while !text.is_char_boundary(limit) {
                limit -= 1;
            }
            match text[..limit].rfind(&self.anchor) {
                Some(start) => self.accepted = start + self.anchor.len(),
                None => {
                    // Skip what is pending, visibly, and continue from here.
                    warn!("Offline translation lost its place in a long utterance");
                    self.source_gap = true;
                    self.accepted = end;
                    self.anchor.clear();
                    self.mark_missing(active);
                }
            }
        }
        while let Some(cut) = segment_end(text, self.accepted, end, closed) {
            let segment = &text[self.accepted..cut];
            if !segment.trim().is_empty() {
                // Source speech is kept even while every target is paused.
                // The recognizer marks the cut-off start of an overlong utterance.
                let (saved, cut) = match segment.trim().strip_prefix("… ") {
                    Some(rest) => (rest, true),
                    None => (segment.trim(), false),
                };
                self.segments += 1;
                self.accepted_texts.push(AcceptedText {
                    segment: self.segments,
                    lane: CaptionLane::Source,
                    text: saved.to_owned(),
                    after_gap: std::mem::take(&mut self.source_gap) || cut,
                });
                if !active.is_empty() {
                    self.enqueue(self.segments, segment.trim(), active);
                }
            }
            self.anchor = segment.to_owned();
            self.accepted = cut;
        }
        if closed {
            self.accepted = 0;
            self.anchor.clear();
        } else if let Some(rest) = text.get(self.accepted..end) {
            self.unfinished.push_str(rest.trim());
        }
    }

    fn enqueue(&mut self, id: u64, text: &str, active: &[Language]) {
        self.queue.push_back(Segment {
            id,
            text: text.to_owned(),
            after_gap: false,
        });
        // An idle worker takes it at once, so only real backlog counts.
        self.dispatch(active);
        if self.queue.len() > MAX_QUEUED_SEGMENTS {
            // Bounded overload: skip the oldest waiting speech and mark the
            // gap, rather than fall ever further behind the speaker.
            self.queue.pop_front();
            if let Some(next) = self.queue.front_mut() {
                next.after_gap = true;
            }
            warn!("Offline translation fell behind; skipped a sentence");
        }
    }

    /// Sends the oldest accepted segment once the worker is free, or else the
    /// unfinished sentence. Returns whether the translations changed, because
    /// a segment whose draft is complete needs no second decode.
    fn dispatch(&mut self, active: &[Language]) -> bool {
        let Some(worker) = self.worker.as_ref().filter(|_| !active.is_empty()) else {
            return false;
        };
        if let Some((id, work)) = &self.in_flight {
            // A finished sentence should not wait for the rest of a draft
            // that it has outgrown.
            if let (Work::Draft(draft), Some(next)) = (work, self.queue.front())
                && draft != next.text.trim()
            {
                worker.abandon(*id);
            }
            return false;
        }
        let mut changed = false;
        while let Some(segment) = self.queue.pop_front() {
            match self
                .draft
                .take_if(|draft| draft.text == segment.text.trim() && draft.languages == active)
            {
                Some(draft) => {
                    self.publish_segment(&segment, draft.targets);
                    changed = true;
                }
                None => {
                    let text = segment.text.clone();
                    self.submit(active, text, Work::Accepted(segment));
                    return changed;
                }
            }
        }
        let drafted = self
            .draft
            .as_ref()
            .is_some_and(|draft| draft.text == self.unfinished && draft.languages == active);
        if self.unfinished.chars().count() >= MIN_DRAFT_CHARS && !drafted && !self.drafts_failed {
            let text = self.unfinished.clone();
            self.submit(active, text.clone(), Work::Draft(text));
        }
        changed
    }

    fn submit(&mut self, active: &[Language], text: String, work: Work) {
        let Some(worker) = &self.worker else { return };
        self.submitted += 1;
        worker.submit(Request {
            id: self.submitted,
            revision: self.revision,
            targets: active.to_vec(),
            text,
        });
        self.in_flight = Some((self.submitted, work));
    }

    fn idle(&self, active: &[Language]) -> bool {
        // A draft alone is not worth waiting for: no sentence depends on it.
        active.is_empty()
            || (self.queue.is_empty() && !matches!(self.in_flight, Some((_, Work::Accepted(_)))))
    }
}

/// Adds `text` to a lane, keeping the lane's newest part.
fn append(lane: &mut String, language: Language, text: &str) {
    // Japanese and Chinese sentences follow each other without a space.
    if !lane.is_empty() && !matches!(language, Language::Japanese | Language::Chinese) {
        lane.push(' ');
    }
    lane.push_str(text.trim());
    if lane.len() > MAX_LANE_BYTES {
        *lane = bounded_tail(lane, MAX_LANE_BYTES).to_owned();
    }
}

/// Sentence ends that need no following space.
const FULL_STOPS: [char; 3] = ['。', '！', '？'];
/// Sentence ends that count only before a space, so "3.5" stays whole.
const SPACED_STOPS: [char; 4] = ['.', '!', '?', '…'];
/// Closing quotes and brackets: a sentence end before one is quoted speech.
const CLOSERS: [char; 7] = ['」', '』', '）', ')', '"', '”', '’'];
/// Where a sentence too long for one request may be split.
const CLAUSE_MARKS: [char; 7] = ['、', '，', ',', '；', ';', '：', ':'];

/// The end of the first segment of `text[start..end]`: a complete sentence,
/// a piece of a sentence too long for one request, or, once the utterance
/// is `closed`, whatever is left.
///
/// Punctuation is evidence of a boundary only inside text that is already
/// stable or final; it never makes a replaceable hypothesis translatable.
fn segment_end(text: &str, start: usize, end: usize, closed: bool) -> Option<usize> {
    let span = text.get(start..end)?;
    if span.trim().is_empty() {
        return None;
    }
    let mut split = None;
    for (index, mark) in span.char_indices() {
        let after = index + mark.len_utf8();
        if after > MAX_SEGMENT_BYTES {
            break;
        }
        let next = text[start + after..].chars().next();
        if (FULL_STOPS.contains(&mark) && !next.is_some_and(|next| CLOSERS.contains(&next)))
            || (SPACED_STOPS.contains(&mark)
                && next.map_or(closed, char::is_whitespace)
                && !(mark == '.' && abbreviation(&span[..index])))
        {
            return Some(start + after);
        }
        if CLAUSE_MARKS.contains(&mark) || mark.is_whitespace() {
            split = Some(start + after);
        }
    }
    if span.len() <= MAX_SEGMENT_BYTES {
        return closed.then_some(end);
    }
    Some(split.unwrap_or_else(|| {
        let mut limit = start + MAX_SEGMENT_BYTES;
        while !text.is_char_boundary(limit) {
            limit -= 1;
        }
        limit
    }))
}

/// Whether the word before a full stop at the end of `text` is likely an
/// abbreviation, initial or list number ("Dr.", "J.", "TP.", "e.g.", "1.").
/// Missing a sentence end only delays it; a false one translates half a
/// sentence, so short capitalized words such as "John." also wait.
fn abbreviation(text: &str) -> bool {
    let word = text.rsplit(char::is_whitespace).next().unwrap_or_default();
    (word.chars().count() <= 4 && word.chars().next().is_some_and(char::is_uppercase))
        || word.contains('.')
        || word.chars().all(|character| character.is_ascii_digit())
}

impl Transcriber for LocalTranslation {
    fn push_audio(
        &mut self,
        chunk: AudioChunk,
    ) -> Result<Vec<TranscriptUpdate>, TranscriptionError> {
        let active = self.reconcile();
        let translated = self.collect()?;
        let updates = self.speech.push_audio(chunk)?;
        // The recognizer's own accepted utterances are superseded by the sentence
        // segments accepted here; drop them so they don't accumulate.
        self.speech.take_accepted();
        let mut result = self.consume(updates, &active);
        // The updates above already show what was collected.
        if self.dispatch(&active) || (translated && result.is_empty()) {
            result.extend(self.update(CaptionStatus::Partial));
        }
        Ok(result)
    }
    fn finish(&mut self) -> Result<Vec<TranscriptUpdate>, TranscriptionError> {
        let active = self.reconcile();
        let updates = self.speech.finish()?;
        self.speech.take_accepted();
        let mut result = self.consume(updates, &active);
        let deadline = Instant::now() + STOP_WAIT;
        loop {
            match self.collect() {
                Ok(true) => result.extend(self.update(CaptionStatus::Partial)),
                Ok(false) => {}
                // The source captions are complete; still deliver them.
                Err(_) => {
                    warn!("Offline translation failed while stopping");
                    self.mark_missing(&active);
                    break;
                }
            }
            self.dispatch(&active);
            if self.idle(&active) {
                break;
            }
            if Instant::now() >= deadline {
                self.mark_missing(&active);
                break;
            }
            // A bounded final drain; normal caption delivery never waits.
            thread::park_timeout(Duration::from_millis(10));
        }
        self.worker.take();
        result.extend(self.update(CaptionStatus::Final));
        Ok(result)
    }

    fn take_accepted(&mut self) -> Vec<AcceptedText> {
        std::mem::take(&mut self.accepted_texts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Speech;
    impl Transcriber for Speech {
        fn push_audio(
            &mut self,
            _: AudioChunk,
        ) -> Result<Vec<TranscriptUpdate>, TranscriptionError> {
            Ok(vec![TranscriptUpdate::finalized("source speech").unwrap()])
        }
        fn finish(&mut self) -> Result<Vec<TranscriptUpdate>, TranscriptionError> {
            Ok(Vec::new())
        }
    }
    fn fixture(name: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("lilopop-mt-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("engine")).unwrap();
        for file in BUNDLE {
            std::fs::write(root.join(file), "fixture").unwrap();
        }
        // Ready, then block indefinitely in local inference. Drop must kill it.
        std::fs::write(root.join("worker.py"), "import sys\nprint('{\"ready\":true}', flush=True)\nsys.stdin.readline()\nsys.stdin.readline()\n").unwrap();
        root
    }
    #[test]
    fn stalled_mt_never_blocks_source_and_drop_kills_the_child() {
        use lcrt_core::TranslationTargets;
        let root = fixture("stalled");
        let control = TargetControl::new(TranslationTargets::resolve(
            Some(Language::English),
            None,
            Some(Language::Japanese),
        ));
        let mut adapter = LocalTranslation::new(
            Box::new(Speech),
            Some(Language::Japanese),
            control.clone(),
            &root,
            Arc::new(|_, _| {}),
        )
        .unwrap();
        let started = Instant::now();
        let chunk = AudioChunk::new(vec![0.0; 320], 16000, 1).unwrap();
        for _ in 0..3 {
            let updates = adapter.push_audio(chunk.clone()).unwrap();
            assert_eq!(
                updates[0].translation_lanes().unwrap().original,
                "source speech"
            );
        }
        assert!(adapter.in_flight.is_some());
        assert!(started.elapsed() < Duration::from_secs(1));
        let process = adapter.worker.as_ref().unwrap().child.clone();
        let began = Instant::now();
        drop(adapter);
        assert!(began.elapsed() < Duration::from_secs(1));
        assert!(process.lock().unwrap().is_none());
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn an_empty_hypothesis_keeps_the_worker_ready_for_more_speech() {
        let root = fixture("empty");
        std::fs::write(root.join("worker.py"), "import sys\nprint('{\"ready\":true}', flush=True)\nfor i,line in enumerate(sys.stdin):\n print('{\"text\":\"\"}' if i == 0 else '{\"text\":\"Hello\"}', flush=True)\n").unwrap();
        let worker = Worker::start(&root).unwrap();
        for expected in ["", "Hello"] {
            worker.submit(Request {
                id: 1,
                revision: 0,
                targets: vec![Language::English],
                text: "speech".into(),
            });
            let deadline = Instant::now() + Duration::from_secs(2);
            let response = loop {
                if let Some(response) = worker.results.lock().unwrap().take() {
                    break response;
                }
                assert!(Instant::now() < deadline, "worker did not respond");
                thread::yield_now();
            };
            assert!(response.error.is_none());
            if expected.is_empty() {
                assert!(response.targets.is_empty());
            } else {
                assert_eq!(response.targets[0].text, expected);
            }
        }
        drop(worker);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn pause_and_resume_discard_a_previous_revision_result() {
        use lcrt_core::{TargetChange, TranslationTargets};
        let root = fixture("revision");
        let control = TargetControl::new(TranslationTargets::resolve(
            Some(Language::English),
            None,
            Some(Language::Japanese),
        ));
        let mut adapter = LocalTranslation::new(
            Box::new(Speech),
            Some(Language::Japanese),
            control.clone(),
            &root,
            Arc::new(|_, _| {}),
        )
        .unwrap();
        assert!(control.apply(TargetChange::Pause(Language::English)));
        assert!(adapter.reconcile().is_empty());
        adapter.in_flight = Some((1, Work::Accepted(segment("spoken before the pause"))));
        *adapter.worker.as_ref().unwrap().results.lock().unwrap() = Some(Response {
            id: 1,
            revision: 0,
            targets: vec![TargetText {
                language: Language::English,
                text: "stale".into(),
            }],
            requested: vec![Language::English],
            error: None,
            cut_short: false,
            fatal: false,
        });
        assert!(!adapter.collect().unwrap());
        assert!(adapter.targets.is_empty());
        // Accepted speech is translated again, never lost or misfiled.
        assert_eq!(adapter.queue[0].text, "spoken before the pause");
        assert!(control.apply(TargetChange::Resume(Language::English)));
        assert_eq!(adapter.reconcile(), [Language::English]);
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn a_superseded_worker_failure_restarts_only_the_local_worker() {
        use lcrt_core::{TargetChange, TranslationTargets};
        let root = fixture("worker-recovery");
        std::fs::write(
            root.join("worker.py"),
            r#"import sys,json,time
from pathlib import Path
root=Path(sys.argv[1])
print('{"ready":true}',flush=True)
for line in sys.stdin:
 if not (root/'entered').exists():
  (root/'entered').touch()
  while not (root/'release').exists(): time.sleep(.001)
  print('{"error":"obsolete failure"}',flush=True)
 else: print('{"text":"recovered"}',flush=True)
"#,
        )
        .unwrap();
        let control = TargetControl::new(TranslationTargets::resolve(
            Some(Language::English),
            None,
            Some(Language::Japanese),
        ));
        let worker = Worker::start(&root).unwrap();
        worker.submit(Request {
            id: 1,
            revision: 0,
            targets: vec![Language::English],
            text: "partial".into(),
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !root.join("entered").exists() {
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        control.apply(TargetChange::Pause(Language::English));
        control.apply(TargetChange::Resume(Language::English));
        let revision = control.snapshot().unwrap().0;
        worker.submit(Request {
            id: 2,
            revision,
            targets: vec![Language::English],
            text: "new speech".into(),
        });
        std::fs::write(root.join("release"), "").unwrap();
        loop {
            if let Some(response) = worker.results.lock().unwrap().take()
                && response.revision == revision
            {
                assert!(response.error.is_none());
                assert_eq!(response.targets[0].text, "recovered");
                break;
            }
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        drop(worker);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn obsolete_failure_does_not_end_source_captions() {
        use lcrt_core::{TargetChange, TranslationTargets};
        let root = fixture("obsolete-error");
        let control = TargetControl::new(TranslationTargets::resolve(
            Some(Language::English),
            None,
            Some(Language::Japanese),
        ));
        let mut adapter = LocalTranslation::new(
            Box::new(Speech),
            Some(Language::Japanese),
            control.clone(),
            &root,
            Arc::new(|_, _| {}),
        )
        .unwrap();
        control.apply(TargetChange::Pause(Language::English));
        adapter.reconcile();
        adapter.in_flight = Some((1, Work::Accepted(segment("source speech"))));
        *adapter.worker.as_ref().unwrap().results.lock().unwrap() = Some(Response {
            id: 1,
            revision: 0,
            targets: Vec::new(),
            requested: vec![Language::English],
            error: Some("obsolete failure".into()),
            cut_short: false,
            fatal: false,
        });
        assert!(!adapter.collect().unwrap());
        assert_eq!(
            adapter
                .push_audio(AudioChunk::new(vec![0.0; 320], 16000, 1).unwrap())
                .unwrap()[0]
                .translation_lanes()
                .unwrap()
                .original,
            "source speech"
        );
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_crashed_translation_worker_ends_the_session_with_an_error() {
        let root = fixture("crashed");
        let mut adapter = LocalTranslation::new(
            Box::new(Speech),
            Some(Language::Japanese),
            english_control(),
            &root,
            Arc::new(|_, _| {}),
        )
        .unwrap();
        let worker = adapter.worker.as_mut().unwrap();
        // End the real thread, and leave one that is over without an answer.
        worker.pending.stopped.store(true, Ordering::Release);
        worker.pending.changed.notify_one();
        worker.thread.take().unwrap().join().unwrap();
        let crashed = thread::spawn(|| {});
        while !crashed.is_finished() {
            thread::yield_now();
        }
        worker.thread = Some(crashed);
        assert!(!adapter.collect().unwrap(), "nothing was asked of it yet");
        adapter.in_flight = Some((1, Work::Accepted(segment("source speech"))));
        let error = adapter.collect().unwrap_err();
        assert!(
            error.to_string().contains("stopped unexpectedly"),
            "{error}"
        );
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    /// Recognizer stand-in: one scripted batch of updates per speech chunk;
    /// silent chunks only poll for translation results.
    struct Script {
        steps: std::collections::VecDeque<Vec<TranscriptUpdate>>,
        last: Vec<TranscriptUpdate>,
    }
    impl Transcriber for Script {
        fn push_audio(
            &mut self,
            chunk: AudioChunk,
        ) -> Result<Vec<TranscriptUpdate>, TranscriptionError> {
            if chunk.samples()[0] == 0.0 {
                return Ok(Vec::new());
            }
            Ok(self.steps.pop_front().unwrap_or_default())
        }
        fn finish(&mut self) -> Result<Vec<TranscriptUpdate>, TranscriptionError> {
            Ok(std::mem::take(&mut self.last))
        }
    }
    fn partial(stable: &str, tail: &str) -> Vec<TranscriptUpdate> {
        vec![TranscriptUpdate::incremental(stable, tail).unwrap()]
    }
    fn finalized(text: &str) -> Vec<TranscriptUpdate> {
        vec![TranscriptUpdate::finalized(text).unwrap()]
    }
    /// Deterministic MT: `[text]`. Retranslating a longer hypothesis is
    /// therefore always a visible rewrite, never an extension. Decode `n`
    /// creates `entered{n}` and waits while `hold{n}` exists.
    fn echo_root(name: &str) -> std::path::PathBuf {
        let root = fixture(name);
        std::fs::write(
            root.join("worker.py"),
            r#"import sys,json,time
from pathlib import Path
root=Path(sys.argv[1])
print('{"ready":true}',flush=True)
for line in sys.stdin:
 count=len(list(root.glob('entered*')))+1
 (root/f'entered{count}').touch()
 while (root/f'hold{count}').exists(): time.sleep(.001)
 print(json.dumps({'text':'['+json.loads(line)['text']+']'},ensure_ascii=False),flush=True)
"#,
        )
        .unwrap();
        root
    }
    /// Waits until the echo worker is translating, not only asked to.
    fn wait_for_first_decode(root: &Path) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !root.join("entered1").exists() {
            assert!(Instant::now() < deadline, "translation did not start");
            thread::sleep(Duration::from_millis(1));
        }
    }
    fn chunk() -> AudioChunk {
        AudioChunk::new(vec![0.0; 320], 16000, 1).unwrap()
    }
    fn speech() -> AudioChunk {
        AudioChunk::new(vec![0.5; 320], 16000, 1).unwrap()
    }
    fn english_control() -> TargetControl {
        TargetControl::new(lcrt_core::TranslationTargets::resolve(
            Some(Language::English),
            None,
            Some(Language::Japanese),
        ))
    }
    fn adapter(root: &Path, script: Script, control: TargetControl) -> LocalTranslation {
        speaking(Some(Language::Japanese), root, script, control)
    }
    fn speaking(
        source: Option<Language>,
        root: &Path,
        script: Script,
        control: TargetControl,
    ) -> LocalTranslation {
        LocalTranslation::new(Box::new(script), source, control, root, Arc::new(|_, _| {})).unwrap()
    }
    /// The English lane of every update, in delivery order.
    fn english(updates: &[TranscriptUpdate], seen: &mut Vec<String>) {
        lane(updates, Language::English, seen);
    }
    /// The changes of one target lane, in delivery order.
    fn lane(updates: &[TranscriptUpdate], language: Language, seen: &mut Vec<String>) {
        for update in updates {
            let text = update
                .translation_lanes()
                .and_then(|lanes| lanes.target(language))
                .unwrap_or_default();
            if seen.last().is_none_or(|last| last != text) {
                seen.push(text.to_owned());
            }
        }
    }
    fn idle(adapter: &LocalTranslation) -> bool {
        adapter.in_flight.is_none() && adapter.queue.is_empty()
    }
    fn segment(text: &str) -> Segment {
        Segment {
            id: 0,
            text: text.into(),
            after_gap: false,
        }
    }
    /// Pushes audio until every submitted request has been delivered.
    fn settle(adapter: &mut LocalTranslation, seen: &mut Vec<String>) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            english(&adapter.push_audio(chunk()).unwrap(), seen);
            if idle(adapter) {
                return;
            }
            assert!(Instant::now() < deadline, "translation did not settle");
            thread::park_timeout(Duration::from_millis(1));
        }
    }
    /// Visible changes that replace shown text instead of extending it.
    fn rewrites(seen: &[String]) -> usize {
        seen.windows(2)
            .filter(|pair| !pair[1].starts_with(pair[0].as_str()))
            .count()
    }

    #[test]
    fn changing_partials_never_rewrite_a_shown_translation() {
        let root = echo_root("flicker");
        let script = Script {
            steps: [
                partial("", "今日は"),
                partial("", "今日は雨が"),
                partial("", "今日は雨が降らない"),
                partial("", "今日は雨が降らないと思っていた"),
                finalized("今日は雨が降らないと思っていたけど、降りました。"),
            ]
            .into(),
            last: Vec::new(),
        };
        let mut adapter = adapter(&root, script, english_control());
        let mut seen = vec![String::new()];
        for _ in 0..5 {
            english(&adapter.push_audio(speech()).unwrap(), &mut seen);
            settle(&mut adapter, &mut seen);
        }
        assert_eq!(rewrites(&seen), 0, "visible translations: {seen:?}");
        assert_eq!(
            seen.last().unwrap(),
            "[今日は雨が降らないと思っていたけど、降りました。]"
        );
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_late_result_for_a_superseded_hypothesis_is_never_shown() {
        let root = echo_root("late");
        for hold in ["hold1", "hold2"] {
            std::fs::write(root.join(hold), "").unwrap();
        }
        let script = Script {
            steps: [
                partial("", "明日は"),
                partial("", "明日は晴れ"),
                partial("", "明日は晴れでしょう"),
                finalized("明日は晴れでしょう。"),
            ]
            .into(),
            last: Vec::new(),
        };
        let mut adapter = adapter(&root, script, english_control());
        let mut seen = vec![String::new()];
        // Polls until decode `n` has started or nothing is outstanding.
        let wait = |adapter: &mut LocalTranslation, seen: &mut Vec<String>, n: u32| {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !root.join(format!("entered{n}")).exists() && !idle(adapter) {
                assert!(Instant::now() < deadline, "decode {n} never started");
                english(&adapter.push_audio(chunk()).unwrap(), seen);
                thread::park_timeout(Duration::from_millis(1));
            }
            english(&adapter.push_audio(chunk()).unwrap(), seen);
        };
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        wait(&mut adapter, &mut seen, 1);
        // Newer hypotheses and the final arrive while decode 1 is held.
        for _ in 0..3 {
            english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        }
        std::fs::remove_file(root.join("hold1")).unwrap();
        wait(&mut adapter, &mut seen, 2);
        std::fs::remove_file(root.join("hold2")).unwrap();
        settle(&mut adapter, &mut seen);
        assert_eq!(seen, ["", "[明日は晴れでしょう。]"]);
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn continuous_speech_is_translated_sentence_by_sentence_before_it_ends() {
        let root = echo_root("continuous");
        let script = Script {
            steps: [
                partial("", "雨が降っています。風も"),
                partial("", "雨が降っています。風も強いです"),
                partial("雨が降っています。", "風も強いです。気をつけて"),
                partial("雨が降っています。風も強", "いです。気をつけてください"),
                partial("雨が降っています。風も強いです。気を", "つけてください"),
                // The final hypothesis of the open tail differs from the last
                // partial; only its own text is translated, once.
                finalized("雨が降っています。風も強いです。気をつけて下さいね。"),
            ]
            .into(),
            last: Vec::new(),
        };
        let mut adapter = adapter(&root, script, english_control());
        let mut seen = vec![String::new()];
        let mut after_step = Vec::new();
        for _ in 0..6 {
            english(&adapter.push_audio(speech()).unwrap(), &mut seen);
            settle(&mut adapter, &mut seen);
            after_step.push(seen.last().unwrap().clone());
        }
        assert_eq!(
            after_step,
            [
                "",
                "",
                "[雨が降っています。]",
                // Too little of an unfinished sentence is stable for a draft.
                "[雨が降っています。]",
                "[雨が降っています。] [風も強いです。]",
                "[雨が降っています。] [風も強いです。] [気をつけて下さいね。]",
            ]
        );
        assert_eq!(rewrites(&seen), 0);
        assert_eq!(adapter.accepted, 0, "a final utterance resets the cursor");
        // History gets each sentence once, in order, and each translation
        // tied to its sentence; never a partial.
        let accepted: Vec<_> = adapter
            .take_accepted()
            .into_iter()
            .map(|text| (text.segment, text.lane, text.text))
            .collect();
        let source = |id, text: &str| (id, CaptionLane::Source, text.to_owned());
        let english =
            |id, text: &str| (id, CaptionLane::Target(Language::English), text.to_owned());
        assert_eq!(
            accepted,
            [
                source(1, "雨が降っています。"),
                english(1, "[雨が降っています。]"),
                source(2, "風も強いです。"),
                english(2, "[風も強いです。]"),
                source(3, "気をつけて下さいね。"),
                english(3, "[気をつけて下さいね。]"),
            ]
        );
        assert!(adapter.take_accepted().is_empty());
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_unfinished_sentence_has_a_draft_that_becomes_final_without_a_second_decode() {
        let root = echo_root("draft");
        let grown = |text: &str| vec![TranscriptUpdate::append_only(text).unwrap()];
        let script = Script {
            steps: [
                grown("Hello"),
                grown("Hello there"),
                grown("Hello there."),
                finalized("Hello there."),
            ]
            .into(),
            last: Vec::new(),
        };
        let mut adapter = adapter(&root, script, english_control());
        let mut seen = vec![String::new()];
        for _ in 0..3 {
            english(&adapter.push_audio(speech()).unwrap(), &mut seen);
            settle(&mut adapter, &mut seen);
        }
        assert_eq!(seen, ["", "[Hello]", "[Hello there]", "[Hello there.]"]);
        // A draft is not part of the transcript.
        assert!(adapter.take_accepted().is_empty());
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        assert!(idle(&adapter));
        assert_eq!(seen.last().unwrap(), "[Hello there.]");
        assert_eq!(adapter.take_accepted().len(), 2);
        assert!(root.join("entered3").exists() && !root.join("entered4").exists());
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pausing_drops_a_draft_and_an_accepted_sentence_goes_before_a_new_one() {
        let root = echo_root("draft-order");
        std::fs::write(root.join("hold1"), "").unwrap();
        let grown = |text: &str| vec![TranscriptUpdate::append_only(text).unwrap()];
        let script = Script {
            steps: [grown("One two"), grown("One two three. Four five")].into(),
            last: Vec::new(),
        };
        let control = english_control();
        let mut adapter = adapter(&root, script, control.clone());
        let mut seen = vec![String::new()];
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        wait_for_first_decode(&root);
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        std::fs::remove_file(root.join("hold1")).unwrap();
        settle(&mut adapter, &mut seen);
        assert_eq!(
            seen,
            [
                "",
                "[One two]",
                "[One two three.]",
                "[One two three.] [Four five]"
            ]
        );
        control.apply(lcrt_core::TargetChange::Pause(Language::English));
        adapter.reconcile();
        english(&adapter.update(CaptionStatus::Partial), &mut seen);
        assert_eq!(seen.last().unwrap(), "[One two three.] …");
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_sentence_is_translated_after_its_draft_was_dropped_by_a_pause() {
        let root = echo_root("draft-resume");
        let script = Script {
            steps: [vec![TranscriptUpdate::append_only("Hello there").unwrap()]].into(),
            last: finalized("Hello there"),
        };
        let control = english_control();
        let mut adapter = adapter(&root, script, control.clone());
        let mut seen = vec![String::new()];
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        settle(&mut adapter, &mut seen);
        assert_eq!(seen.last().unwrap(), "[Hello there]");
        control.apply(lcrt_core::TargetChange::Pause(Language::English));
        adapter.push_audio(chunk()).unwrap();
        control.apply(lcrt_core::TargetChange::Resume(Language::English));
        english(&adapter.finish().unwrap(), &mut seen);
        assert_eq!(seen.last().unwrap(), "[Hello there]");
        let saved = adapter.take_accepted();
        assert!(
            saved
                .iter()
                .any(|text| text.lane == CaptionLane::Target(Language::English)),
            "the translation is missing from history"
        );
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_failed_draft_does_not_end_the_session_or_lose_the_sentence() {
        let root = fixture("draft-failure");
        std::fs::write(
            root.join("worker.py"),
            r#"import sys,json
print('{"ready":true}',flush=True)
for line in sys.stdin:
 text=json.loads(line)['text']
 print(json.dumps({'error':'failed'} if text=='One two' else {'text':'['+text+']'}),flush=True)
"#,
        )
        .unwrap();
        let script = Script {
            steps: [
                vec![TranscriptUpdate::append_only("One two").unwrap()],
                finalized("One two three."),
                vec![TranscriptUpdate::append_only("Four five").unwrap()],
            ]
            .into(),
            last: Vec::new(),
        };
        let mut adapter = adapter(&root, script, english_control());
        let mut seen = vec![String::new()];
        for _ in 0..3 {
            english(&adapter.push_audio(speech()).unwrap(), &mut seen);
            settle(&mut adapter, &mut seen);
        }
        assert_eq!(
            seen,
            ["", "[One two three.]", "[One two three.] [Four five]"]
        );
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_finished_sentence_does_not_wait_for_the_rest_of_an_old_draft() {
        let root = echo_root("draft-abandoned");
        std::fs::write(root.join("hold1"), "").unwrap();
        let script = Script {
            steps: [vec![TranscriptUpdate::append_only("One two").unwrap()]].into(),
            last: finalized("One two three."),
        };
        let control = english_control();
        control.apply(lcrt_core::TargetChange::Add(Language::French));
        let mut adapter = adapter(&root, script, control);
        adapter.push_audio(speech()).unwrap();
        wait_for_first_decode(&root);
        let hold = root.join("hold1");
        let release = thread::spawn(move || {
            thread::sleep(Duration::from_millis(200));
            std::fs::remove_file(hold).unwrap();
        });
        let mut seen = vec![String::new()];
        english(&adapter.finish().unwrap(), &mut seen);
        release.join().unwrap();
        assert_eq!(seen.last().unwrap(), "[One two three.]");
        // The draft's first language, then the sentence in both.
        let decodes = std::fs::read_dir(&root)
            .unwrap()
            .filter(|entry| {
                let name = entry.as_ref().unwrap().file_name();
                name.to_string_lossy().starts_with("entered")
            })
            .count();
        assert_eq!(decodes, 3);
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_lane_changes_language_while_speech_continues() {
        let root = echo_root("change");
        let script = Script {
            steps: [finalized("一つ。"), finalized("二つ。")].into(),
            last: Vec::new(),
        };
        let control = english_control();
        let mut adapter = adapter(&root, script, control.clone());
        let mut seen = vec![String::new()];
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        settle(&mut adapter, &mut seen);
        assert_eq!(seen.last().unwrap(), "[一つ。]");
        assert!(control.apply(lcrt_core::TargetChange::Set(
            lcrt_core::TranslationTargets::resolve(Some(Language::French), None, None),
        )));
        let mut french = vec![String::new()];
        lane(
            &adapter.push_audio(speech()).unwrap(),
            Language::French,
            &mut french,
        );
        while !idle(&adapter) {
            lane(
                &adapter.push_audio(chunk()).unwrap(),
                Language::French,
                &mut french,
            );
        }
        assert_eq!(french, ["", "[二つ。]"]);
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn changing_one_lane_keeps_the_other_lanes_draft_on_screen() {
        let root = echo_root("draft-change");
        let script = Script {
            steps: [vec![TranscriptUpdate::append_only("Hello there").unwrap()]].into(),
            last: Vec::new(),
        };
        let control = english_control();
        let mut adapter = adapter(&root, script, control.clone());
        let mut seen = vec![String::new()];
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        settle(&mut adapter, &mut seen);
        std::fs::write(root.join("hold2"), "").unwrap();
        control.apply(lcrt_core::TargetChange::Add(Language::French));
        // The unfinished sentence is drafted again, now in both languages.
        adapter.push_audio(chunk()).unwrap();
        english(&adapter.update(CaptionStatus::Partial), &mut seen);
        assert!(adapter.in_flight.is_some());
        assert_eq!(seen, ["", "[Hello there]"]);
        std::fs::remove_file(root.join("hold2")).unwrap();
        settle(&mut adapter, &mut seen);
        let mut french = vec![String::new()];
        lane(
            &adapter.update(CaptionStatus::Partial),
            Language::French,
            &mut french,
        );
        assert_eq!(french, ["", "[Hello there]"]);
        assert_eq!(seen, ["", "[Hello there]"]);
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_front_trimmed_long_utterance_is_neither_repeated_nor_skipped() {
        let root = echo_root("trimmed");
        let script = Script {
            steps: [
                partial("一つ。二つ。", "三つ"),
                // The recognizer's byte budget dropped the front of the utterance.
                partial("… 二つ。三つ。", "四つ"),
                finalized("… 二つ。三つ。四つ。"),
            ]
            .into(),
            last: Vec::new(),
        };
        let mut adapter = adapter(&root, script, english_control());
        let mut seen = vec![String::new()];
        for _ in 0..3 {
            english(&adapter.push_audio(speech()).unwrap(), &mut seen);
            settle(&mut adapter, &mut seen);
        }
        assert_eq!(seen.last().unwrap(), "[一つ。] [二つ。] [三つ。] [四つ。]");
        assert_eq!(rewrites(&seen), 0);
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn losing_its_place_marks_a_gap_and_keeps_translating() {
        let root = echo_root("lost");
        let script = Script {
            steps: [
                partial("一つ。", "続き"),
                // Text that no longer contains the accepted sentence.
                partial("別の文。", "続き"),
                partial("別の文。三つ目。", "続き"),
            ]
            .into(),
            last: Vec::new(),
        };
        let mut adapter = adapter(&root, script, english_control());
        let mut seen = vec![String::new()];
        for _ in 0..3 {
            english(&adapter.push_audio(speech()).unwrap(), &mut seen);
            settle(&mut adapter, &mut seen);
        }
        assert_eq!(seen.last().unwrap(), "[一つ。] … [三つ目。]");
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn falling_behind_skips_the_oldest_waiting_speech_and_marks_the_gap() {
        let root = echo_root("overload");
        std::fs::write(root.join("hold1"), "").unwrap();
        let backlog: String = (2..=12).map(|n| format!("文{n}。")).collect();
        let script = Script {
            steps: [
                partial("文1。", "続き"),
                partial(&format!("文1。{backlog}"), "続き"),
            ]
            .into(),
            last: Vec::new(),
        };
        let mut adapter = adapter(&root, script, english_control());
        let mut seen = vec![String::new()];
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        assert_eq!(adapter.queue.len(), MAX_QUEUED_SEGMENTS);
        std::fs::remove_file(root.join("hold1")).unwrap();
        settle(&mut adapter, &mut seen);
        assert_eq!(
            seen.last().unwrap(),
            "[文1。] … [文5。] [文6。] [文7。] [文8。] [文9。] [文10。] [文11。] [文12。]"
        );
        assert_eq!(rewrites(&seen), 0);
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_duplicate_result_is_published_once() {
        let root = echo_root("duplicate");
        let script = Script {
            steps: [finalized("一度だけ。")].into(),
            last: Vec::new(),
        };
        let mut adapter = adapter(&root, script, english_control());
        let mut seen = vec![String::new()];
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        settle(&mut adapter, &mut seen);
        *adapter.worker.as_ref().unwrap().results.lock().unwrap() = Some(Response {
            id: adapter.submitted,
            revision: adapter.revision,
            targets: vec![TargetText {
                language: Language::English,
                text: "[一度だけ。]".into(),
            }],
            requested: vec![Language::English],
            error: None,
            cut_short: false,
            fatal: false,
        });
        assert!(!adapter.collect().unwrap());
        assert_eq!(adapter.targets[0].text, "[一度だけ。]");
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn english_speech_fills_japanese_and_vietnamese_lanes_in_order() {
        let root = echo_root("english");
        let control = TargetControl::new(lcrt_core::TranslationTargets::resolve(
            Some(Language::Japanese),
            Some(Language::Vietnamese),
            Some(Language::English),
        ));
        let script = Script {
            steps: [
                partial("It costs 3.5 dollars. ", "Take"),
                finalized("It costs 3.5 dollars. Take care!"),
            ]
            .into(),
            last: Vec::new(),
        };
        let mut adapter = speaking(Some(Language::English), &root, script, control);
        let (mut japanese, mut vietnamese) = (vec![String::new()], vec![String::new()]);
        for _ in 0..2 {
            let updates = adapter.push_audio(speech()).unwrap();
            lane(&updates, Language::Japanese, &mut japanese);
            lane(&updates, Language::Vietnamese, &mut vietnamese);
            let deadline = Instant::now() + Duration::from_secs(5);
            while !idle(&adapter) {
                assert!(Instant::now() < deadline, "translation did not settle");
                let updates = adapter.push_audio(chunk()).unwrap();
                lane(&updates, Language::Japanese, &mut japanese);
                lane(&updates, Language::Vietnamese, &mut vietnamese);
                thread::park_timeout(Duration::from_millis(1));
            }
        }
        assert_eq!(
            japanese.last().unwrap(),
            "[It costs 3.5 dollars.][Take care!]"
        );
        assert_eq!(
            vietnamese.last().unwrap(),
            "[It costs 3.5 dollars.] [Take care!]"
        );
        assert_eq!(rewrites(&japanese) + rewrites(&vietnamese), 0);
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_current_worker_failure_is_reported_not_hidden() {
        let root = fixture("failure");
        std::fs::write(
            root.join("worker.py"),
            "import sys\nprint('{\"ready\":true}', flush=True)\nfor line in sys.stdin:\n print('{\"error\":\"Local translation failed.\"}', flush=True)\n",
        )
        .unwrap();
        let script = Script {
            steps: [finalized("失敗します。")].into(),
            last: Vec::new(),
        };
        let mut adapter = adapter(&root, script, english_control());
        let mut result = adapter.push_audio(speech());
        let deadline = Instant::now() + Duration::from_secs(5);
        while result.is_ok() {
            assert!(Instant::now() < deadline, "the failure was never reported");
            thread::park_timeout(Duration::from_millis(1));
            result = adapter.push_audio(chunk());
        }
        assert_eq!(
            result.unwrap_err().to_string(),
            "Local translation failed. Stop and start again."
        );
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn stop_translates_every_final_sentence_in_order() {
        let root = echo_root("stop");
        let script = Script {
            steps: [partial("", "一つ目です。二つ目")].into(),
            last: finalized("一つ目です。二つ目です。"),
        };
        let mut adapter = adapter(&root, script, english_control());
        let mut seen = vec![String::new()];
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        let updates = adapter.finish().unwrap();
        english(&updates, &mut seen);
        assert_eq!(
            seen,
            ["", "[一つ目です。]", "[一つ目です。] [二つ目です。]"]
        );
        assert_eq!(updates.last().unwrap().status(), CaptionStatus::Final);
        assert!(adapter.worker.is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn stop_marks_speech_it_could_not_translate_in_time() {
        let root = echo_root("stop-deadline");
        std::fs::write(root.join("hold1"), "").unwrap();
        let script = Script {
            steps: [finalized("届く文です。")].into(),
            last: finalized("止まる直前の文です。"),
        };
        let mut adapter = adapter(&root, script, english_control());
        english(&adapter.push_audio(speech()).unwrap(), &mut Vec::new());
        let child = adapter.worker.as_ref().unwrap().child.clone();
        let began = Instant::now();
        let updates = adapter.finish().unwrap();
        assert!(began.elapsed() < STOP_WAIT + Duration::from_secs(1));
        let last = updates.last().unwrap();
        assert_eq!(last.status(), CaptionStatus::Final);
        // Neither the held sentence nor the one after it was translated.
        assert_eq!(
            last.translation_lanes().unwrap().target(Language::English),
            Some("…")
        );
        assert!(child.lock().unwrap().is_none(), "the worker outlived Stop");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn segments_end_at_sentences_within_stable_text() {
        let cases = [
            // Vietnamese: diacritics, spaced full stops.
            (
                "Trời đang mưa. Gió cũng mạnh",
                "Trời đang mưa. ",
                Some("Trời đang mưa."),
            ),
            // A decimal point is not a sentence end.
            ("It is 3.5 metres long", "It is 3.", None),
            // A full stop inside quoted speech does not end the sentence.
            (
                "「はい。」と言った。次",
                "「はい。」と言った。",
                Some("「はい。」と言った。"),
            ),
            // Stable text without a sentence end waits for more speech.
            ("今日は雨が降らないと", "今日は雨が", None),
            // Abbreviations, initials and list numbers are not sentence ends.
            (
                "Dr. Smith said hello. Then",
                "Dr. Smith said hello. ",
                Some("Dr. Smith said hello."),
            ),
            (
                "TP. Hồ Chí Minh rất đẹp. Và",
                "TP. Hồ Chí Minh rất đẹp. ",
                Some("TP. Hồ Chí Minh rất đẹp."),
            ),
            (
                "1. Open the door. 2",
                "1. Open the door. ",
                Some("1. Open the door."),
            ),
            (
                "See e.g. this. Next",
                "See e.g. this. ",
                Some("See e.g. this."),
            ),
            // Short lowercase and exclaimed endings still end a sentence.
            ("Mình đi. Rồi", "Mình đi. ", Some("Mình đi.")),
            ("Go! Now", "Go! ", Some("Go!")),
        ];
        for (text, stable, expected) in cases {
            let end = segment_end(text, 0, stable.len(), false);
            assert_eq!(end.map(|end| &text[..end]), expected, "{text}");
        }
        // Once final, the rest is one segment even without punctuation.
        assert_eq!(segment_end("chào bạn", 0, 10, true), Some(10));
        assert_eq!(segment_end("chào bạn", 10, 10, true), None);
    }

    #[test]
    fn a_worker_that_could_not_restart_is_reported_even_after_a_target_change() {
        use lcrt_core::TargetChange;
        let root = fixture("fatal");
        let control = english_control();
        let mut adapter = adapter(
            &root,
            Script {
                steps: [].into(),
                last: Vec::new(),
            },
            control.clone(),
        );
        adapter.in_flight = Some((1, Work::Accepted(segment("waiting"))));
        control.apply(TargetChange::Pause(Language::English));
        control.apply(TargetChange::Resume(Language::English));
        adapter.reconcile();
        *adapter.worker.as_ref().unwrap().results.lock().unwrap() = Some(Response {
            id: 1,
            revision: 0,
            targets: Vec::new(),
            requested: Vec::new(),
            error: Some("restart failed".into()),
            cut_short: false,
            fatal: true,
        });
        // Requeueing it would wait forever on a worker that has exited.
        assert_eq!(adapter.collect().unwrap_err().to_string(), "restart failed");
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_failure_while_stopping_still_delivers_the_final_captions() {
        let root = fixture("stop-failure");
        std::fs::write(
            root.join("worker.py"),
            "import sys\nprint('{\"ready\":true}', flush=True)\nfor line in sys.stdin:\n print('{\"error\":\"x\"}', flush=True)\n",
        )
        .unwrap();
        let script = Script {
            steps: [].into(),
            last: finalized("最後の文です。"),
        };
        let mut adapter = adapter(&root, script, english_control());
        let last = adapter.finish().unwrap().pop().unwrap();
        assert_eq!(last.status(), CaptionStatus::Final);
        let lanes = last.translation_lanes().unwrap();
        assert_eq!(lanes.original, "最後の文です。");
        assert_eq!(lanes.target(Language::English), Some("…"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pausing_a_lane_marks_where_its_translation_stops() {
        use lcrt_core::TargetChange;
        let root = echo_root("pause-gap");
        let control = english_control();
        let script = Script {
            steps: [finalized("前の文です。"), finalized("後の文です。")].into(),
            last: Vec::new(),
        };
        let mut adapter = adapter(&root, script, control.clone());
        let mut seen = vec![String::new()];
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        settle(&mut adapter, &mut seen);
        control.apply(TargetChange::Pause(Language::English));
        english(&adapter.push_audio(speech()).unwrap(), &mut seen);
        control.apply(TargetChange::Resume(Language::English));
        settle(&mut adapter, &mut seen);
        // The paused sentence is not translated later; its place is marked.
        assert_eq!(seen.last().unwrap(), "[前の文です。] …");
        drop(adapter);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn every_language_translates_into_every_other_and_auto_into_all() {
        for target in Language::ALL {
            assert!(supports(None, target));
            for source in Language::ALL {
                assert_eq!(supports(Some(source), target), source != target);
            }
        }
    }

    #[test]
    fn detected_speech_is_translated_into_chinese_without_spaces_between_sentences() {
        let root = echo_root("auto");
        let control = TargetControl::new(lcrt_core::TranslationTargets::resolve(
            Some(Language::Chinese),
            None,
            None,
        ));
        let script = Script {
            steps: [].into(),
            last: finalized("Hello there. See you tomorrow."),
        };
        let mut adapter = speaking(None, &root, script, control);
        let updates = adapter.finish().unwrap();
        assert_eq!(
            updates
                .last()
                .unwrap()
                .translation_lanes()
                .unwrap()
                .target(Language::Chinese),
            Some("[Hello there.][See you tomorrow.]")
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    /// `LCRT_TEST_SPEECH` is raw 16 kHz mono s16le speech; it is fed at real
    /// speed, because falling behind is one of the failures to catch.
    #[test]
    #[ignore = "requires the pinned speech and translation packs and a recording"]
    fn real_speech_is_translated_live_without_gaps() {
        let var = |name| std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
        let language = |name| Language::from_code(&var(name));
        let share = std::path::PathBuf::from(var("LCRT_TEST_SHARE_DIR"));
        let source = language("LCRT_TEST_SOURCE");
        let target = language("LCRT_TEST_TARGET").expect("a target language");
        let speech = lcrt_stt_sherpa::StreamingTranscriber::new(&share.join("models"), source);
        let control = TargetControl::new(lcrt_core::TranslationTargets::resolve(
            Some(target),
            None,
            source,
        ));
        let mut adapter = LocalTranslation::new(
            Box::new(speech.unwrap()),
            source,
            control,
            &share.join("translation"),
            Arc::new(|_, _| {}),
        )
        .unwrap();
        let audio = std::fs::read(var("LCRT_TEST_SPEECH")).unwrap();
        let samples: Vec<f32> = audio
            .as_chunks()
            .0
            .iter()
            .map(|sample| f32::from(i16::from_le_bytes(*sample)) / 32_768.0)
            .collect();
        let began = Instant::now();
        let mut seen = vec![String::new()];
        for (index, chunk) in samples.chunks(1_600).enumerate() {
            let due = Duration::from_millis(100) * index as u32;
            thread::sleep(due.saturating_sub(began.elapsed()));
            let chunk = AudioChunk::new(chunk.to_vec(), 16_000, 1).unwrap();
            let before = seen.len();
            lane(&adapter.push_audio(chunk).unwrap(), target, &mut seen);
            if seen.len() > before {
                println!(
                    "{:6.1}s {}",
                    began.elapsed().as_secs_f32(),
                    seen.last().unwrap()
                );
            }
        }
        let stopping = Instant::now();
        lane(&adapter.finish().unwrap(), target, &mut seen);
        println!("stopped in {:.1}s", stopping.elapsed().as_secs_f32());
        let accepted = adapter.take_accepted();
        for text in &accepted {
            println!("{:?} {} {}", text.lane, text.segment, text.text);
        }
        let segments = |wanted| -> Vec<u64> {
            let lane = accepted.iter().filter(|text| text.lane == wanted);
            lane.map(|text| text.segment).collect()
        };
        assert!(!segments(CaptionLane::Source).is_empty());
        assert_eq!(
            segments(CaptionLane::Target(target)),
            segments(CaptionLane::Source)
        );
        assert!(!seen.last().unwrap().contains(GAP));
    }

    #[test]
    fn an_over_long_sentence_is_split_on_character_boundaries() {
        let text = "日本語".repeat(1000);
        let mut start = 0;
        while let Some(end) = segment_end(&text, start, text.len(), true) {
            assert!(end - start <= MAX_SEGMENT_BYTES);
            start = end;
        }
        assert_eq!(start, text.len());
    }
}
