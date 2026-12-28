//! What happens to a sentence between being heard and being translated.
//!
//! No threads or processes: [`Sentences::next`] says what to do, and
//! [`Sentences::answered`] takes what came of it.
//!
//! ```text
//! unfinished ──draft──▶ Decoding::Draft ──▶ Drafts::Shown ─┐
//!     │ accepted                                           │ same text
//!     ▼                                                    ▼
//!  waiting ───────────▶ Decoding::Sentence ──────────▶ published
//! ```

use std::collections::VecDeque;

use lcrt_core::{Language, TargetText};
use tracing::warn;

use super::{MAX_QUEUED_SEGMENTS, MIN_DRAFT_CHARS, Response};

/// Accepted source speech waiting for translation. The recognizer no longer
/// rewrites it, so it is translated once and its translation only appended.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct Segment {
    /// The accepted source segment this translates.
    pub(super) id: u64,
    pub(super) text: String,
    /// Older accepted speech was skipped because translation fell behind.
    pub(super) after_gap: bool,
}

/// The one text the worker is translating, with its request id.
#[derive(Debug)]
enum Decoding {
    Nothing,
    Sentence(u64, Segment),
    /// The sentence still being spoken, as far as it was known.
    Draft(u64, String),
}

/// The translation of an unfinished sentence.
#[derive(Debug)]
struct Draft {
    text: String,
    languages: Vec<Language>,
    targets: Vec<TargetText>,
}

/// The draft at the end of the lanes.
#[derive(Debug)]
enum Drafts {
    None,
    Shown(Draft),
    /// One failed: no more are made until a sentence is translated again. An
    /// older draft stays until then.
    Failed(Option<Draft>),
}

/// What to do next.
#[derive(Debug, Eq, PartialEq)]
pub(super) enum Next {
    /// Nothing, or wait for the worker.
    Wait,
    /// The worker's request is outdated: skip its remaining targets.
    Abandon(u64),
    /// This sentence's draft was already complete.
    Publish(Segment, Vec<TargetText>),
    /// Send this text to the worker.
    Decode { id: u64, text: String },
}

/// What an answer from the worker changed.
#[derive(Debug, Eq, PartialEq)]
pub(super) enum Answer {
    Nothing,
    Drafted,
    Translated(Segment, Vec<TargetText>),
}

pub(super) struct Sentences {
    /// Accepted segments in speech order. Never replaced, only bounded.
    waiting: VecDeque<Segment>,
    decoding: Decoding,
    /// Stable speech not accepted yet: the start of an unfinished sentence.
    unfinished: String,
    drafts: Drafts,
    /// The id of the latest request.
    requests: u64,
}

impl Sentences {
    pub(super) fn new() -> Self {
        Self {
            waiting: VecDeque::new(),
            decoding: Decoding::Nothing,
            unfinished: String::new(),
            drafts: Drafts::None,
            requests: 0,
        }
    }

    pub(super) fn set_unfinished(&mut self, text: &str) {
        self.unfinished.clear();
        self.unfinished.push_str(text);
    }

    pub(super) fn accept(&mut self, segment: Segment) {
        self.waiting.push_back(segment);
    }

    /// Bounded overload: skips the oldest waiting speech and marks the gap,
    /// rather than fall ever further behind the speaker.
    pub(super) fn skip_backlog(&mut self) {
        if self.waiting.len() > MAX_QUEUED_SEGMENTS {
            self.waiting.pop_front();
            if let Some(next) = self.waiting.front_mut() {
                next.after_gap = true;
            }
            warn!("Offline translation fell behind; skipped a sentence");
        }
    }

    /// What to do now, for the `active` targets: the oldest accepted segment
    /// comes first, then the unfinished sentence. Ask again after `Publish`.
    pub(super) fn next(&mut self, active: &[Language]) -> Next {
        match &self.decoding {
            Decoding::Nothing => {}
            // A finished sentence should not wait for the rest of a draft that
            // it has outgrown.
            Decoding::Draft(id, draft)
                if self
                    .waiting
                    .front()
                    .is_some_and(|next| next.text.trim() != draft) =>
            {
                return Next::Abandon(*id);
            }
            Decoding::Draft(..) | Decoding::Sentence(..) => return Next::Wait,
        }
        if let Some(segment) = self.waiting.pop_front() {
            if let Some(draft) = self.drafts.take_for(segment.text.trim(), active) {
                return Next::Publish(segment, draft.targets);
            }
            let text = segment.text.clone();
            let id = self.request();
            self.decoding = Decoding::Sentence(id, segment);
            return Next::Decode { id, text };
        }
        if self.unfinished.chars().count() < MIN_DRAFT_CHARS
            || !self.drafts.wanted(&self.unfinished, active)
        {
            return Next::Wait;
        }
        let text = self.unfinished.clone();
        let id = self.request();
        self.decoding = Decoding::Draft(id, text.clone());
        Next::Decode { id, text }
    }

    fn request(&mut self) -> u64 {
        self.requests += 1;
        self.requests
    }

    /// Takes the worker's `response`; `revision` is that of the current
    /// targets. An error ends the session.
    pub(super) fn answered(&mut self, response: Response, revision: u64) -> Result<Answer, String> {
        let decoding = match &self.decoding {
            Decoding::Sentence(id, _) | Decoding::Draft(id, _) if *id == response.id => {
                std::mem::replace(&mut self.decoding, Decoding::Nothing)
            }
            // A result for no outstanding request, such as a duplicate.
            _ => return Ok(Answer::Nothing),
        };
        if response.revision < revision && !response.fatal {
            // The targets changed during the decode: translate the segment
            // again for the current targets instead of losing it.
            if let Decoding::Sentence(_, segment) = decoding {
                self.waiting.push_front(segment);
            }
            return Ok(Answer::Nothing);
        }
        if let Some(error) = response.error {
            if matches!(decoding, Decoding::Draft(..)) && !response.fatal {
                // Only a preview is lost; the finished sentence is still
                // translated, by a worker that starts afresh.
                warn!("Offline translation could not draft an unfinished sentence");
                self.drafts.fail();
                return Ok(Answer::Nothing);
            }
            return Err(error);
        }
        if response.cut_short {
            // The last whole draft stays until the finished sentence arrives.
            return Ok(Answer::Nothing);
        }
        Ok(match decoding {
            Decoding::Sentence(_, segment) => {
                self.drafts = Drafts::None;
                Answer::Translated(segment, response.targets)
            }
            Decoding::Draft(_, text) => {
                let empty = response.targets.is_empty();
                self.drafts = Drafts::Shown(Draft {
                    text,
                    languages: response.requested,
                    targets: response.targets,
                });
                if empty {
                    Answer::Nothing
                } else {
                    Answer::Drafted
                }
            }
            Decoding::Nothing => unreachable!("only an outstanding request is answered"),
        })
    }

    /// The draft of each language's unfinished sentence.
    pub(super) fn drafts(&self) -> &[TargetText] {
        self.drafts.shown().map_or(&[], |draft| &draft.targets)
    }

    pub(super) fn drop_drafts(&mut self, dropped: impl Fn(Language) -> bool) {
        if let Drafts::Shown(draft) | Drafts::Failed(Some(draft)) = &mut self.drafts {
            draft.targets.retain(|text| !dropped(text.language));
            // Without its text a language is no longer covered by the draft.
            draft.languages.retain(|language| !dropped(*language));
        }
    }

    /// Whether the worker owes an answer.
    pub(super) fn decoding(&self) -> bool {
        !matches!(self.decoding, Decoding::Nothing)
    }

    /// Whether every accepted sentence is translated. A draft alone is not
    /// worth waiting for: no sentence depends on it.
    pub(super) fn settled(&self) -> bool {
        self.waiting.is_empty() && !matches!(self.decoding, Decoding::Sentence(..))
    }
}

impl Drafts {
    fn shown(&self) -> Option<&Draft> {
        match self {
            Self::Shown(draft) | Self::Failed(Some(draft)) => Some(draft),
            Self::None | Self::Failed(None) => None,
        }
    }

    /// Whether `text` should be drafted: it isn't yet, and none failed.
    fn wanted(&self, text: &str, languages: &[Language]) -> bool {
        match self {
            Self::None => true,
            Self::Shown(draft) => !draft.covers(text, languages),
            Self::Failed(_) => false,
        }
    }

    /// Takes the draft if it is the whole translation of `text`.
    fn take_for(&mut self, text: &str, languages: &[Language]) -> Option<Draft> {
        if !self.shown()?.covers(text, languages) {
            return None;
        }
        match std::mem::replace(self, Self::None) {
            Self::Shown(draft) => Some(draft),
            Self::Failed(draft) => {
                *self = Self::Failed(None);
                draft
            }
            Self::None => None,
        }
    }

    fn fail(&mut self) {
        *self = match std::mem::replace(self, Self::None) {
            Self::Shown(draft) => Self::Failed(Some(draft)),
            Self::Failed(draft) => Self::Failed(draft),
            Self::None => Self::Failed(None),
        };
    }
}

impl Draft {
    fn covers(&self, text: &str, languages: &[Language]) -> bool {
        self.text == text && self.languages == languages
    }
}

#[cfg(test)]
impl Sentences {
    /// Makes request 1, for `segment`, the outstanding one.
    pub(super) fn decode(&mut self, segment: Segment) {
        self.requests = 1;
        self.decoding = Decoding::Sentence(1, segment);
    }

    pub(super) fn waiting(&self) -> Vec<&str> {
        self.waiting.iter().map(|s| s.text.as_str()).collect()
    }

    pub(super) fn requests(&self) -> u64 {
        self.requests
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ACTIVE: [Language; 1] = [Language::English];

    fn segment(text: &str) -> Segment {
        Segment {
            id: 7,
            text: text.to_owned(),
            after_gap: false,
        }
    }

    fn english(text: &str) -> Vec<TargetText> {
        vec![TargetText {
            language: Language::English,
            text: text.to_owned(),
        }]
    }

    fn answer(id: u64, text: &str) -> Response {
        Response {
            id,
            revision: 0,
            targets: english(text),
            requested: ACTIVE.to_vec(),
            error: None,
            cut_short: false,
            fatal: false,
        }
    }

    fn failure(id: u64) -> Response {
        Response {
            targets: Vec::new(),
            error: Some("broken".to_owned()),
            ..answer(id, "")
        }
    }

    fn decode(id: u64, text: &str) -> Next {
        Next::Decode {
            id,
            text: text.to_owned(),
        }
    }

    /// Sentences whose draft of "Hello there" is shown.
    fn drafted() -> Sentences {
        let mut sentences = Sentences::new();
        sentences.set_unfinished("Hello there");
        assert_eq!(sentences.next(&ACTIVE), decode(1, "Hello there"));
        assert_eq!(sentences.answered(answer(1, "[1]"), 0), Ok(Answer::Drafted));
        assert_eq!(sentences.drafts(), english("[1]"));
        sentences
    }

    #[test]
    fn a_whole_draft_becomes_the_translation_without_a_second_decode() {
        let mut sentences = drafted();
        assert_eq!(sentences.next(&ACTIVE), Next::Wait, "drafted already");
        sentences.set_unfinished("");
        sentences.accept(segment("Hello there"));
        assert_eq!(
            sentences.next(&ACTIVE),
            Next::Publish(segment("Hello there"), english("[1]"))
        );
        assert!(sentences.drafts().is_empty());
        assert!(sentences.settled());
    }

    #[test]
    fn a_draft_of_part_of_the_sentence_or_of_other_languages_is_not_enough() {
        for (text, active) in [
            ("Hello there, Bob.", vec![Language::English]),
            ("Hello there", vec![Language::English, Language::French]),
        ] {
            let mut sentences = drafted();
            sentences.accept(segment(text));
            assert_eq!(sentences.next(&active), decode(2, text));
            // The draft stays on screen until its replacement is there.
            assert_eq!(sentences.drafts(), english("[1]"));
            assert_eq!(
                sentences.answered(answer(2, "[2]"), 0),
                Ok(Answer::Translated(segment(text), english("[2]")))
            );
            assert!(sentences.drafts().is_empty());
        }
    }

    #[test]
    fn an_outgrown_draft_is_abandoned_for_the_finished_sentence() {
        let mut sentences = Sentences::new();
        sentences.set_unfinished("Hello");
        assert_eq!(sentences.next(&ACTIVE), decode(1, "Hello"));
        assert!(sentences.settled(), "no sentence waits for a draft");
        sentences.accept(segment("Hello there."));
        assert_eq!(sentences.next(&ACTIVE), Next::Abandon(1));
        let cut_short = Response {
            cut_short: true,
            ..answer(1, "half")
        };
        assert_eq!(sentences.answered(cut_short, 0), Ok(Answer::Nothing));
        assert!(sentences.drafts().is_empty(), "half a draft is not shown");
        assert_eq!(sentences.next(&ACTIVE), decode(2, "Hello there."));
        assert_eq!(sentences.next(&ACTIVE), Next::Wait);
        assert!(!sentences.settled());
    }

    #[test]
    fn a_failed_draft_stops_drafts_until_a_sentence_is_translated() {
        let mut sentences = drafted();
        sentences.set_unfinished("Hello there, Bob");
        assert_eq!(sentences.next(&ACTIVE), decode(2, "Hello there, Bob"));
        assert_eq!(sentences.answered(failure(2), 0), Ok(Answer::Nothing));
        assert_eq!(sentences.drafts(), english("[1]"), "the older one stays");
        assert_eq!(sentences.next(&ACTIVE), Next::Wait);
        sentences.accept(segment("Hello there, Bob."));
        assert_eq!(sentences.next(&ACTIVE), decode(3, "Hello there, Bob."));
        assert!(matches!(
            sentences.answered(answer(3, "[3]"), 0),
            Ok(Answer::Translated(..))
        ));
        sentences.set_unfinished("And then");
        assert_eq!(sentences.next(&ACTIVE), decode(4, "And then"));
    }

    #[test]
    fn a_failed_sentence_or_a_dead_worker_ends_the_session() {
        let mut sentences = Sentences::new();
        sentences.accept(segment("Hello."));
        sentences.next(&ACTIVE);
        assert_eq!(sentences.answered(failure(1), 0), Err("broken".to_owned()));
        let mut sentences = Sentences::new();
        sentences.set_unfinished("Hello");
        sentences.next(&ACTIVE);
        let dead = Response {
            fatal: true,
            ..failure(1)
        };
        // Also after a target change, which outdates any other answer.
        assert_eq!(sentences.answered(dead, 5), Err("broken".to_owned()));
    }

    #[test]
    fn a_sentence_answered_for_old_targets_is_translated_again_first() {
        let mut sentences = Sentences::new();
        sentences.accept(segment("One."));
        sentences.accept(segment("Two."));
        assert_eq!(sentences.next(&ACTIVE), decode(1, "One."));
        assert_eq!(sentences.answered(answer(1, "old"), 1), Ok(Answer::Nothing));
        assert_eq!(sentences.waiting(), ["One.", "Two."]);
        assert_eq!(sentences.next(&ACTIVE), decode(2, "One."));
        // The same answer twice changes nothing.
        assert_eq!(sentences.answered(answer(1, "old"), 1), Ok(Answer::Nothing));
        assert!(sentences.decoding());
    }
}
