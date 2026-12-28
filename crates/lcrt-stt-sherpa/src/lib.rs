//! Local, incremental multilingual speech behind the portable contract.
use std::{
    fs,
    io::{BufReader, Read},
    path::Path,
};

use lcrt_core::{
    AcceptedText, AudioChunk, AudioConverter, CaptionLane, Language, Transcriber, TranscriptUpdate,
    TranscriptionError,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use sherpa_onnx::{OnlineRecognizer, OnlineRecognizerConfig, OnlineStream};

const RATE: u32 = 16_000;
const FEED_SAMPLES: usize = 320;
const MAX_TEXT_BYTES: usize = 16_384;
/// Per-stream option naming the spoken language.
const LANGUAGE_OPTION: &str = "language";
/// Lets the model recognize the language itself.
const AUTO_LANGUAGE: &str = "auto";
/// An utterance without a pause is closed after this long. Closing one
/// mid-sentence costs words: on continuous Vietnamese speech the word error
/// rate was 21.5% at 20 s and 16.4% at 60 s.
const MAX_UTTERANCE_SECONDS: f32 = 60.0;
const PACK_ERROR: &str = "The streaming speech pack is missing or damaged. Reinstall LILOPOP, or choose a custom Whisper model in Advanced.";

#[derive(Deserialize)]
struct Manifest {
    models: Vec<Artifact>,
}

#[derive(Deserialize)]
struct Artifact {
    id: String,
    file: String,
    size: u64,
    sha256: String,
}

fn verify(path: &Path, size: u64, expected: &str) -> Result<(), TranscriptionError> {
    let failed = || TranscriptionError::new(PACK_ERROR);
    let file = fs::File::open(path).map_err(|_| failed())?;
    if file.metadata().map_err(|_| failed())?.len() != size {
        return Err(failed());
    }
    let mut reader = BufReader::new(file);
    let mut digest = Sha256::new();
    let mut buffer = [0; 65_536];
    loop {
        let count = reader.read(&mut buffer).map_err(|_| failed())?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    if format!("{:x}", digest.finalize()) != expected {
        return Err(failed());
    }
    Ok(())
}

/// The engine's text removes every space between CJK characters. That is right
/// for Chinese and Japanese, but Korean separates its words with spaces, so
/// Korean is read from the tokens, which still have them.
fn spoken_text(text: String, tokens: &[String]) -> String {
    if text.chars().any(|c| ('\u{ac00}'..='\u{d7a3}').contains(&c)) {
        let words = tokens.concat();
        words.split_whitespace().collect::<Vec<_>>().join(" ")
    } else {
        text
    }
}

/// The current utterance: partials extend the hypothesis; endpoints commit it.
#[derive(Default)]
struct Utterance {
    current: String,
    /// Utterances committed so far, which number the accepted segments.
    committed: u64,
    /// Committed utterances not yet taken by the pipeline.
    accepted: Vec<AcceptedText>,
}

impl Utterance {
    fn partial(&mut self, text: &str) -> Result<Option<TranscriptUpdate>, TranscriptionError> {
        if text.len() > MAX_TEXT_BYTES {
            return Err(TranscriptionError::new(
                "The streaming speech result exceeded its limit. Restart captions.",
            ));
        }
        let text = text.trim();
        if text.is_empty() || text == self.current {
            return Ok(None);
        }
        // Greedy streaming decoding only appends, so text already shown is
        // stable and its complete sentences can be translated at once.
        let update = match text.strip_prefix(self.current.as_str()) {
            Some(added) if !added.trim().is_empty() => {
                TranscriptUpdate::incremental(self.current.as_str(), added)
            }
            _ => TranscriptUpdate::partial(text),
        };
        self.current = text.to_owned();
        update
            .map(Some)
            .map_err(|error| TranscriptionError::new(error.to_string()))
    }

    fn finalize(&mut self) -> Option<TranscriptUpdate> {
        let text = std::mem::take(&mut self.current);
        if text.is_empty() {
            return None;
        }
        self.committed += 1;
        self.accepted.push(AcceptedText {
            segment: self.committed,
            lane: CaptionLane::Source,
            text: text.clone(),
            after_gap: false,
        });
        TranscriptUpdate::finalized(text).ok()
    }

    fn take_accepted(&mut self) -> Vec<AcceptedText> {
        std::mem::take(&mut self.accepted)
    }
}

/// One owner feeds, decodes, reads and resets a persistent native stream.
///
/// Inference runs on the existing pipeline thread. PipeWire retains its bounded
/// non-blocking capture queue; this adapter adds no pending audio queue.
pub struct StreamingTranscriber {
    // Declaration order drops the stream before its recognizer.
    stream: OnlineStream,
    recognizer: OnlineRecognizer,
    converter: Option<AudioConverter>,
    utterance: Utterance,
    finished: bool,
}

/// A second thread cuts inference time by a quarter; more hardly help, and the
/// rest of LILOPOP needs a CPU too.
fn inference_threads() -> i32 {
    std::thread::available_parallelism().map_or(1, |cpus| cpus.get().min(2) as i32)
}

impl StreamingTranscriber {
    /// Loads the installed, hash-verified speech pack for `language`, or for
    /// whichever language is spoken when it is `None`.
    pub fn new(root: &Path, language: Option<Language>) -> Result<Self, TranscriptionError> {
        let manifest: Manifest =
            serde_json::from_str(include_str!("../../../packaging/models.json"))
                .map_err(|_| TranscriptionError::new(PACK_ERROR))?;
        let file = |part: &str| -> Result<String, TranscriptionError> {
            let artifact = manifest
                .models
                .iter()
                .find(|m| m.id == format!("streaming-{part}"))
                .ok_or_else(|| TranscriptionError::new(PACK_ERROR))?;
            let path = root.join(&artifact.file);
            verify(&path, artifact.size, &artifact.sha256)?;
            path.to_str()
                .filter(|path| !path.contains('\0'))
                .map(str::to_owned)
                .ok_or_else(|| TranscriptionError::new(PACK_ERROR))
        };
        let mut config = OnlineRecognizerConfig {
            enable_endpoint: true,
            rule1_min_trailing_silence: 2.4,
            rule2_min_trailing_silence: 1.2,
            rule3_min_utterance_length: MAX_UTTERANCE_SECONDS,
            decoding_method: Some("greedy_search".into()),
            ..Default::default()
        };
        config.model_config.transducer.encoder = Some(file("encoder")?);
        config.model_config.transducer.decoder = Some(file("decoder")?);
        config.model_config.transducer.joiner = Some(file("joiner")?);
        config.model_config.tokens = Some(file("tokens")?);
        config.model_config.num_threads = inference_threads();
        config.model_config.provider = Some("cpu".into());
        let recognizer =
            OnlineRecognizer::create(&config).ok_or_else(|| TranscriptionError::new(PACK_ERROR))?;
        let stream = recognizer.create_stream();
        stream.set_option(
            LANGUAGE_OPTION,
            language.map_or(AUTO_LANGUAGE, Language::code),
        );
        Ok(Self {
            stream,
            recognizer,
            converter: None,
            utterance: Utterance::default(),
            finished: false,
        })
    }

    fn drain(
        &mut self,
        endpoint: bool,
        updates: &mut Vec<TranscriptUpdate>,
    ) -> Result<(), TranscriptionError> {
        for _ in 0..256 {
            if !self.recognizer.is_ready(&self.stream) {
                return Ok(());
            }
            self.recognizer.decode(&self.stream);
            let result = self.recognizer.get_result(&self.stream).ok_or_else(|| {
                TranscriptionError::new(
                    "The streaming speech engine could not read a result. Restart captions.",
                )
            })?;
            let text = spoken_text(result.text, &result.tokens);
            if let Some(update) = self.utterance.partial(&text)? {
                updates.push(update);
            }
            if endpoint && self.recognizer.is_endpoint(&self.stream) {
                updates.extend(self.utterance.finalize());
                self.recognizer.reset(&self.stream);
            }
        }
        Err(TranscriptionError::new(
            "The streaming speech engine exceeded its decoding limit. Restart captions.",
        ))
    }

    fn feed(
        &mut self,
        samples: &[f32],
        updates: &mut Vec<TranscriptUpdate>,
    ) -> Result<(), TranscriptionError> {
        for chunk in samples.chunks(FEED_SAMPLES) {
            self.stream.accept_waveform(RATE as i32, chunk);
            self.drain(true, updates)?;
        }
        Ok(())
    }
}

impl Transcriber for StreamingTranscriber {
    fn push_audio(
        &mut self,
        chunk: AudioChunk,
    ) -> Result<Vec<TranscriptUpdate>, TranscriptionError> {
        if self.finished {
            return Err(TranscriptionError::new(
                "The streaming speech session has stopped. Start captions again.",
            ));
        }
        if self.converter.is_none() {
            self.converter = Some(
                AudioConverter::new(&chunk, RATE)
                    .map_err(|error| TranscriptionError::new(error.to_string()))?,
            );
        }
        let samples = self
            .converter
            .as_mut()
            .expect("converter initialized")
            .push(&chunk)
            .map_err(|error| TranscriptionError::new(error.to_string()))?;
        let mut updates = Vec::new();
        self.feed(&samples, &mut updates)?;
        Ok(updates)
    }

    fn finish(&mut self) -> Result<Vec<TranscriptUpdate>, TranscriptionError> {
        if self.finished {
            return Ok(Vec::new());
        }
        self.finished = true;
        let mut updates = Vec::new();
        if let Some(mut converter) = self.converter.take() {
            let tail = converter
                .finish()
                .map_err(|error| TranscriptionError::new(error.to_string()))?;
            self.feed(&tail, &mut updates)?;
        }
        self.feed(&vec![0.0; RATE as usize / 2], &mut updates)?;
        self.stream.input_finished();
        self.drain(false, &mut updates)?;
        updates.extend(self.utterance.finalize());
        Ok(updates)
    }

    fn take_accepted(&mut self) -> Vec<AcceptedText> {
        self.utterance.take_accepted()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lcrt_core::CaptionStatus;

    #[test]
    #[ignore = "requires the pinned speech pack"]
    fn real_native_stop_is_idempotent_and_restart_has_fresh_language_state() {
        let root = std::env::var_os("LCRT_TEST_STREAMING_MODEL_DIR")
            .expect("set LCRT_TEST_STREAMING_MODEL_DIR for the native gate");
        for language in [None, Some(Language::Japanese), Some(Language::Vietnamese)] {
            let mut speech = StreamingTranscriber::new(Path::new(&root), language).unwrap();
            let chunk = || AudioChunk::new(vec![0.0; 3_200], RATE, 1).unwrap();
            speech.push_audio(chunk()).unwrap();
            speech.finish().unwrap();
            assert!(speech.finish().unwrap().is_empty());
            assert!(
                speech
                    .push_audio(chunk())
                    .unwrap_err()
                    .to_string()
                    .contains("session has stopped")
            );
            drop(speech);
            let mut restarted = StreamingTranscriber::new(Path::new(&root), language).unwrap();
            assert_eq!(
                restarted.stream.get_option(LANGUAGE_OPTION),
                language.map_or(AUTO_LANGUAGE, Language::code)
            );
            restarted.push_audio(chunk()).unwrap();
            restarted.finish().unwrap();
        }
    }

    #[test]
    fn unicode_partials_replace_without_duplication_then_finalize_once() {
        let mut utterance = Utterance::default();
        assert_eq!(
            utterance.partial("今日は").unwrap().unwrap().text(),
            "今日は"
        );
        assert!(utterance.partial("今日は").unwrap().is_none());
        assert_eq!(
            utterance.partial("今日は新しい").unwrap().unwrap().text(),
            "今日は新しい"
        );
        assert_eq!(
            utterance
                .partial("今日は新しいプロジェクト")
                .unwrap()
                .unwrap()
                .text(),
            "今日は新しいプロジェクト"
        );
        let final_update = utterance.finalize().unwrap();
        assert_eq!(final_update.text(), "今日は新しいプロジェクト");
        assert_eq!(final_update.status(), CaptionStatus::Final);
        assert!(utterance.finalize().is_none());
        assert_eq!(
            utterance.partial("một dự án mới").unwrap().unwrap().text(),
            "một dự án mới"
        );
    }

    #[test]
    fn korean_keeps_its_word_spaces_and_other_languages_keep_the_engine_text() {
        let tokens = |list: &[&str]| list.iter().map(|t| (*t).to_owned()).collect::<Vec<_>>();
        assert_eq!(
            spoken_text(
                "이제과학적데이터가".into(),
                &tokens(&[
                    " 이제", " ", "과", "학", "적", " ", "데", "이", "터", "가", " "
                ]),
            ),
            "이제 과학적 데이터가"
        );
        assert_eq!(
            spoken_text(
                "多くの場合、".into(),
                &tokens(&[" ", "多", "く", "の", " ", "場", "合", "、"])
            ),
            "多くの場合、"
        );
    }

    #[test]
    fn only_finished_utterances_are_accepted_once_in_order() {
        let mut utterance = Utterance::default();
        utterance.partial("một dự án cũ").unwrap();
        // A replaceable hypothesis is not part of the transcript.
        assert!(utterance.take_accepted().is_empty());
        utterance.partial("một dự án mới").unwrap();
        utterance.finalize().unwrap();
        // An endpoint without speech accepts nothing.
        assert!(utterance.finalize().is_none());
        utterance.partial("今日は").unwrap();
        utterance.finalize().unwrap();
        let source = |segment, text: &str| AcceptedText {
            segment,
            lane: CaptionLane::Source,
            text: text.to_owned(),
            after_gap: false,
        };
        assert_eq!(
            utterance.take_accepted(),
            [source(1, "một dự án mới"), source(2, "今日は")]
        );
        assert!(utterance.take_accepted().is_empty());
    }

    #[test]
    fn revised_partial_and_endpoint_do_not_append_previous_hypotheses() {
        let mut utterance = Utterance::default();
        utterance.partial("một dự án cũ").unwrap();
        assert_eq!(
            utterance.partial("một dự án mới").unwrap().unwrap().text(),
            "một dự án mới"
        );
        assert_eq!(utterance.finalize().unwrap().text(), "một dự án mới");
        assert!(utterance.partial("").unwrap().is_none());
        assert!(utterance.partial(&"a".repeat(MAX_TEXT_BYTES + 1)).is_err());
    }

    #[test]
    fn text_already_shown_is_stable_so_its_sentences_can_be_translated() {
        let mut utterance = Utterance::default();
        let first = utterance.partial("Xin chào.").unwrap().unwrap();
        assert_eq!(first.stable_text(), "");
        let second = utterance.partial("Xin chào. Tôi là").unwrap().unwrap();
        assert_eq!(second.text(), "Xin chào. Tôi là");
        assert_eq!(second.stable_text(), "Xin chào.");
        // A hypothesis that was rewritten after all promises nothing.
        let revised = utterance.partial("Chào bạn").unwrap().unwrap();
        assert_eq!(revised.stable_text(), "");
    }

    #[test]
    fn missing_and_same_size_corrupt_model_fail_actionably() {
        let directory =
            std::env::temp_dir().join(format!("lcrt-speech-integrity-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join("model");
        let expected = format!("{:x}", Sha256::digest(b"good"));
        assert!(
            verify(&path, 4, &expected)
                .unwrap_err()
                .to_string()
                .contains("Reinstall LILOPOP")
        );
        fs::write(&path, b"good").unwrap();
        verify(&path, 4, &expected).unwrap();
        fs::write(&path, b"evil").unwrap();
        assert!(verify(&path, 4, &expected).is_err());
        fs::remove_dir_all(directory).unwrap();
    }
}
