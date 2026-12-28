//! Transcribes WAV files with the built-in model, for accuracy measurements.
//!
//! Usage: transcribe <model-directory> <language|auto> <audio.wav>...
//!
//! Prints one line per file: its finished captions, joined by spaces.
use std::{error::Error, path::Path};

use lcrt_core::{AudioChunk, CaptionStatus, Language, Transcriber};
use lcrt_stt_sherpa::StreamingTranscriber;

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let root = arguments.next().ok_or("missing model directory")?;
    let code = arguments.next().ok_or("missing language")?;
    let language = Language::ALL
        .into_iter()
        .find(|language| language.code() == code);
    if language.is_none() && code != "auto" {
        return Err("unsupported language".into());
    }
    for path in arguments {
        let mut reader = hound::WavReader::open(&path)?;
        let format = reader.spec();
        let samples: Vec<f32> = reader
            .samples::<i16>()
            .map(|sample| sample.map(|value| f32::from(value) / 32_768.0))
            .collect::<Result<_, _>>()?;
        let mut speech = StreamingTranscriber::new(Path::new(&root), language)?;
        let mut updates = Vec::new();
        // PipeWire delivers about 20 ms at a time.
        let step = format.sample_rate as usize / 50 * usize::from(format.channels);
        for chunk in samples.chunks(step) {
            updates.extend(speech.push_audio(AudioChunk::new(
                chunk.to_vec(),
                format.sample_rate,
                format.channels,
            )?)?);
        }
        updates.extend(speech.finish()?);
        let captions: Vec<_> = updates
            .iter()
            .filter(|update| update.status() == CaptionStatus::Final)
            .map(|update| update.text())
            .collect();
        println!("{}", captions.join(" "));
    }
    Ok(())
}
