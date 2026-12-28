//! Which speech model Offline Captions load.
//!
//! LILOPOP is installed with one streaming model for every language it
//! offers, so Offline Captions work without any setup. A custom Whisper model
//! is optional and chosen in Settings.

use lcrt_core::Language;
use std::path::{Path, PathBuf};

/// The selected offline speech model. Custom selections are Whisper models.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum SpeechModel {
    Whisper {
        path: PathBuf,
        language: Option<String>,
    },
    Streaming {
        root: PathBuf,
        /// `None` recognizes the language automatically.
        language: Option<Language>,
    },
}

/// The model to load: a Whisper model given for this run, else the user's
/// custom one, else the built-in streaming model. A missing custom model is
/// reported, never silently replaced.
pub(crate) fn speech_model(
    run_override: Option<&Path>,
    custom: Option<&Path>,
    built_in: Option<&Path>,
    language: Option<Language>,
) -> Result<SpeechModel, MissingModel> {
    let (path, missing) = match (run_override, custom) {
        (Some(path), _) => (path, MissingModel::RunOverride),
        (None, Some(path)) => (path, MissingModel::Custom),
        (None, None) => {
            return built_in
                .filter(|root| root.is_dir())
                .map(|root| SpeechModel::Streaming {
                    root: root.to_owned(),
                    language,
                })
                .ok_or(MissingModel::BuiltIn);
        }
    };
    if !path.is_file() {
        return Err(missing);
    }
    Ok(SpeechModel::Whisper {
        path: path.to_owned(),
        language: language.map(|language| language.code().to_owned()),
    })
}

/// Where the package installs the built-in model, found from the executable
/// so that an unpacked or relocated installation works too:
/// `<prefix>/bin/lcrt` uses `<prefix>/share/lcrt/models`.
pub(crate) fn built_in_model(executable: &Path) -> Option<PathBuf> {
    Some(executable.parent()?.parent()?.join("share/lcrt/models"))
}

/// Why Offline Captions can't load a model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum MissingModel {
    BuiltIn,
    Custom,
    RunOverride,
}

impl MissingModel {
    /// What to tell the user.
    pub(crate) fn message(&self) -> &'static str {
        match self {
            Self::BuiltIn => {
                "LILOPOP's built-in speech model is missing. Reinstall LILOPOP to use Offline Captions."
            }
            Self::Custom => {
                "The custom speech model can't be found. Choose it again in Settings, or turn off \
                 the custom model to use the built-in one."
            }
            Self::RunOverride => "The model given by --model or LCRT_MODEL_PATH can't be found.",
        }
    }

    /// Whether Settings can fix it.
    pub(crate) fn needs_settings(&self) -> bool {
        matches!(self, Self::Custom)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::{Path, PathBuf},
    };

    use lcrt_core::Language;

    use super::{MissingModel, SpeechModel, built_in_model, speech_model};

    fn scratch(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("lcrt-models-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        directory
    }

    #[test]
    fn every_language_and_auto_use_the_built_in_streaming_model() {
        let root = scratch("built-in");
        for language in Language::ALL.map(Some).into_iter().chain([None]) {
            assert_eq!(
                speech_model(None, None, Some(&root), language),
                Ok(SpeechModel::Streaming {
                    root: root.clone(),
                    language,
                })
            );
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_chosen_whisper_model_wins_and_the_one_for_this_run_wins_over_settings() {
        let root = scratch("custom");
        let (run, custom) = (root.join("run.bin"), root.join("custom.bin"));
        fs::write(&run, b"run").unwrap();
        fs::write(&custom, b"custom").unwrap();
        let whisper = |path: &Path, language: Option<&str>| {
            Ok(SpeechModel::Whisper {
                path: path.to_owned(),
                language: language.map(str::to_owned),
            })
        };
        assert_eq!(
            speech_model(None, Some(&custom), Some(&root), Some(Language::Japanese)),
            whisper(&custom, Some("ja"))
        );
        assert_eq!(
            speech_model(Some(&run), Some(&custom), Some(&root), None),
            whisper(&run, None)
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_built_in_model_is_found_beside_the_installed_executable() {
        assert_eq!(
            built_in_model(Path::new("/usr/bin/lcrt")),
            Some(PathBuf::from("/usr/share/lcrt/models"))
        );
        assert_eq!(
            built_in_model(Path::new("/opt/lcrt/bin/lcrt")),
            Some(PathBuf::from("/opt/lcrt/share/lcrt/models"))
        );
        assert_eq!(built_in_model(Path::new("lcrt")), None);
    }

    #[test]
    fn a_missing_model_is_reported_not_replaced() {
        let root = scratch("problems");
        let missing = root.join("missing.bin");
        for built_in in [None, Some(missing.as_path())] {
            assert_eq!(
                speech_model(None, None, built_in, None),
                Err(MissingModel::BuiltIn)
            );
        }
        assert_eq!(
            speech_model(None, Some(&missing), Some(&root), None),
            Err(MissingModel::Custom)
        );
        assert_eq!(
            speech_model(Some(&missing), None, Some(&root), None),
            Err(MissingModel::RunOverride)
        );
        assert!(MissingModel::Custom.needs_settings());
        assert!(!MissingModel::BuiltIn.needs_settings());
        fs::remove_dir_all(root).unwrap();
    }
}
