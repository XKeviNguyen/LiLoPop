//! The error banner of the caption window: which error it shows, and what
//! takes its place once that error is over.
//!
//! The controller, a running session's threads and the settings all report
//! here, so only this module knows what is on screen. The window's own errors,
//! such as a history problem, are not tracked: it keeps those itself when this
//! clears the banner.

use std::sync::{Arc, Mutex};

use lcrt_core::Language;
use lcrt_ui_gtk::GtkCaptionSink;

use crate::controller::notify_ui;

/// What the banner shows.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum Showing {
    #[default]
    Nothing,
    /// That settings are not saved.
    Unsaved,
    /// The newest failure of a translation language.
    Lane,
    /// An error that stays until another replaces it or a session starts.
    Other,
}

/// A change of the banner.
#[derive(Debug, Eq, PartialEq)]
enum Change {
    Show {
        message: String,
        /// Settings can fix it.
        needs_settings: bool,
    },
    Clear,
}

/// The errors that still hold, and which one is on screen.
#[derive(Default)]
struct Errors {
    showing: Showing,
    /// Why settings are not saved, until they are.
    unsaved: Option<String>,
    /// The session's languages that stopped, the newest last.
    lanes: Vec<(Language, String)>,
    /// Counts sessions, so a late report of an earlier one is ignored.
    session: u64,
}

impl Errors {
    fn show(&mut self, showing: Showing, message: String) -> Option<Change> {
        self.showing = showing;
        Some(Change::Show {
            message,
            needs_settings: false,
        })
    }

    /// Shows the newest error that still holds, or nothing.
    fn fall_back(&mut self) -> Option<Change> {
        if let Some((_, message)) = self.lanes.last() {
            let message = message.clone();
            self.show(Showing::Lane, message)
        } else if let Some(message) = self.unsaved.clone() {
            self.show(Showing::Unsaved, message)
        } else {
            self.showing = Showing::Nothing;
            Some(Change::Clear)
        }
    }

    fn save_failed(&mut self, message: String) -> Option<Change> {
        self.unsaved = Some(message.clone());
        self.show(Showing::Unsaved, message)
    }

    fn saved(&mut self) -> Option<Change> {
        self.unsaved = None;
        if self.showing != Showing::Unsaved {
            return None;
        }
        self.showing = Showing::Nothing;
        Some(Change::Clear)
    }

    /// A new session retires the last one's errors, but not the warning that
    /// settings are not saved.
    fn session_started(&mut self) -> Option<Change> {
        self.session += 1;
        self.lanes.clear();
        self.fall_back()
    }

    fn lane_failed(&mut self, session: u64, target: Language, message: String) -> Option<Change> {
        if session != self.session {
            return None;
        }
        self.lanes.retain(|(language, _)| *language != target);
        self.lanes.push((target, message.clone()));
        self.show(Showing::Lane, message)
    }

    /// `target` translates again or is gone.
    fn lane_retired(&mut self, session: u64, target: Language) -> Option<Change> {
        let before = self.lanes.len();
        if session == self.session {
            self.lanes.retain(|(language, _)| *language != target);
        }
        if self.lanes.len() == before || self.showing != Showing::Lane {
            return None;
        }
        self.fall_back()
    }
}

#[derive(Clone)]
pub(crate) struct ErrorBanner {
    errors: Arc<Mutex<Errors>>,
    sink: GtkCaptionSink,
}

impl ErrorBanner {
    pub(crate) fn new(sink: GtkCaptionSink) -> Self {
        Self {
            errors: Arc::default(),
            sink,
        }
    }

    fn change(&self, change: impl FnOnce(&mut Errors) -> Option<Change>) {
        let Ok(mut errors) = self.errors.lock() else {
            return;
        };
        // Sent while locked, so the window gets changes in their order.
        match change(&mut errors) {
            None => {}
            Some(Change::Clear) => notify_ui(self.sink.clear_error()),
            Some(Change::Show {
                message,
                needs_settings: true,
            }) => notify_ui(self.sink.show_settings_error(message)),
            Some(Change::Show { message, .. }) => notify_ui(self.sink.show_error(message)),
        }
    }

    /// Shows an error, replacing whatever was shown.
    pub(crate) fn show(&self, message: impl Into<String>, needs_settings: bool) {
        self.change(|errors| {
            errors.showing = Showing::Other;
            Some(Change::Show {
                message: message.into(),
                needs_settings,
            })
        });
    }

    pub(crate) fn save_failed(&self, message: String) {
        self.change(|errors| errors.save_failed(message));
    }

    pub(crate) fn saved(&self) {
        self.change(Errors::saved);
    }

    /// Whether the last settings are not saved.
    pub(crate) fn unsaved(&self) -> bool {
        self.errors
            .lock()
            .is_ok_and(|errors| errors.unsaved.is_some())
    }

    #[cfg(test)]
    pub(crate) fn shows_unsaved(&self) -> bool {
        self.errors.lock().unwrap().showing == Showing::Unsaved
    }

    /// Starts a session's reports about its languages.
    pub(crate) fn session_started(&self) -> LaneErrors {
        self.change(Errors::session_started);
        LaneErrors {
            session: self.errors.lock().map_or(0, |errors| errors.session),
            banner: self.clone(),
        }
    }
}

/// Reports the failures of one session's translation languages. A language
/// that recovers or is removed retires its failure, so the banner never
/// reports a lane that works again.
#[derive(Clone)]
pub(crate) struct LaneErrors {
    session: u64,
    banner: ErrorBanner,
}

impl LaneErrors {
    pub(crate) fn failed(&self, target: Language, message: String) {
        self.banner
            .change(|errors| errors.lane_failed(self.session, target, message));
    }

    pub(crate) fn retire(&self, target: Language) {
        self.banner
            .change(|errors| errors.lane_retired(self.session, target));
    }
}

#[cfg(test)]
mod tests {
    use lcrt_core::Language::{English, German, Vietnamese};

    use super::*;

    /// Errors together with the banner they produce.
    #[derive(Default)]
    struct Screen {
        errors: Errors,
        banner: Option<String>,
    }

    impl Screen {
        fn after(&mut self, change: impl FnOnce(&mut Errors) -> Option<Change>) -> Option<&str> {
            match change(&mut self.errors) {
                None => {}
                Some(Change::Clear) => self.banner = None,
                Some(Change::Show { message, .. }) => self.banner = Some(message),
            }
            self.banner.as_deref()
        }
        fn fails(&mut self, target: Language, message: &str) {
            let session = self.errors.session;
            let shown = self.after(|e| e.lane_failed(session, target, message.to_owned()));
            assert_eq!(shown, Some(message));
        }
        fn recovers(&mut self, target: Language) -> Option<&str> {
            let session = self.errors.session;
            self.after(|e| e.lane_retired(session, target))
        }
        fn unsaved(&mut self) {
            let shown = self.after(|e| e.save_failed("unsaved".to_owned()));
            assert_eq!(shown, Some("unsaved"));
        }
        fn other(&mut self) {
            self.after(|e| e.show(Showing::Other, "other".to_owned()));
        }
    }

    #[test]
    fn a_lane_failure_is_retired_when_the_lane_recovers_or_goes() {
        let mut screen = Screen::default();
        screen.fails(Vietnamese, "vi stopped");
        screen.fails(English, "en stopped");
        // A target that never failed leaves the banner alone.
        assert_eq!(screen.recovers(German), Some("en stopped"));
        // English recovers: the banner goes back to Vietnamese's failure.
        assert_eq!(screen.recovers(English), Some("vi stopped"));
        assert_eq!(screen.recovers(Vietnamese), None);
    }

    #[test]
    fn an_error_is_cleared_only_by_what_it_is_about() {
        let mut screen = Screen::default();
        screen.fails(English, "en stopped");
        screen.other();
        assert_eq!(screen.recovers(English), Some("other"));
        screen.unsaved();
        screen.other();
        assert_eq!(screen.after(Errors::saved), Some("other"));
        screen.unsaved();
        screen.fails(English, "en stopped");
        assert_eq!(screen.after(Errors::saved), Some("en stopped"));
        assert_eq!(screen.recovers(English), None, "the settings are saved");
    }

    #[test]
    fn the_unsaved_warning_comes_back_until_settings_are_saved() {
        let mut screen = Screen::default();
        screen.unsaved();
        screen.fails(English, "en stopped");
        assert_eq!(screen.recovers(English), Some("unsaved"));
        screen.other();
        assert_eq!(screen.after(Errors::session_started), Some("unsaved"));
        assert_eq!(screen.after(Errors::saved), None);
    }

    #[test]
    fn a_new_session_retires_the_last_ones_errors_and_late_reports() {
        let mut screen = Screen::default();
        let old = screen.errors.session;
        screen.fails(English, "en stopped");
        assert_eq!(screen.after(Errors::session_started), None);
        let late = |e: &mut Errors| e.lane_failed(old, German, "late".to_owned());
        assert_eq!(screen.after(late), None);
        screen.fails(English, "en stopped again");
        assert_eq!(
            screen.after(|e| e.lane_retired(old, English)),
            Some("en stopped again")
        );
    }
}
