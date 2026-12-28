//! The translation lane strip: one chip per lane and an add button.
//!
//! Clicking a chip shows or hides its lane, which is presentation only.
//! Each chip's menu shows another language in its lane, and pauses, resumes
//! or removes its target. The add button adds a target. Captions keep
//! running, except that offline speech restarts for a new spoken language.

use std::rc::Rc;

use gtk::{gio, glib, prelude::*};
use lcrt_core::{CaptionLane, Language, LanguageSelection, TargetStatus, TranslationTargets};
use libadwaita as adw;

use crate::presentation::{LaneLayout, LaneRow};

/// What the user asked the strip to do.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LaneAction {
    /// Show a hidden lane or hide a shown one.
    Toggle(CaptionLane),
    Pause(Language),
    Resume(Language),
    Remove(Language),
    Add(Language),
    /// Translate a target's lane into another language, or show a
    /// translation in place of the source lane.
    Change(CaptionLane, Language),
    /// Name the language being spoken.
    Speak(LanguageSelection),
}

/// One lane's chip. It is kept while its lane exists, so keyboard focus
/// stays on it as its state changes.
struct Chip {
    lane: CaptionLane,
    button: adw::SplitButton,
    label: gtk::Label,
    paused: gtk::Image,
}

pub(crate) struct LaneControls {
    pub(crate) root: gtk::Box,
    chips: std::cell::RefCell<Vec<Chip>>,
    add: gtk::MenuButton,
    /// Its state is the spoken language, which the menu marks.
    speak: gio::SimpleAction,
    on_action: Rc<dyn Fn(LaneAction)>,
}

/// The parameter naming a lane in the strip's actions.
fn lane_parameter(lane: CaptionLane) -> String {
    match lane {
        CaptionLane::Source => "source".to_owned(),
        CaptionLane::Target(language) => language.code().to_owned(),
    }
}

/// The action `name` asks for on `lane`; only showing and hiding apply to
/// the source lane.
fn lane_action(name: &str, lane: CaptionLane) -> Option<LaneAction> {
    match (name, lane) {
        ("toggle", lane) => Some(LaneAction::Toggle(lane)),
        ("pause", CaptionLane::Target(language)) => Some(LaneAction::Pause(language)),
        ("resume", CaptionLane::Target(language)) => Some(LaneAction::Resume(language)),
        ("remove", CaptionLane::Target(language)) => Some(LaneAction::Remove(language)),
        ("add", CaptionLane::Target(language)) => Some(LaneAction::Add(language)),
        _ => None,
    }
}

/// The parameter for a spoken language that is detected.
const AUTO: &str = "auto";

fn spoken_parameter(spoken: LanguageSelection) -> &'static str {
    spoken.language().map_or(AUTO, Language::code)
}

fn parse_spoken(parameter: &str) -> Option<LanguageSelection> {
    match parameter {
        AUTO => Some(LanguageSelection::Auto),
        code => Language::from_code(code).map(LanguageSelection::Language),
    }
}

/// The parameter for showing `language` in `lane`.
fn change_parameter(lane: CaptionLane, language: Language) -> String {
    format!("{} {}", lane_parameter(lane), language.code())
}

fn parse_change(parameter: &str) -> Option<(CaptionLane, Language)> {
    let (lane, language) = parameter.split_once(' ')?;
    Some((parse_lane(lane)?, Language::from_code(language)?))
}

/// The targets once `language` is shown in `lane`, if it can be.
pub(crate) fn changed_targets(
    targets: TranslationTargets,
    lane: CaptionLane,
    language: Language,
    spoken: LanguageSelection,
) -> Option<TranslationTargets> {
    match lane {
        CaptionLane::Source => targets.with_leading(language, spoken.language()),
        CaptionLane::Target(old) => targets.with_replaced(old, language, spoken.language()),
    }
}

fn parse_lane(parameter: &str) -> Option<CaptionLane> {
    match parameter {
        "source" => Some(CaptionLane::Source),
        code => Language::from_code(code).map(CaptionLane::Target),
    }
}

impl LaneControls {
    pub(crate) fn new(on_action: impl Fn(LaneAction) + 'static) -> Rc<Self> {
        let root = gtk::Box::new(gtk::Orientation::Horizontal, 4);
        root.update_property(&[gtk::accessible::Property::Label("Caption lanes")]);
        let add = gtk::MenuButton::builder()
            .icon_name("list-add-symbolic")
            .tooltip_text("Add a translation language")
            .build();
        add.update_property(&[gtk::accessible::Property::Label(
            "Add a translation language",
        )]);
        root.append(&add);
        let controls = Rc::new(Self {
            root,
            chips: std::cell::RefCell::new(Vec::new()),
            add,
            speak: gio::SimpleAction::new_stateful(
                "speak",
                Some(glib::VariantTy::STRING),
                &AUTO.to_variant(),
            ),
            on_action: Rc::new(on_action),
        });
        controls.install_actions();
        controls
    }

    /// The `lane.*` actions the chip menus and the add menu invoke.
    fn install_actions(self: &Rc<Self>) {
        let group = gio::SimpleActionGroup::new();
        for name in ["toggle", "pause", "resume", "remove", "add"] {
            let action = gio::SimpleAction::new(name, Some(glib::VariantTy::STRING));
            let on_action = Rc::clone(&self.on_action);
            action.connect_activate(move |_, parameter| {
                if let Some(action) = parameter
                    .and_then(glib::Variant::str)
                    .and_then(parse_lane)
                    .and_then(|lane| lane_action(name, lane))
                {
                    on_action(action);
                }
            });
            group.add_action(&action);
        }
        let change = gio::SimpleAction::new("change", Some(glib::VariantTy::STRING));
        let on_action = Rc::clone(&self.on_action);
        change.connect_activate(move |_, parameter| {
            if let Some((lane, language)) = parameter
                .and_then(glib::Variant::str)
                .and_then(parse_change)
            {
                on_action(LaneAction::Change(lane, language));
            }
        });
        group.add_action(&change);
        let on_action = Rc::clone(&self.on_action);
        self.speak.connect_activate(move |_, parameter| {
            if let Some(spoken) = parameter
                .and_then(glib::Variant::str)
                .and_then(parse_spoken)
            {
                on_action(LaneAction::Speak(spoken));
            }
        });
        group.add_action(&self.speak);
        self.root.insert_action_group("lane", Some(&group));
    }

    /// Shows a chip for every lane of `layout`, in its order, then the add
    /// button with the languages that can be added. `running` enables
    /// pausing and resuming, which only a running session can do; without
    /// `editable` (while a session starts) targets can't be added, changed
    /// or removed either.
    pub(crate) fn update(
        &self,
        layout: &LaneLayout,
        targets: TranslationTargets,
        spoken: LanguageSelection,
        running: bool,
        editable: bool,
    ) {
        let lanes: Vec<(CaptionLane, &LaneRow)> = layout
            .source
            .iter()
            .map(|row| (CaptionLane::Source, row))
            .chain(
                layout
                    .targets
                    .iter()
                    .map(|(language, row)| (CaptionLane::Target(*language), row)),
            )
            .collect();
        self.speak.set_state(&spoken_parameter(spoken).to_variant());
        let mut chips = self.chips.borrow_mut();
        // Chips of lanes that are gone go; the others are kept for focus.
        chips.retain(|chip| {
            let keep = lanes.iter().any(|(lane, _)| *lane == chip.lane);
            if !keep {
                self.root.remove(&chip.button);
            }
            keep
        });
        let visible = lanes.iter().filter(|(_, row)| row.visible).count();
        // A translation session always keeps one target.
        let removable = editable && layout.targets.len() > 1;
        let mut previous: Option<gtk::Widget> = None;
        for (lane, row) in &lanes {
            let index = match chips.iter().position(|chip| chip.lane == *lane) {
                Some(index) => index,
                None => {
                    chips.push(self.chip(*lane));
                    chips.len() - 1
                }
            };
            let chip = &chips[index];
            self.root
                .reorder_child_after(&chip.button, previous.as_ref());
            previous = Some(chip.button.clone().upcast());
            present(chip, row, visible == 1 && row.visible);
            chip.button.set_menu_model(Some(&lane_menu(
                *lane, row, targets, spoken, removable, running, editable,
            )));
        }
        self.root.reorder_child_after(&self.add, previous.as_ref());
        let menu = gio::Menu::new();
        let addable = targets.addable(spoken.language());
        for language in &addable {
            menu.append(
                Some(language.label()),
                Some(&format!("lane.add::{}", language.code())),
            );
        }
        self.add.set_menu_model(Some(&menu));
        let full = addable.is_empty();
        self.add.set_sensitive(editable && !full);
        self.add.set_tooltip_text(Some(if !editable {
            "Languages can be added once captions have started."
        } else if full {
            "Maximum 2 translation languages."
        } else {
            "Add a translation language"
        }));
    }

    fn chip(&self, lane: CaptionLane) -> Chip {
        let label = gtk::Label::new(None);
        let paused = gtk::Image::from_icon_name("media-playback-pause-symbolic");
        let content = gtk::Box::new(gtk::Orientation::Horizontal, 4);
        content.append(&label);
        content.append(&paused);
        let button = adw::SplitButton::builder().child(&content).build();
        button.add_css_class("lane-chip");
        let on_action = Rc::clone(&self.on_action);
        button.connect_clicked(move |_| on_action(LaneAction::Toggle(lane)));
        self.root.append(&button);
        Chip {
            lane,
            button,
            label,
            paused,
        }
    }
}

/// Shows one lane's state on its chip.
fn present(chip: &Chip, row: &LaneRow, last_visible: bool) {
    chip.label.set_text(&row.badge);
    let paused = is_paused(row);
    chip.paused.set_visible(paused);
    if row.visible {
        chip.button.remove_css_class("hidden-lane");
    } else {
        chip.button.add_css_class("hidden-lane");
    }
    let name = match chip.lane {
        CaptionLane::Source => "Original speech".to_owned(),
        CaptionLane::Target(language) => language.label().to_owned(),
    };
    let tooltip = if last_visible {
        format!("{name} — shown. At least one lane stays visible.")
    } else if row.visible {
        format!("{name} — shown. Click to hide.")
    } else {
        format!("{name} — hidden. Click to show.")
    };
    chip.button.set_tooltip_text(Some(&tooltip));
    chip.button
        .set_dropdown_tooltip(&format!("{name} — change language"));
    chip.button
        .update_property(&[gtk::accessible::Property::Label(&format!(
            "{name} lane, {}{}",
            if row.visible { "shown" } else { "hidden" },
            if paused { ", paused" } else { "" }
        ))]);
}

fn is_paused(row: &LaneRow) -> bool {
    matches!(
        row.status,
        Some(TargetStatus::Paused | TargetStatus::Failed)
    )
}

/// The languages one lane can show instead, then what else its target can do.
fn lane_menu(
    lane: CaptionLane,
    row: &LaneRow,
    targets: TranslationTargets,
    spoken: LanguageSelection,
    removable: bool,
    running: bool,
    editable: bool,
) -> gio::Menu {
    let menu = gio::Menu::new();
    let languages = gio::Menu::new();
    for language in Language::ALL {
        if changed_targets(targets, lane, language, spoken).is_some() {
            languages.append_item(&menu_item(
                language.label(),
                "lane.change",
                editable.then(|| change_parameter(lane, language)),
            ));
        }
    }
    let CaptionLane::Target(language) = lane else {
        if languages.n_items() == 0 {
            languages.append_item(&menu_item(
                "Remove a translation first",
                "lane.change",
                None,
            ));
        }
        menu.append_section(Some("Replace with translation"), &languages);
        let speech = gio::Menu::new();
        for choice in std::iter::once(LanguageSelection::Auto)
            .chain(Language::ALL.into_iter().map(LanguageSelection::Language))
        {
            speech.append_item(&menu_item(
                choice.label(),
                "lane.speak",
                Some(spoken_parameter(choice).to_owned()),
            ));
        }
        let more = gio::Menu::new();
        more.append_submenu(Some("Spoken language"), &speech);
        menu.append_section(None, &more);
        return menu;
    };
    menu.append_section(Some("Change to"), &languages);
    let target = gio::Menu::new();
    let code = language.code().to_owned();
    if running {
        let (label, action) = if is_paused(row) {
            ("Resume translation", "lane.resume")
        } else {
            ("Pause translation", "lane.pause")
        };
        target.append_item(&menu_item(label, action, Some(code.clone())));
    }
    target.append_item(&menu_item(
        "Remove language",
        "lane.remove",
        removable.then_some(code),
    ));
    menu.append_section(None, &target);
    menu
}

/// A menu item for `action`; without a parameter it is shown disabled.
fn menu_item(label: &str, action: &str, parameter: Option<String>) -> gio::MenuItem {
    let item = gio::MenuItem::new(Some(label), None);
    // An item with an action nobody provides is shown insensitive.
    match parameter {
        Some(parameter) => {
            item.set_action_and_target_value(Some(action), Some(&parameter.to_variant()));
        }
        None => item.set_action_and_target_value(Some("lane.unavailable"), None),
    }
    item
}

#[cfg(test)]
mod tests {
    use lcrt_core::{CaptionLane, Language, LanguageSelection, TranslationTargets};

    use super::{
        LaneAction, change_parameter, changed_targets, lane_action, lane_parameter, parse_change,
        parse_lane, parse_spoken, spoken_parameter,
    };

    #[test]
    fn lane_parameters_name_every_lane_unambiguously() {
        for lane in std::iter::once(CaptionLane::Source)
            .chain(Language::ALL.into_iter().map(CaptionLane::Target))
        {
            assert_eq!(parse_lane(&lane_parameter(lane)), Some(lane));
        }
        assert_eq!(parse_lane("xx"), None);
    }

    #[test]
    fn language_choices_survive_the_menu_and_malformed_ones_are_ignored() {
        let japanese = Language::Japanese;
        for lane in [CaptionLane::Source, CaptionLane::Target(Language::English)] {
            assert_eq!(
                parse_change(&change_parameter(lane, japanese)),
                Some((lane, japanese))
            );
        }
        for spoken in [
            LanguageSelection::Auto,
            LanguageSelection::Language(japanese),
        ] {
            assert_eq!(parse_spoken(spoken_parameter(spoken)), Some(spoken));
        }
        for malformed in ["", "en", "en xx", "xx en"] {
            assert_eq!(parse_change(malformed), None);
        }
    }

    #[test]
    fn a_lane_changes_language_in_place_and_never_repeats_another() {
        use Language::{English, French, Japanese, Vietnamese};
        let auto = LanguageSelection::Auto;
        let one = TranslationTargets::resolve(Some(English), None, None);
        let two = TranslationTargets::resolve(Some(English), Some(Japanese), None);
        let order = |targets: Option<TranslationTargets>| {
            targets.map(|targets| targets.iter().collect::<Vec<_>>())
        };
        // A translation shown instead of the source goes where it was: on top.
        assert_eq!(
            order(changed_targets(one, CaptionLane::Source, French, auto)),
            Some(vec![French, English])
        );
        assert_eq!(
            changed_targets(two, CaptionLane::Source, French, auto),
            None
        );
        let english = CaptionLane::Target(English);
        assert_eq!(
            order(changed_targets(two, english, French, auto)),
            Some(vec![French, Japanese])
        );
        assert_eq!(changed_targets(two, english, Japanese, auto), None);
        assert_eq!(changed_targets(two, english, English, auto), None);
        let spoken = LanguageSelection::Language(Vietnamese);
        assert_eq!(changed_targets(two, english, Vietnamese, spoken), None);
    }

    #[test]
    fn the_source_lane_is_never_paused_removed_or_added() {
        let source = CaptionLane::Source;
        assert_eq!(
            lane_action("toggle", source),
            Some(LaneAction::Toggle(source))
        );
        for name in ["pause", "resume", "remove", "add"] {
            assert_eq!(lane_action(name, source), None);
        }
        let english = CaptionLane::Target(Language::English);
        assert_eq!(
            lane_action("pause", english),
            Some(LaneAction::Pause(Language::English))
        );
    }
}
