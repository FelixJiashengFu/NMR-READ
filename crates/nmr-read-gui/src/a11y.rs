//! Shared WCAG 2.2 + AccessKit accessibility primitives for NMR-READ Studio:
//! - Dark-theme contrast tokens, target sizing (>= 24x24 CSS px), focus rings,
//!   non-color error prefixes, and hover/focus tooltips dismissible with Escape.
//! - Programmatic AccessKit accessible names for compact controls, contextual
//!   table-row labels, and deduplicated live-region status/alert banners.

use egui::accesskit::{Live, Role};
use egui::{
    Color32, Id, InnerResponse, Rect, Response, Sense, Stroke, StrokeKind, Tooltip, Ui, Vec2,
    WidgetText,
};
use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;

pub const PANEL_FILL: Color32 = Color32::from_rgb(17, 25, 36);
pub const WINDOW_FILL: Color32 = Color32::from_rgb(24, 35, 49);
pub const EXTREME_BG: Color32 = Color32::from_rgb(11, 18, 28);
pub const FAINT_BG: Color32 = Color32::from_rgb(23, 34, 48);

pub const INACTIVE_BG_FILL: Color32 = Color32::from_rgb(39, 56, 75);
pub const HOVERED_BG_FILL: Color32 = Color32::from_rgb(47, 78, 100);
pub const ACTIVE_BG_FILL: Color32 = Color32::from_rgb(30, 68, 92);
pub const SELECTION_BG_FILL: Color32 = Color32::from_rgb(21, 87, 112);

/// Control borders chosen for >= 3.00:1 WCAG 2.2 SC 1.4.11 contrast against
/// both `PANEL_FILL` and `WINDOW_FILL`.
pub const INACTIVE_BORDER: Color32 = Color32::from_rgb(114, 136, 160);
pub const HOVERED_BORDER: Color32 = Color32::from_rgb(124, 198, 228);
pub const ACTIVE_BORDER: Color32 = Color32::from_rgb(154, 224, 248);
pub const SELECTION_STROKE: Color32 = Color32::from_rgb(121, 222, 245);
pub const FOCUS_RING_COLOR: Color32 = Color32::from_rgb(121, 222, 245);

/// Minimum interactive target size under WCAG 2.2 SC 2.5.8 (24x24 CSS px).
pub const MIN_TARGET_SIZE: Vec2 = egui::vec2(24.0, 24.0);

/// Apply the NMR-READ Studio dark theme with WCAG 2.2 AA non-text contrast
/// borders and >= 24px minimum interactive height.
pub fn apply_dark_theme(style: &mut egui::Style) {
    let v = &mut style.visuals;
    v.panel_fill = PANEL_FILL;
    v.window_fill = WINDOW_FILL;
    v.extreme_bg_color = EXTREME_BG;
    v.faint_bg_color = FAINT_BG;
    v.selection.bg_fill = SELECTION_BG_FILL;
    v.selection.stroke = Stroke::new(1.5, SELECTION_STROKE);
    v.weak_text_color = Some(Color32::from_rgb(160, 179, 199));

    v.widgets.inactive.weak_bg_fill = INACTIVE_BG_FILL;
    v.widgets.inactive.bg_fill = INACTIVE_BG_FILL;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, INACTIVE_BORDER);
    v.widgets.inactive.fg_stroke.color = Color32::from_rgb(218, 228, 240);

    v.widgets.noninteractive.fg_stroke.color = Color32::from_rgb(201, 218, 233);

    v.widgets.hovered.weak_bg_fill = HOVERED_BG_FILL;
    v.widgets.hovered.bg_fill = HOVERED_BG_FILL;
    v.widgets.hovered.bg_stroke = Stroke::new(1.5, HOVERED_BORDER);

    v.widgets.active.weak_bg_fill = ACTIVE_BG_FILL;
    v.widgets.active.bg_fill = ACTIVE_BG_FILL;
    v.widgets.active.bg_stroke = Stroke::new(1.5, ACTIVE_BORDER);

    v.widgets.open.bg_stroke = Stroke::new(1.5, HOVERED_BORDER);

    style.spacing.item_spacing = egui::vec2(8.0, 5.0);
    style.spacing.interact_size.x = style.spacing.interact_size.x.max(MIN_TARGET_SIZE.x);
    style.spacing.interact_size.y = MIN_TARGET_SIZE.y;
    style.spacing.button_padding = egui::vec2(8.0, 4.0);
}

/// WCAG 2.2 relative luminance for an 8-bit sRGB color.
pub fn relative_luminance(c: Color32) -> f64 {
    fn channel(v: u8) -> f64 {
        let s = f64::from(v) / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }
    0.2126 * channel(c.r()) + 0.7152 * channel(c.g()) + 0.0722 * channel(c.b())
}

/// WCAG 2.2 contrast ratio between two opaque sRGB colors (1.0 to 21.0).
pub fn contrast_ratio(a: Color32, b: Color32) -> f64 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

/// Ensure every error string starts with an explicit `"Error: "` text cue
/// (WCAG 2.2 SC 1.4.1 Use of Color).
pub fn format_error_message(msg: &str) -> String {
    if msg.starts_with("Error: ") {
        msg.to_owned()
    } else {
        format!("Error: {msg}")
    }
}

/// Render an error label with both color and an explicit `"Error: "` prefix.
pub fn error_label(ui: &mut Ui, msg: &str) -> Response {
    ui.colored_label(Color32::LIGHT_RED, format_error_message(msg))
}

/// Render a button guaranteed to meet the 24x24 CSS px target size minimum.
pub fn action_button(ui: &mut Ui, text: impl Into<WidgetText>) -> Response {
    ui.add(egui::Button::new(text).min_size(MIN_TARGET_SIZE))
}

/// Render a >= 24x24 CSS px button with a contextual programmatic accessible name.
pub fn labeled_action_button(
    ui: &mut Ui,
    visual_label: impl Into<WidgetText>,
    accessible_name: impl Into<String>,
) -> Response {
    let response = action_button(ui, visual_label);
    set_accessible_name(&response, accessible_name);
    response
}

/// Render a focusable text label so keyboard users can tab to truncated or
/// tooltip-annotated values and inspect their accessible tooltip.
pub fn focusable_label(ui: &mut Ui, text: impl Into<WidgetText>, truncate: bool) -> Response {
    let mut label = egui::Label::new(text).sense(Sense::focusable_noninteractive());
    if truncate {
        label = label.truncate();
    }
    let response = ui.add(label);
    draw_focus_ring(ui, response.rect, response.has_focus());
    response
}

/// Paint a >= 3.00:1 focus indicator around a focused container or plot region
/// (WCAG 2.2 SC 2.4.7 Focus Visible).
pub fn draw_focus_ring(ui: &Ui, rect: Rect, focused: bool) {
    if focused {
        ui.painter().rect_stroke(
            rect.shrink(1.0),
            2.0,
            Stroke::new(2.0, FOCUS_RING_COLOR),
            StrokeKind::Inside,
        );
    }
}

#[derive(Clone, Default)]
struct TooltipState {
    open: bool,
    dismissed: bool,
    had_focus: bool,
    last_popup_rect: Option<Rect>,
}

fn tooltip_state_id(widget_id: Id) -> Id {
    widget_id.with("nmr_a11y_tooltip_state")
}

/// WCAG 2.2 SC 1.4.13 compliant tooltip helper:
/// - Triggers on hover OR keyboard focus.
/// - Remains open while the pointer moves over the tooltip itself (hoverable & persistent).
/// - Dismisses on `Escape` without moving keyboard focus.
pub fn accessible_tooltip(response: &Response, text: impl Into<WidgetText>) -> Response {
    let ctx = &response.ctx;
    let hovered = response.hovered();
    let has_focus = response.has_focus();
    let pointer_pos = ctx.input(|i| i.pointer.hover_pos());
    let escape_pressed = ctx.input(|i| i.key_pressed(egui::Key::Escape));
    let state_id = tooltip_state_id(response.id);

    let mut state = ctx.data_mut(|d| d.get_temp::<TooltipState>(state_id).unwrap_or_default());

    let pointer_in_popup = match (pointer_pos, state.last_popup_rect) {
        (Some(pos), Some(rect)) => rect.expand(6.0).contains(pos),
        _ => false,
    };

    // egui clears keyboard focus on Escape during `begin_pass` before widgets run.
    // If this tooltip was open on a focused widget, consume Escape for tooltip
    // dismissal only and restore focus to the trigger widget.
    if state.open && escape_pressed {
        state.open = false;
        state.dismissed = true;
        if state.had_focus || has_focus {
            response.request_focus();
            state.had_focus = true;
        }
        ctx.data_mut(|d| {
            d.insert_temp(state_id, state);
        });
        return response.clone();
    }

    let trigger_active = hovered || has_focus;
    if !trigger_active && !pointer_in_popup {
        state.open = false;
        state.dismissed = false;
        state.last_popup_rect = None;
    } else if trigger_active && !state.dismissed {
        state.open = true;
    }

    state.had_focus = has_focus;

    if state.open {
        let popup_resp = Tooltip::for_widget(response).show(|ui| {
            ui.label(text);
        });
        state.last_popup_rect = popup_resp.map(|inner| inner.response.rect);
    }

    ctx.data_mut(|d| {
        d.insert_temp(state_id, state);
    });

    response.clone()
}

/// Query whether an accessible tooltip attached to `widget_id` is currently open.
#[cfg(test)]
pub(crate) fn is_tooltip_open(ctx: &egui::Context, widget_id: Id) -> bool {
    ctx.data(|d| {
        d.get_temp::<TooltipState>(tooltip_state_id(widget_id))
            .is_some_and(|s| s.open)
    })
}

/// Sets the programmatic accessible name (`accesskit::Node::set_label`) on a
/// widget's AccessKit node without altering its visual layout.
pub fn set_accessible_name(response: &Response, name: impl Into<String>) {
    let name = name.into();
    response.ctx.accesskit_node_builder(response.id, |builder| {
        builder.set_label(name);
    });
}

/// Renders an [`egui::ComboBox`] with a programmatic accessible name while
/// preserving compact horizontal layout.
pub fn labeled_combo_box<R>(
    ui: &mut Ui,
    id_salt: impl Hash + Debug,
    accessible_name: impl Into<String>,
    selected_text: impl Into<WidgetText>,
    width: Option<f32>,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> InnerResponse<Option<R>> {
    let mut combo = egui::ComboBox::from_id_salt(id_salt).selected_text(selected_text);
    if let Some(w) = width {
        combo = combo.width(w);
    }
    let ir = combo.show_ui(ui, add_contents);
    set_accessible_name(&ir.response, accessible_name);
    ir
}

/// Renders a single-line [`egui::TextEdit`] with a programmatic accessible name.
pub fn labeled_text_edit_singleline(
    ui: &mut Ui,
    text: &mut String,
    accessible_name: impl Into<String>,
) -> Response {
    let response = ui.text_edit_singleline(text);
    set_accessible_name(&response, accessible_name);
    response
}

/// Renders a configured [`egui::TextEdit`] widget with a programmatic accessible name.
pub fn labeled_text_edit(
    ui: &mut Ui,
    widget: egui::TextEdit<'_>,
    accessible_name: impl Into<String>,
) -> Response {
    let response = ui.add(widget);
    set_accessible_name(&response, accessible_name);
    response
}

/// Renders a checkbox with a compact visual label (e.g. `"Vis"`, `"Re"`) while
/// exposing a full descriptive name in AccessKit (e.g. `"Visible"`, `"Real"`).
pub fn checkbox_with_accessible_name(
    ui: &mut Ui,
    checked: &mut bool,
    visual_label: impl Into<WidgetText>,
    accessible_name: impl Into<String>,
) -> Response {
    let response = ui.checkbox(checked, visual_label);
    set_accessible_name(&response, accessible_name);
    response
}

/// Renders a radio button with a visual label and a descriptive programmatic
/// accessible name.
pub fn labeled_radio(
    ui: &mut Ui,
    selected: bool,
    visual_label: impl Into<WidgetText>,
    accessible_name: impl Into<String>,
) -> Response {
    let response = ui.radio(selected, visual_label);
    set_accessible_name(&response, accessible_name);
    response
}

/// Renders a [`egui::DragValue`] with a programmatic accessible name.
pub fn labeled_drag_value(
    ui: &mut Ui,
    widget: egui::DragValue<'_>,
    accessible_name: impl Into<String>,
) -> Response {
    let response = ui.add(widget);
    set_accessible_name(&response, accessible_name);
    response
}

/// Renders a small button with a compact visual label (e.g. `"Zoom"`,
/// `"Remove"`) and a contextual programmatic accessible name.
pub fn labeled_small_button(
    ui: &mut Ui,
    visual_label: impl Into<WidgetText>,
    accessible_name: impl Into<String>,
) -> Response {
    let response = ui.small_button(visual_label);
    set_accessible_name(&response, accessible_name);
    response
}

/// Formats a single table-row region name for assistive technology, falling back
/// to a 1-based row number when empty and disambiguating duplicate names.
pub fn format_region_name(label: &str, row_index: usize, is_duplicate: bool) -> String {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        format!("Region {}", row_index + 1)
    } else if is_duplicate {
        format!("{trimmed} (row {})", row_index + 1)
    } else {
        trimmed.to_owned()
    }
}

/// Computes unique, non-empty accessible region names for every row in a list.
pub fn contextual_region_names<'a>(labels: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let raw: Vec<&str> = labels.into_iter().collect();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for label in &raw {
        let trimmed = label.trim();
        if !trimmed.is_empty() {
            *counts.entry(trimmed).or_insert(0) += 1;
        }
    }
    raw.iter()
        .enumerate()
        .map(|(i, label)| {
            let trimmed = label.trim();
            let is_dup = !trimmed.is_empty() && counts.get(trimmed).copied().unwrap_or(0) > 1;
            format_region_name(label, i, is_dup)
        })
        .collect()
}

/// Urgency of a live-region announcement under WCAG 2.2 SC 4.1.3.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LiveKind {
    /// Informational or warning update (`Role::Status`, `Live::Polite`).
    Status,
    /// Error or critical alert (`Role::Alert`, `Live::Assertive`).
    Alert,
}

impl LiveKind {
    fn role(self) -> Role {
        match self {
            Self::Status => Role::Status,
            Self::Alert => Role::Alert,
        }
    }

    fn live(self) -> Live {
        match self {
            Self::Status => Live::Polite,
            Self::Alert => Live::Assertive,
        }
    }
}

fn live_state_id(region_id: impl Hash + Debug) -> Id {
    Id::new(("a11y_live_region", region_id))
}

/// Records `text` for `region_id` and returns `true` only when `text` is
/// non-empty and differs from the last announced message for this region.
pub fn should_announce_live(ctx: &egui::Context, region_id: impl Hash + Debug, text: &str) -> bool {
    let state_id = live_state_id(region_id);
    ctx.data_mut(|data| {
        let last = data.get_temp_mut_or_default::<String>(state_id);
        if last.as_str() == text {
            false
        } else {
            last.clear();
            last.push_str(text);
            !text.trim().is_empty()
        }
    })
}

/// Clears the cached announcement for a conditionally-rendered live region so
/// that a subsequent reappearance of the same message announces again.
pub fn clear_live_region(ui: &Ui, region_id: impl Hash + Debug) {
    let state_id = live_state_id(region_id);
    ui.ctx().data_mut(|data| {
        let last = data.get_temp_mut_or_default::<String>(state_id);
        last.clear();
    });
}

fn apply_live_region(
    response: &Response,
    region_id: impl Hash + Debug,
    kind: LiveKind,
    text: &str,
) {
    let announce = should_announce_live(&response.ctx, region_id, text);
    response.ctx.accesskit_node_builder(response.id, |builder| {
        builder.set_role(kind.role());
        builder.set_label(text);
        builder.set_value(text);
        if announce {
            builder.set_live(kind.live());
            builder.set_live_atomic();
        } else {
            builder.set_live(Live::Off);
        }
    });
}

/// Renders a colored informational/warning status banner with polite,
/// deduplicated live-region announcements (`Role::Status`).
pub fn status_banner(
    ui: &mut Ui,
    region_id: impl Hash + Debug + Copy,
    color: Color32,
    text: &str,
) -> Response {
    let response = ui
        .push_id(region_id, |ui| ui.colored_label(color, text))
        .inner;
    apply_live_region(&response, region_id, LiveKind::Status, text);
    response
}

/// Renders a colored error banner with assertive, deduplicated live-region
/// announcements (`Role::Alert`).
pub fn alert_banner(
    ui: &mut Ui,
    region_id: impl Hash + Debug + Copy,
    color: Color32,
    text: &str,
) -> Response {
    let response = ui
        .push_id(region_id, |ui| ui.colored_label(color, text))
        .inner;
    apply_live_region(&response, region_id, LiveKind::Alert, text);
    response
}

/// Renders an error banner with both an explicit `"Error: "` non-color cue
/// (SC 1.4.1) and assertive, deduplicated `Role::Alert` live-region semantics (SC 4.1.3).
pub fn error_alert_banner(ui: &mut Ui, region_id: impl Hash + Debug + Copy, msg: &str) -> Response {
    let formatted = format_error_message(msg);
    alert_banner(ui, region_id, Color32::LIGHT_RED, &formatted)
}

/// Classifies whether a top-bar status message represents an error condition
/// that should be announced assertively as `Role::Alert`.
pub fn is_error_status(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("error")
        || lower.contains("failed")
        || lower.contains("cannot connect")
        || lower.contains("invalid ")
        || lower.contains("nothing to export")
        || lower.contains("has no input")
}

/// Renders a keyboard-focusable truncated status label (such as the top-bar
/// status message) with Escape-dismissible hover/focus tooltip and deduplicated
/// `Role::Status` or `Role::Alert` live-region semantics.
pub fn truncated_status_banner(
    ui: &mut Ui,
    region_id: impl Hash + Debug + Copy,
    text: &str,
) -> Response {
    let kind = if is_error_status(text) {
        LiveKind::Alert
    } else {
        LiveKind::Status
    };
    let response = ui
        .push_id(region_id, |ui| {
            let resp = focusable_label(ui, egui::RichText::new(text).weak(), true);
            accessible_tooltip(&resp, text)
        })
        .inner;
    apply_live_region(&response, region_id, kind, text);
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::accesskit::{Live, Role};

    fn run_with_accesskit(
        ctx: &egui::Context,
        ui_fn: impl FnMut(&mut Ui),
    ) -> Vec<egui::accesskit::Node> {
        ctx.enable_accesskit();
        let mut output = ctx.run_ui(egui::RawInput::default(), ui_fn);
        output.textures_delta.clear();
        output
            .platform_output
            .accesskit_update
            .expect("AccessKit tree update should be emitted when enabled")
            .nodes
            .into_iter()
            .map(|(_, node)| node)
            .collect()
    }

    #[test]
    fn dark_theme_control_borders_meet_wcag_non_text_contrast() {
        let mut style = egui::Style::default();
        apply_dark_theme(&mut style);
        let v = &style.visuals;

        let surfaces = [("panel_fill", v.panel_fill), ("window_fill", v.window_fill)];
        let controls = [
            ("widgets.inactive.bg_stroke", v.widgets.inactive.bg_stroke),
            ("widgets.hovered.bg_stroke", v.widgets.hovered.bg_stroke),
            ("widgets.active.bg_stroke", v.widgets.active.bg_stroke),
            ("selection.stroke", v.selection.stroke),
        ];

        for (ctrl_name, stroke) in controls {
            assert!(
                stroke.width >= 1.0,
                "{ctrl_name} must have visible border width (>= 1.0px), got {}",
                stroke.width
            );
            for (surface_name, surface_color) in surfaces {
                let ratio = contrast_ratio(stroke.color, surface_color);
                assert!(
                    ratio >= 3.0,
                    "{ctrl_name} ({:?}) vs {surface_name} ({:?}) contrast {ratio:.2}:1 < 3.00:1",
                    stroke.color,
                    surface_color
                );
            }
        }

        // Focus ring must also meet >= 3.00:1 against all dark surfaces.
        for (name, bg) in [
            ("panel_fill", PANEL_FILL),
            ("window_fill", WINDOW_FILL),
            ("extreme_bg_color", EXTREME_BG),
        ] {
            let ratio = contrast_ratio(FOCUS_RING_COLOR, bg);
            assert!(
                ratio >= 3.0,
                "FOCUS_RING_COLOR vs {name} contrast {ratio:.2}:1 < 3.00:1"
            );
        }

        // Target size minimum (SC 2.5.8)
        assert!(style.spacing.interact_size.y >= 24.0);
        assert!(style.spacing.interact_size.x >= 24.0);
    }

    #[test]
    fn error_messages_always_have_error_prefix() {
        assert_eq!(
            format_error_message("Cycle detected"),
            "Error: Cycle detected"
        );
        assert_eq!(
            format_error_message("Error: Already prefixed"),
            "Error: Already prefixed"
        );
    }

    #[test]
    fn accessible_tooltip_opens_on_focus_and_dismisses_on_escape_without_losing_focus() {
        let ctx = egui::Context::default();
        let mut button_id = Id::NULL;

        // Frame 1: render button and request keyboard focus on it.
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let resp = action_button(ui, "Fit");
            button_id = resp.id;
            resp.request_focus();
            accessible_tooltip(&resp, "Recenter the graph");
        });
        out.textures_delta.clear();

        // Frame 2: button has focus -> tooltip should open.
        let mut focused_frame2 = false;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let resp = action_button(ui, "Fit");
            focused_frame2 = resp.has_focus();
            accessible_tooltip(&resp, "Recenter the graph");
        });
        out.textures_delta.clear();
        assert!(focused_frame2, "button should hold keyboard focus");
        assert!(
            is_tooltip_open(&ctx, button_id),
            "tooltip must open when widget receives keyboard focus"
        );

        // Frame 3: press Escape -> tooltip dismisses while focus stays on button.
        let mut esc_input = egui::RawInput::default();
        esc_input.events.push(egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let mut out = ctx.run_ui(esc_input, |ui| {
            let resp = action_button(ui, "Fit");
            accessible_tooltip(&resp, "Recenter the graph");
        });
        out.textures_delta.clear();
        assert!(
            !is_tooltip_open(&ctx, button_id),
            "Escape must dismiss an open tooltip"
        );
        assert!(
            ctx.memory(|m| m.has_focus(button_id)),
            "Escape dismissal must preserve keyboard focus on the trigger widget"
        );

        // Frame 4: focus remains on button and tooltip stays dismissed until focus leaves.
        let mut focused_frame4 = false;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let resp = action_button(ui, "Fit");
            focused_frame4 = resp.has_focus();
            accessible_tooltip(&resp, "Recenter the graph");
        });
        out.textures_delta.clear();
        assert!(
            focused_frame4,
            "button must still hold keyboard focus on next frame"
        );
        assert!(
            !is_tooltip_open(&ctx, button_id),
            "tooltip must remain dismissed while focus stays on the widget"
        );
    }

    #[test]
    fn contextual_region_names_handle_normal_empty_and_duplicate_labels() {
        let names = contextual_region_names(["CH3", "", "  ", "CH2", "CH3"]);
        assert_eq!(
            names,
            vec!["CH3 (row 1)", "Region 2", "Region 3", "CH2", "CH3 (row 5)",]
        );
    }

    #[test]
    fn live_region_deduplicates_unchanged_frames_and_reannounces_after_change_or_clear() {
        let ctx = egui::Context::default();

        // Frame 1: new error announces assertively.
        let nodes1 = run_with_accesskit(&ctx, |ui| {
            alert_banner(ui, "node_err", Color32::LIGHT_RED, "Cycle detected");
        });
        let alert1 = nodes1
            .iter()
            .find(|n| n.role() == Role::Alert && n.label() == Some("Cycle detected"))
            .expect("Alert node should be present on first frame");
        assert_eq!(alert1.live(), Some(Live::Assertive));
        assert!(alert1.is_live_atomic());

        // Frame 2: identical text keeps Role::Alert but suppresses repeat announcement.
        let nodes2 = run_with_accesskit(&ctx, |ui| {
            alert_banner(ui, "node_err", Color32::LIGHT_RED, "Cycle detected");
        });
        let alert2 = nodes2
            .iter()
            .find(|n| n.role() == Role::Alert && n.label() == Some("Cycle detected"))
            .expect("Alert node should remain present on unchanged frame");
        assert_eq!(alert2.live(), Some(Live::Off));

        // Frame 3: updated message announces again.
        let nodes3 = run_with_accesskit(&ctx, |ui| {
            alert_banner(ui, "node_err", Color32::LIGHT_RED, "Missing input signal");
        });
        let alert3 = nodes3
            .iter()
            .find(|n| n.role() == Role::Alert && n.label() == Some("Missing input signal"))
            .expect("Updated alert node should be present");
        assert_eq!(alert3.live(), Some(Live::Assertive));

        // Frame 4: cleared region, then Frame 5 re-triggers the same message.
        run_with_accesskit(&ctx, |ui| {
            clear_live_region(ui, "node_err");
        });
        let nodes5 = run_with_accesskit(&ctx, |ui| {
            alert_banner(ui, "node_err", Color32::LIGHT_RED, "Missing input signal");
        });
        let alert5 = nodes5
            .iter()
            .find(|n| n.role() == Role::Alert && n.label() == Some("Missing input signal"))
            .expect("Re-triggered alert node should be present");
        assert_eq!(alert5.live(), Some(Live::Assertive));
    }

    #[test]
    fn truncated_status_banner_selects_status_or_alert_role() {
        let ctx = egui::Context::default();

        let nodes_info = run_with_accesskit(&ctx, |ui| {
            truncated_status_banner(ui, "top_status", "Preset loaded");
        });
        let status = nodes_info
            .iter()
            .find(|n| n.role() == Role::Status && n.label() == Some("Preset loaded"))
            .expect("Informational status should expose Role::Status");
        assert_eq!(status.live(), Some(Live::Polite));

        let nodes_err = run_with_accesskit(&ctx, |ui| {
            truncated_status_banner(
                ui,
                "top_status",
                "Cannot connect '1D' into '2D': pin kinds differ",
            );
        });
        let alert = nodes_err
            .iter()
            .find(|n| {
                n.role() == Role::Alert
                    && n.label() == Some("Cannot connect '1D' into '2D': pin kinds differ")
            })
            .expect("Error status should expose Role::Alert");
        assert_eq!(alert.live(), Some(Live::Assertive));
    }

    #[test]
    fn labeled_widgets_expose_programmatic_names_in_accesskit_tree() {
        let ctx = egui::Context::default();
        let mut text = "Spectrum".to_string();
        let mut checked = true;
        let mut bound = 1.25_f64;

        let nodes = run_with_accesskit(&ctx, |ui| {
            labeled_combo_box(
                ui,
                "apod_test",
                "Apodization window",
                "Exponential",
                None,
                |_| {},
            );
            labeled_text_edit_singleline(ui, &mut text, "1D spectrum plot label");
            checkbox_with_accessible_name(ui, &mut checked, "Vis", "Visible");
            labeled_radio(ui, true, "", "Set CH3 as reference region");
            labeled_drag_value(ui, egui::DragValue::new(&mut bound), "From ppm for CH3");
            labeled_small_button(ui, "Zoom", "Zoom to CH3");
            labeled_action_button(ui, "Remove", "Remove CH3");
        });

        assert!(
            nodes
                .iter()
                .any(|n| n.role() == Role::ComboBox && n.label() == Some("Apodization window"))
        );
        assert!(
            nodes
                .iter()
                .any(|n| n.role() == Role::TextInput && n.label() == Some("1D spectrum plot label"))
        );
        assert!(
            nodes
                .iter()
                .any(|n| n.role() == Role::CheckBox && n.label() == Some("Visible"))
        );
        assert!(
            nodes.iter().any(|n| n.role() == Role::RadioButton
                && n.label() == Some("Set CH3 as reference region"))
        );
        assert!(
            nodes
                .iter()
                .any(|n| n.role() == Role::SpinButton && n.label() == Some("From ppm for CH3"))
        );
        assert!(
            nodes
                .iter()
                .any(|n| n.role() == Role::Button && n.label() == Some("Zoom to CH3"))
        );
        assert!(
            nodes
                .iter()
                .any(|n| n.role() == Role::Button && n.label() == Some("Remove CH3"))
        );
    }
}
