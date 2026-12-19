//! Shared WCAG 2.2 accessibility primitives for NMR-READ Studio:
//! dark-theme contrast tokens, target sizing, focus rings, error prefixes,
//! and hover/focus-triggered tooltips dismissible with Escape.

use egui::{Color32, Id, Rect, Response, Sense, Stroke, StrokeKind, Tooltip, Ui, Vec2, WidgetText};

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
