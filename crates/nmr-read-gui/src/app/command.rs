//! Global TopSpin / Mnova-inspired Quick Command Bar (`Ctrl+K` or `/`).
//!
//! Translates classic spectroscopist mnemonics (`efp`, `ft`, `ht`, `apk`, `abs`,
//! `lb`, `si`, `sref`, `lp`, `solv`, `pp`, `int`, `gsd`, `mult`, `xfb`, `t1`,
//! `t2`, `dosy`, `svg`, `report`, `help`) into non-destructive `Snarl` DAG edits
//! or Studio page/export actions.

use super::NmrReadApp;
use super::export_helpers::build_2d_svg_bytes;
use super::io::trigger_save_bytes;
use crate::a11y;
use crate::analysis::{Page, Studio1DMode};
use crate::nodes::{NmrNode, NodeOutput, SyntheticPseudo2DKind};
use egui::{Color32, Key, Modifiers, Ui};
use egui_snarl::{InPinId, NodeId, OutPinId};
use nmr_core::{Domain, JournalFormat, JournalStyle, ReportFormat, SvgOptions, parse_solvent_id};
use nmr_dsp::contour::ContourOptions;
use nmr_dsp::multiplet::{
    MultipletOptions, analyze_multiplets_from_signal, format_multiplet_report,
};
use nmr_dsp::{
    ApodizationConfig, BaselineMethod, LpDirection, LpMethod, RootFixMode, SolventSuppressMethod,
    WindowType,
};

/// Static descriptor for autocomplete and inline help.
#[derive(Clone, Copy)]
pub(crate) struct CommandSpec {
    pub name: &'static str,
    pub usage: &'static str,
    pub category: &'static str,
    pub summary: &'static str,
}

pub(crate) const COMMAND_SPECS: &[CommandSpec] = &[
    CommandSpec {
        name: "efp",
        usage: "efp",
        category: "1D Processing",
        summary: "Macro: DF removal (if needed) → DC → EM (0.3 Hz) → ZF 2x → FFT → Auto-Phase",
    },
    CommandSpec {
        name: "ft",
        usage: "ft",
        category: "1D Processing",
        summary: "Ensure 1D Fourier Transform on active 1D branch",
    },
    CommandSpec {
        name: "ht",
        usage: "ht [exact]",
        category: "1D Processing",
        summary: "Hilbert transform to reconstruct imaginary channel for real-only spectra",
    },
    CommandSpec {
        name: "apk",
        usage: "apk",
        category: "1D Processing",
        summary: "Automatic 0th + 1st order entropy phase correction",
    },
    CommandSpec {
        name: "apk0",
        usage: "apk0",
        category: "1D Processing",
        summary: "Automatic 0th-order-only entropy phase correction",
    },
    CommandSpec {
        name: "abs",
        usage: "abs",
        category: "1D Processing",
        summary: "Automatic arPLS baseline correction",
    },
    CommandSpec {
        name: "airpls",
        usage: "airpls",
        category: "1D Processing",
        summary: "Automatic airPLS baseline correction",
    },
    CommandSpec {
        name: "lb",
        usage: "lb <Hz>",
        category: "1D Processing",
        summary: "Set exponential line broadening (Hz) before 1D FFT (e.g. lb 0.3)",
    },
    CommandSpec {
        name: "si",
        usage: "si <N|32k>",
        category: "1D Processing",
        summary: "Set explicit zero-fill size before 1D FFT (e.g. si 32k or si 65536)",
    },
    CommandSpec {
        name: "sref",
        usage: "sref <solvent>",
        category: "1D Calibration",
        summary: "Smart solvent auto-referencing (cdcl3, dmso, d2o, meod, acetone, tms, dss)",
    },
    CommandSpec {
        name: "lp",
        usage: "lp [order] [pts]",
        category: "Reconstruction",
        summary: "Forward Burg linear prediction extension (default: order 16, 64 pts)",
    },
    CommandSpec {
        name: "solv",
        usage: "solv",
        category: "Conditioning",
        summary: "Insert time-domain convolution solvent suppression",
    },
    CommandSpec {
        name: "pp",
        usage: "pp [snr]",
        category: "1D Analysis",
        summary: "Peak picking wired to active 1D plot (optional SNR threshold, default 6.0)",
    },
    CommandSpec {
        name: "int",
        usage: "int",
        category: "1D Analysis",
        summary: "Open 1D Studio Integrals & run automatic integration regions",
    },
    CommandSpec {
        name: "qnmr",
        usage: "qnmr [demo]",
        category: "1D Analysis",
        summary: "Open internal-standard analysis. 'qnmr demo' loads the 98% example graph.",
    },
    CommandSpec {
        name: "gsd",
        usage: "gsd",
        category: "1D Analysis",
        summary: "Open 1D Studio Multiplets & GSD and run deconvolution fit",
    },
    CommandSpec {
        name: "mult",
        usage: "mult | acs",
        category: "1D Analysis",
        summary: "Analyze multiplets & copy ACS journal text to clipboard",
    },
    CommandSpec {
        name: "xfb",
        usage: "xfb",
        category: "2D Processing",
        summary: "Ensure 2D FFT (F2+F1) and open 2D Explorer",
    },
    CommandSpec {
        name: "t1",
        usage: "t1",
        category: "Dynamics",
        summary: "Open Dynamics Studio in T1 Inversion-Recovery mode (loads demo if empty)",
    },
    CommandSpec {
        name: "t2",
        usage: "t2",
        category: "Dynamics",
        summary: "Open Dynamics Studio in T2 CPMG mode (loads demo if empty)",
    },
    CommandSpec {
        name: "dosy",
        usage: "dosy",
        category: "Dynamics",
        summary: "Open Dynamics Studio in DOSY diffusion mode (loads demo if empty)",
    },
    CommandSpec {
        name: "svg",
        usage: "svg",
        category: "Export",
        summary: "Export active 1D or 2D spectrum to publication vector SVG",
    },
    CommandSpec {
        name: "report",
        usage: "report [html|md|json]",
        category: "Export",
        summary: "Export self-contained analytical report (default: HTML with inline SVG)",
    },
    CommandSpec {
        name: "help",
        usage: "help",
        category: "General",
        summary: "Show full TopSpin / Mnova command cheat-sheet",
    },
];

/// Parsed representation of a TopSpin / Mnova command bar entry.
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedCommand {
    Efp,
    Ft,
    Ht { exact: bool },
    Apk { allow_first_order: bool },
    Abs,
    AirPls,
    Lb(f64),
    Si(usize),
    Sref(String),
    Lp { order: usize, predict_points: usize },
    Solv,
    Pp(Option<f64>),
    Int,
    Qnmr { demo: bool },
    Gsd,
    Mult,
    Xfb,
    Dynamics(SyntheticPseudo2DKind),
    Svg,
    Report(ReportFormat),
    Help,
}

/// Parse sizes like `"32k"`, `"64K"`, `"16384"` into an integer sample count.
pub fn parse_si_size(token: &str) -> Result<usize, String> {
    let t = token.trim().to_ascii_lowercase();
    if let Some(prefix) = t.strip_suffix('k') {
        let base: usize = prefix
            .parse()
            .map_err(|_| format!("Invalid size '{token}' (expected e.g. 32k or 32768)"))?;
        base.checked_mul(1024)
            .filter(|&n| (64..=4_194_304).contains(&n))
            .ok_or_else(|| format!("SI size '{token}' out of range (64..=4M)"))
    } else {
        let n: usize = t
            .parse()
            .map_err(|_| format!("Invalid size '{token}' (expected e.g. 32k or 32768)"))?;
        if (64..=4_194_304).contains(&n) {
            Ok(n)
        } else {
            Err(format!("SI size {n} out of range (64..=4M)"))
        }
    }
}

/// Parse a user command string into a strongly-typed [`ParsedCommand`].
pub fn parse_command(raw: &str) -> Result<ParsedCommand, String> {
    let parts: Vec<&str> = raw.split_whitespace().collect();
    let Some(&head) = parts.first() else {
        return Err("Enter a command (type 'help' for available commands)".into());
    };
    let cmd = head.trim_start_matches('/').to_ascii_lowercase();
    match cmd.as_str() {
        "efp" => Ok(ParsedCommand::Efp),
        "ft" => Ok(ParsedCommand::Ft),
        "ht" => {
            let exact = parts
                .get(1)
                .is_some_and(|a| a.eq_ignore_ascii_case("exact") || *a == "1x");
            Ok(ParsedCommand::Ht { exact })
        }
        "apk" => Ok(ParsedCommand::Apk {
            allow_first_order: true,
        }),
        "apk0" => Ok(ParsedCommand::Apk {
            allow_first_order: false,
        }),
        "abs" => Ok(ParsedCommand::Abs),
        "airpls" => Ok(ParsedCommand::AirPls),
        "lb" => {
            let val_str = parts
                .get(1)
                .ok_or_else(|| "Usage: lb <Hz> (e.g. lb 0.3)".to_string())?;
            let hz: f64 = val_str
                .parse()
                .map_err(|_| format!("Invalid line broadening '{val_str}' Hz"))?;
            if !hz.is_finite() || !(-50.0..=200.0).contains(&hz) {
                return Err("LB must be finite and within -50..=200 Hz".into());
            }
            Ok(ParsedCommand::Lb(hz))
        }
        "si" => {
            let val_str = parts
                .get(1)
                .ok_or_else(|| "Usage: si <N|32k> (e.g. si 32k)".to_string())?;
            Ok(ParsedCommand::Si(parse_si_size(val_str)?))
        }
        "sref" => {
            let solv = parts.get(1).copied().unwrap_or("CDCl3").to_string();
            if !solv.eq_ignore_ascii_case("auto") && parse_solvent_id(&solv).is_none() {
                return Err(format!(
                    "Unknown solvent '{solv}'. Try cdcl3, dmso, d2o, meod, acetone, c6d6, cd3cn, cd2cl2, thf, tol, tms, dss."
                ));
            }
            Ok(ParsedCommand::Sref(solv))
        }
        "lp" => {
            let order = match parts.get(1) {
                Some(s) => s
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid LP order '{s}'"))?,
                None => 16,
            };
            let predict_points = match parts.get(2) {
                Some(s) => s
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid LP predict points '{s}'"))?,
                None => 64,
            };
            if order < 2 || predict_points == 0 {
                return Err("LP requires order >= 2 and predict_points >= 1".into());
            }
            Ok(ParsedCommand::Lp {
                order,
                predict_points,
            })
        }
        "solv" => Ok(ParsedCommand::Solv),
        "pp" => {
            let snr = match parts.get(1) {
                Some(s) => {
                    let v: f64 = s
                        .parse()
                        .map_err(|_| format!("Invalid SNR threshold '{s}'"))?;
                    if !v.is_finite() || v <= 0.0 {
                        return Err("Peak SNR must be finite and positive".into());
                    }
                    Some(v)
                }
                None => None,
            };
            Ok(ParsedCommand::Pp(snr))
        }
        "int" => Ok(ParsedCommand::Int),
        "qnmr" => match parts.get(1..) {
            Some([]) => Ok(ParsedCommand::Qnmr { demo: false }),
            Some([arg]) if arg.eq_ignore_ascii_case("demo") => {
                Ok(ParsedCommand::Qnmr { demo: true })
            }
            _ => Err("Use qnmr or qnmr demo.".into()),
        },
        "gsd" => Ok(ParsedCommand::Gsd),
        "mult" | "acs" => Ok(ParsedCommand::Mult),
        "xfb" => Ok(ParsedCommand::Xfb),
        "t1" => Ok(ParsedCommand::Dynamics(
            SyntheticPseudo2DKind::T1InversionRecovery,
        )),
        "t2" => Ok(ParsedCommand::Dynamics(SyntheticPseudo2DKind::T2Cpmg)),
        "dosy" => Ok(ParsedCommand::Dynamics(SyntheticPseudo2DKind::Dosy)),
        "svg" => Ok(ParsedCommand::Svg),
        "report" => {
            let fmt = match parts.get(1).map(|s| s.to_ascii_lowercase()).as_deref() {
                None | Some("html") => ReportFormat::Html,
                Some("md" | "markdown") => ReportFormat::Markdown,
                Some("json") => ReportFormat::Json,
                Some(other) => {
                    return Err(format!(
                        "Unknown report format '{other}' (use html|md|json)"
                    ));
                }
            };
            Ok(ParsedCommand::Report(fmt))
        }
        "help" | "?" => Ok(ParsedCommand::Help),
        other => Err(format!(
            "Unknown command '{other}'. Type 'help' to see all commands."
        )),
    }
}

/// Simple subsequence fuzzy score (higher is better; `None` means no match).
pub fn fuzzy_score(query: &str, spec: &CommandSpec) -> Option<i32> {
    let q = query.trim().trim_start_matches('/').to_ascii_lowercase();
    if q.is_empty() {
        return Some(0);
    }
    let head = q.split_whitespace().next().unwrap_or("");
    let name = spec.name.to_ascii_lowercase();
    if name == head {
        return Some(1000);
    }
    if name.starts_with(head) {
        return Some(600 - (name.len() as i32));
    }
    let hay = format!("{} {} {}", spec.name, spec.usage, spec.summary).to_ascii_lowercase();
    if hay.contains(head) {
        return Some(300);
    }
    // Ordered subsequence check on command name
    let mut chars = name.chars();
    for ch in head.chars() {
        chars.find(|&c| c == ch)?;
    }
    Some(100)
}

/// Interactive state for the TopSpin / Mnova Quick Command Bar modal.
#[derive(Default)]
pub(crate) struct CommandPalette {
    pub open: bool,
    pub query: String,
    pub history: Vec<String>,
    pub selected_idx: usize,
    pub show_help: bool,
    just_opened: bool,
}

impl CommandPalette {
    pub fn open_palette(&mut self) {
        self.open = true;
        self.just_opened = true;
        self.selected_idx = 0;
        self.show_help = false;
    }

    /// Detect global `Ctrl+K` / `Cmd+K` or `/` (when no text field has keyboard focus).
    pub fn handle_global_shortcut(&mut self, ctx: &egui::Context) {
        // input_mut holds the context write lock. Querying keyboard focus
        // inside it would re-enter the same lock on every idle frame.
        let wants_keyboard = ctx.egui_wants_keyboard_input();
        let open_hotkey = ctx.input_mut(|i| {
            i.consume_key(Modifiers::COMMAND, Key::K)
                || i.consume_key(Modifiers::CTRL, Key::K)
                || (!wants_keyboard && i.consume_key(Modifiers::NONE, Key::Slash))
        });
        if open_hotkey {
            if self.open {
                self.open = false;
            } else {
                self.open_palette();
            }
        }
    }

    /// Render the floating command modal and return a command string when submitted.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<String> {
        if !self.open {
            return None;
        }
        let mut submitted: Option<String> = None;
        let mut close_now = false;

        if ctx.input(|i| i.key_pressed(Key::Escape)) {
            self.open = false;
            return None;
        }

        let mut matches: Vec<(i32, &CommandSpec)> = COMMAND_SPECS
            .iter()
            .filter_map(|spec| fuzzy_score(&self.query, spec).map(|s| (s, spec)))
            .collect();
        matches.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(b.1.name)));

        if !matches.is_empty() {
            if ctx.input(|i| i.key_pressed(Key::ArrowDown)) {
                self.selected_idx = (self.selected_idx + 1) % matches.len();
            }
            if ctx.input(|i| i.key_pressed(Key::ArrowUp)) {
                self.selected_idx = self
                    .selected_idx
                    .checked_sub(1)
                    .unwrap_or(matches.len() - 1);
            }
            self.selected_idx = self.selected_idx.min(matches.len() - 1);
        } else {
            self.selected_idx = 0;
        }

        let mut open = self.open;
        egui::Window::new("TopSpin Quick Command Bar")
            .id(egui::Id::new("topspin_command_palette"))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 56.0))
            .fixed_size(egui::vec2(560.0, 380.0))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let edit = a11y::labeled_text_edit(
                        ui,
                        egui::TextEdit::singleline(&mut self.query)
                            .desired_width(450.0)
                            .hint_text(
                                "Type efp, apk, abs, lb 0.3, si 32k, sref cdcl3, gsd, xfb, help...",
                            ),
                        "TopSpin command input",
                    );
                    if self.just_opened {
                        edit.request_focus();
                        self.just_opened = false;
                    }
                    let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    if enter || a11y::action_button(ui, "Run").clicked() {
                        let cmd_text = self.resolve_submission(&matches);
                        if !cmd_text.is_empty() {
                            submitted = Some(cmd_text);
                            close_now = true;
                        }
                    }
                });
                ui.weak("Enter to run · ↑/↓ select · Esc close · Ctrl+K or / to toggle");
                ui.separator();

                if self.show_help {
                    show_help_view(ui, &mut self.query, &mut submitted, &mut close_now);
                } else {
                    show_autocomplete_list(
                        ui,
                        &matches,
                        self.selected_idx,
                        &mut self.query,
                        &mut submitted,
                        &mut close_now,
                    );
                }
            });
        self.open = open;

        if let Some(cmd) = &submitted {
            if cmd.trim().eq_ignore_ascii_case("help") {
                self.show_help = true;
                self.open = true;
                return None;
            }
            self.history.push(cmd.clone());
            self.query.clear();
            if close_now {
                self.open = false;
            }
        }
        submitted
    }

    fn resolve_submission(&self, matches: &[(i32, &CommandSpec)]) -> String {
        let trimmed = self.query.trim();
        if trimmed.is_empty() {
            matches
                .get(self.selected_idx)
                .map_or_else(String::new, |(_, s)| s.name.to_string())
        } else if parse_command(trimmed).is_ok() || trimmed.contains(' ') {
            trimmed.to_string()
        } else {
            matches
                .get(self.selected_idx)
                .map_or_else(|| trimmed.to_string(), |(_, s)| s.name.to_string())
        }
    }
}

fn show_autocomplete_list(
    ui: &mut Ui,
    matches: &[(i32, &CommandSpec)],
    selected_idx: usize,
    query: &mut String,
    submitted: &mut Option<String>,
    close_now: &mut bool,
) {
    egui::ScrollArea::vertical()
        .max_height(280.0)
        .show(ui, |ui| {
            if matches.is_empty() {
                ui.weak("No matching command. Try 'help' for the full reference.");
                return;
            }
            for (idx, &(_, spec)) in matches.iter().enumerate() {
                let selected = idx == selected_idx;
                ui.horizontal(|ui| {
                    let resp = ui.selectable_label(
                        selected,
                        egui::RichText::new(spec.usage).monospace().strong(),
                    );
                    ui.colored_label(Color32::from_rgb(130, 175, 200), spec.category);
                    ui.label(spec.summary);
                    if resp.clicked() {
                        if spec.usage.contains('<') {
                            *query = format!("{} ", spec.name);
                        } else {
                            *submitted = Some(spec.name.to_string());
                            *close_now = true;
                        }
                    }
                });
            }
        });
}

fn show_help_view(
    ui: &mut Ui,
    query: &mut String,
    submitted: &mut Option<String>,
    close_now: &mut bool,
) {
    ui.strong("TopSpin / Mnova Command Cheat-Sheet (click any command to run or prefill)");
    egui::ScrollArea::vertical()
        .max_height(265.0)
        .show(ui, |ui| {
            for spec in COMMAND_SPECS {
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .small_button(egui::RichText::new(spec.usage).monospace())
                        .clicked()
                    {
                        if spec.usage.contains('<') {
                            *query = format!("{} ", spec.name);
                        } else {
                            *submitted = Some(spec.name.to_string());
                            *close_now = true;
                        }
                    }
                    ui.weak(format!("[{}]", spec.category));
                    ui.label(spec.summary);
                });
            }
        });
}

/// Find the active 1D node ID (either selected in `1D Studio` or first visible 1D plot / signal).
fn active_1d_anchor(app: &NmrReadApp) -> Option<NodeId> {
    if let Some(id) = app.analysis.spectrum
        && app.snarl.get_node(NodeId(id)).is_some()
    {
        return Some(NodeId(id));
    }
    let mut plots: Vec<NodeId> = app
        .snarl
        .node_ids()
        .filter_map(|(id, n)| {
            matches!(n, NmrNode::SpectrumPlot1D { visible: true, .. }).then_some(id)
        })
        .collect();
    plots.sort_by_key(|id| id.0);
    if let Some(&id) = plots.first() {
        return Some(id);
    }
    let mut producers: Vec<NodeId> = app
        .snarl
        .node_ids()
        .filter_map(|(id, n)| {
            n.output_pins()
                .first()
                .is_some_and(|(_, k)| *k == crate::nodes::PinKind::Signal1D)
                .then_some(id)
        })
        .collect();
    producers.sort_by_key(|id| id.0);
    producers.last().copied()
}

/// Find the active 2D node ID (selected in `2D Explorer` or first 2D plot / producer).
fn active_2d_anchor(app: &NmrReadApp) -> Option<NodeId> {
    if let Some(id) = app.analysis.plane
        && app.snarl.get_node(NodeId(id)).is_some()
    {
        return Some(NodeId(id));
    }
    let mut plots: Vec<NodeId> = app
        .snarl
        .node_ids()
        .filter_map(|(id, n)| {
            matches!(n, NmrNode::HeatmapPlot2D { visible: true, .. }).then_some(id)
        })
        .collect();
    plots.sort_by_key(|id| id.0);
    if let Some(&id) = plots.first() {
        return Some(id);
    }
    let mut producers: Vec<NodeId> = app
        .snarl
        .node_ids()
        .filter_map(|(id, n)| {
            n.output_pins()
                .first()
                .is_some_and(|(_, k)| *k == crate::nodes::PinKind::Signal2D)
                .then_some(id)
        })
        .collect();
    producers.sort_by_key(|id| id.0);
    producers.last().copied()
}

/// Walk upstream along input pin 0 from `start` (returns `[start, parent, grandparent, ...]`).
pub(crate) fn upstream_chain(app: &NmrReadApp, start: NodeId) -> Vec<NodeId> {
    let mut chain = Vec::new();
    let mut cur = Some(start);
    let mut guard = 0;
    while let Some(id) = cur {
        if guard > 64 || chain.contains(&id) {
            break;
        }
        guard += 1;
        chain.push(id);
        cur = app
            .snarl
            .wires()
            .find(|(_, in_pin)| in_pin.node == id && in_pin.input == 0)
            .map(|(out_pin, _)| out_pin.node);
    }
    chain
}

/// Splice `new_node` immediately BEFORE `target_node` (on input pin 0), reconnecting its
/// previous upstream producer into `new_node`'s input 0.
pub(crate) fn splice_before_node(
    app: &mut NmrReadApp,
    target: NodeId,
    new_node: NmrNode,
) -> Option<NodeId> {
    let upstream = app
        .snarl
        .wires()
        .find(|(_, in_pin)| in_pin.node == target && in_pin.input == 0)
        .map(|(out_pin, _)| out_pin)?;
    let pos = app
        .snarl
        .get_node_info(target)
        .map_or(egui::pos2(400.0, 120.0), |info| {
            egui::pos2((info.pos.x - 140.0).max(20.0), info.pos.y + 40.0)
        });
    let inserted = app.snarl.insert_node(pos, new_node);
    app.snarl.disconnect(
        upstream,
        InPinId {
            node: target,
            input: 0,
        },
    );
    app.snarl.connect(
        upstream,
        InPinId {
            node: inserted,
            input: 0,
        },
    );
    app.snarl.connect(
        OutPinId {
            node: inserted,
            output: 0,
        },
        InPinId {
            node: target,
            input: 0,
        },
    );
    app.dirty = true;
    Some(inserted)
}

/// Append `new_node` after `producer` (or splice before it if `producer` is a terminal plot node).
pub(crate) fn insert_or_splice_1d(
    app: &mut NmrReadApp,
    anchor: NodeId,
    new_node: NmrNode,
) -> NodeId {
    if matches!(
        app.snarl.get_node(anchor),
        Some(NmrNode::SpectrumPlot1D { .. })
    ) && let Some(inserted) = splice_before_node(app, anchor, new_node.clone())
    {
        return inserted;
    }
    let pos = app
        .snarl
        .get_node_info(anchor)
        .map_or(egui::pos2(400.0, 120.0), |info| {
            egui::pos2(info.pos.x + 260.0, info.pos.y)
        });
    let inserted = app.snarl.insert_node(pos, new_node);
    app.snarl.connect(
        OutPinId {
            node: anchor,
            output: 0,
        },
        InPinId {
            node: inserted,
            input: 0,
        },
    );
    app.analysis.spectrum = Some(inserted.0);
    app.dirty = true;
    inserted
}

/// Insert a time-domain conditioning node right before `Fft1D` on `anchor`'s branch,
/// or append to `anchor` if no `Fft1D` is present yet.
fn insert_time_domain_node(app: &mut NmrReadApp, anchor: NodeId, new_node: NmrNode) -> NodeId {
    let chain = upstream_chain(app, anchor);
    if let Some(&fft_id) = chain
        .iter()
        .find(|&&id| matches!(app.snarl.get_node(id), Some(NmrNode::Fft1D { .. })))
        && let Some(inserted) = splice_before_node(app, fft_id, new_node.clone())
    {
        return inserted;
    }
    insert_or_splice_1d(app, anchor, new_node)
}

/// Execute a parsed TopSpin/Mnova command against `app`, returning a concise status summary.
pub(crate) fn execute_parsed_command(
    app: &mut NmrReadApp,
    cmd: ParsedCommand,
    ctx: Option<&egui::Context>,
) -> Result<String, String> {
    match cmd {
        ParsedCommand::Help => {
            app.command_palette.open = true;
            app.command_palette.show_help = true;
            Ok("Opened TopSpin command reference".into())
        }
        ParsedCommand::Efp => execute_efp(app),
        ParsedCommand::Ft => execute_ft(app),
        ParsedCommand::Ht { exact } => {
            let anchor = active_1d_anchor(app).ok_or("No active 1D spectrum branch found")?;
            insert_or_splice_1d(app, anchor, NmrNode::HilbertTransform { exact });
            Ok("Applied Hilbert transform (ht)".into())
        }
        ParsedCommand::Apk { allow_first_order } => execute_apk(app, allow_first_order),
        ParsedCommand::Abs => execute_baseline(app, BaselineMethod::ArPls),
        ParsedCommand::AirPls => execute_baseline(app, BaselineMethod::AirPls),
        ParsedCommand::Lb(hz) => execute_lb(app, hz),
        ParsedCommand::Si(size) => execute_si(app, size),
        ParsedCommand::Sref(solv) => execute_sref(app, solv),
        ParsedCommand::Lp {
            order,
            predict_points,
        } => {
            let anchor = active_1d_anchor(app).ok_or("No active 1D branch found")?;
            insert_time_domain_node(
                app,
                anchor,
                NmrNode::LinearPrediction {
                    method: LpMethod::Burg,
                    direction: LpDirection::Forward,
                    order,
                    predict_points,
                    root_fix: RootFixMode::Reflect,
                    replace_initial: true,
                },
            );
            Ok(format!(
                "Inserted Linear Prediction (Burg, order={order}, +{predict_points} pts)"
            ))
        }
        ParsedCommand::Solv => {
            let anchor = active_1d_anchor(app).ok_or("No active 1D branch found")?;
            insert_time_domain_node(
                app,
                anchor,
                NmrNode::SolventSuppress {
                    method: SolventSuppressMethod::default(),
                },
            );
            Ok("Inserted Solvent Suppression node".into())
        }
        ParsedCommand::Pp(snr) => execute_pp(app, snr.unwrap_or(6.0)),
        ParsedCommand::Int => {
            app.analysis.page = Page::Integrals;
            app.analysis.set_studio_mode(Studio1DMode::IntegralsQnmr);
            app.analysis.queue_auto_regions();
            Ok("Switched to 1D Studio Integrals (auto regions queued)".into())
        }
        ParsedCommand::Qnmr { demo } => {
            if demo {
                app.preset(crate::nodes::WorkflowPreset::QnmrMixture);
            }
            app.analysis.page = Page::Integrals;
            app.analysis.set_studio_mode(Studio1DMode::Qnmr);
            Ok(if demo {
                "Synthetic qNMR · 98% w/w · 140 mM"
            } else {
                "Internal-standard qNMR"
            }
            .into())
        }
        ParsedCommand::Gsd => {
            app.analysis.page = Page::Integrals;
            app.analysis.set_studio_mode(Studio1DMode::MultipletsGsd);
            app.analysis.queue_gsd_run();
            Ok("Switched to 1D Studio Multiplets & GSD (deconvolution queued)".into())
        }
        ParsedCommand::Mult => execute_mult_copy(app, ctx),
        ParsedCommand::Xfb => execute_xfb(app),
        ParsedCommand::Dynamics(kind) => {
            app.load_dynamics_demo(kind);
            Ok(format!("Opened Dynamics Studio ({})", kind.label()))
        }
        ParsedCommand::Svg => execute_svg_export(app, ctx),
        ParsedCommand::Report(fmt) => execute_report_export(app, fmt, ctx),
    }
}

fn execute_efp(app: &mut NmrReadApp) -> Result<String, String> {
    let anchor = active_1d_anchor(app).ok_or("No active 1D signal for efp")?;
    let chain = upstream_chain(app, anchor);
    let has_fft = chain
        .iter()
        .any(|&id| matches!(app.snarl.get_node(id), Some(NmrNode::Fft1D { .. })));
    let needs_df = chain.iter().any(|&id| {
        matches!(
            app.eval.outputs.get(&id),
            Some(NodeOutput::D1(s)) if s.domain == Domain::Time && !s.digital_filter_removed
        )
    }) && !chain.iter().any(|&id| {
        matches!(
            app.snarl.get_node(id),
            Some(NmrNode::RemoveDigitalFilter { .. })
        )
    });
    if needs_df {
        insert_time_domain_node(app, anchor, NmrNode::default_remove_digital_filter());
    }
    if !chain
        .iter()
        .any(|&id| matches!(app.snarl.get_node(id), Some(NmrNode::DcOffset { .. })))
    {
        insert_time_domain_node(app, anchor, NmrNode::default_dc_offset());
    }
    let _ = execute_lb(app, 0.3);
    if !chain
        .iter()
        .any(|&id| matches!(app.snarl.get_node(id), Some(NmrNode::ZeroFill { .. })))
    {
        insert_time_domain_node(app, anchor, NmrNode::default_zero_fill());
    }
    if !has_fft {
        insert_or_splice_1d(app, anchor, NmrNode::default_fft_1d());
    }
    let _ = execute_apk(app, true);
    Ok("Applied TopSpin efp pipeline (DC → EM 0.3 Hz → ZF 2x → FFT → Auto-Phase)".into())
}

fn execute_ft(app: &mut NmrReadApp) -> Result<String, String> {
    let anchor = active_1d_anchor(app).ok_or("No active 1D branch for ft")?;
    let chain = upstream_chain(app, anchor);
    if chain
        .iter()
        .any(|&id| matches!(app.snarl.get_node(id), Some(NmrNode::Fft1D { .. })))
    {
        app.dirty = true;
        return Ok("1D FFT already present on active branch (re-evaluating)".into());
    }
    insert_or_splice_1d(app, anchor, NmrNode::default_fft_1d());
    Ok("Inserted 1D FFT (ft)".into())
}

fn execute_apk(app: &mut NmrReadApp, allow_first_order: bool) -> Result<String, String> {
    let anchor = active_1d_anchor(app).ok_or("No active 1D branch for auto-phase")?;
    let chain = upstream_chain(app, anchor);
    if let Some(&phase_id) = chain
        .iter()
        .find(|&&id| matches!(app.snarl.get_node(id), Some(NmrNode::PhaseCorrect { .. })))
        && let Some(NmrNode::PhaseCorrect {
            auto_entropy,
            allow_first_order: allow_p1,
            ..
        }) = app.snarl.get_node_mut(phase_id)
    {
        *auto_entropy = true;
        *allow_p1 = allow_first_order;
        app.dirty = true;
        return Ok(if allow_first_order {
            "Updated PhaseCorrect to Auto PH0+PH1 (apk)".into()
        } else {
            "Updated PhaseCorrect to Auto PH0-only (apk0)".into()
        });
    }
    insert_or_splice_1d(
        app,
        anchor,
        NmrNode::PhaseCorrect {
            phi0_deg: 0.0,
            phi1_deg: 0.0,
            pivot_frac: 0.5,
            auto_entropy: true,
            allow_first_order,
        },
    );
    Ok(if allow_first_order {
        "Inserted Auto Phase PH0+PH1 (apk)".into()
    } else {
        "Inserted Auto Phase PH0-only (apk0)".into()
    })
}

fn execute_baseline(app: &mut NmrReadApp, target_method: BaselineMethod) -> Result<String, String> {
    let anchor = active_1d_anchor(app).ok_or("No active 1D branch for baseline correction")?;
    let chain = upstream_chain(app, anchor);
    if let Some(&bl_id) = chain.iter().find(|&&id| {
        matches!(
            app.snarl.get_node(id),
            Some(NmrNode::BaselineCorrect { .. })
        )
    }) && let Some(NmrNode::BaselineCorrect { method, .. }) = app.snarl.get_node_mut(bl_id)
    {
        *method = target_method;
        app.dirty = true;
        return Ok(format!("Updated baseline node to {target_method:?}"));
    }
    insert_or_splice_1d(
        app,
        anchor,
        NmrNode::BaselineCorrect {
            method: target_method,
            lambda_exp: 6.0,
            poly_degree: 3,
        },
    );
    Ok(format!("Inserted {target_method:?} baseline correction"))
}

fn execute_lb(app: &mut NmrReadApp, hz: f64) -> Result<String, String> {
    let anchor = active_1d_anchor(app).ok_or("No active 1D branch for lb")?;
    let chain = upstream_chain(app, anchor);
    if let Some(&apod_id) = chain
        .iter()
        .find(|&&id| matches!(app.snarl.get_node(id), Some(NmrNode::Apodization { .. })))
        && let Some(NmrNode::Apodization { config }) = app.snarl.get_node_mut(apod_id)
    {
        config.window = WindowType::Exponential;
        config.lb_hz = hz;
        app.dirty = true;
        return Ok(format!("Set exponential apodization LB = {hz:.2} Hz"));
    }
    insert_time_domain_node(
        app,
        anchor,
        NmrNode::Apodization {
            config: ApodizationConfig {
                window: WindowType::Exponential,
                lb_hz: hz,
                ..Default::default()
            },
        },
    );
    Ok(format!(
        "Inserted Exponential Apodization (LB = {hz:.2} Hz)"
    ))
}

fn execute_si(app: &mut NmrReadApp, size: usize) -> Result<String, String> {
    let anchor = active_1d_anchor(app).ok_or("No active 1D branch for si")?;
    let chain = upstream_chain(app, anchor);
    if let Some(&zf_id) = chain
        .iter()
        .find(|&&id| matches!(app.snarl.get_node(id), Some(NmrNode::ZeroFill { .. })))
        && let Some(NmrNode::ZeroFill { target_len, .. }) = app.snarl.get_node_mut(zf_id)
    {
        *target_len = Some(size);
        app.dirty = true;
        return Ok(format!("Set ZeroFill target size SI = {size}"));
    }
    insert_time_domain_node(
        app,
        anchor,
        NmrNode::ZeroFill {
            multiplier: 2,
            target_len: Some(size),
        },
    );
    Ok(format!("Inserted ZeroFill (SI = {size})"))
}

fn execute_sref(app: &mut NmrReadApp, solvent_raw: String) -> Result<String, String> {
    let anchor = active_1d_anchor(app).ok_or("No active 1D branch for sref")?;
    let solvent = if solvent_raw.eq_ignore_ascii_case("auto") {
        app.first_visible_1d()
            .and_then(|s| s.meta.solvent.clone())
            .unwrap_or_else(|| "CDCl3".into())
    } else {
        parse_solvent_id(&solvent_raw)
            .map(|id| id.display_name().to_string())
            .unwrap_or(solvent_raw)
    };
    let chain = upstream_chain(app, anchor);
    if let Some(&ref_id) = chain.iter().find(|&&id| {
        matches!(
            app.snarl.get_node(id),
            Some(NmrNode::AutoReference1D { .. })
        )
    }) && let Some(NmrNode::AutoReference1D { solvent: s, .. }) = app.snarl.get_node_mut(ref_id)
    {
        *s = solvent.clone();
        app.dirty = true;
        return Ok(format!("Updated solvent auto-reference to {solvent}"));
    }
    insert_or_splice_1d(
        app,
        anchor,
        NmrNode::AutoReference1D {
            solvent: solvent.clone(),
            search_window_ppm: 0.35,
        },
    );
    Ok(format!("Inserted Solvent Auto-Reference ({solvent})"))
}

fn execute_pp(app: &mut NmrReadApp, snr: f64) -> Result<String, String> {
    let anchor = active_1d_anchor(app).ok_or("No active 1D branch for peak picking")?;
    let source = if matches!(
        app.snarl.get_node(anchor),
        Some(NmrNode::SpectrumPlot1D { .. })
    ) {
        app.snarl
            .wires()
            .find(|(_, in_pin)| in_pin.node == anchor && in_pin.input == 0)
            .map(|(out_pin, _)| out_pin.node)
            .unwrap_or(anchor)
    } else {
        anchor
    };
    let pos = app
        .snarl
        .get_node_info(source)
        .map_or(egui::pos2(500.0, 260.0), |info| {
            egui::pos2(info.pos.x + 120.0, info.pos.y + 220.0)
        });
    let pk_id = app.snarl.insert_node(
        pos,
        NmrNode::PeakPick {
            snr_threshold: snr,
            min_separation_pts: 4,
            use_magnitude: false,
        },
    );
    app.snarl.connect(
        OutPinId {
            node: source,
            output: 0,
        },
        InPinId {
            node: pk_id,
            input: 0,
        },
    );
    if matches!(
        app.snarl.get_node(anchor),
        Some(NmrNode::SpectrumPlot1D { .. })
    ) {
        let existing: Vec<OutPinId> = app
            .snarl
            .wires()
            .filter_map(|(o, i)| (i.node == anchor && i.input == 1).then_some(o))
            .collect();
        for remote in existing {
            app.snarl.disconnect(
                remote,
                InPinId {
                    node: anchor,
                    input: 1,
                },
            );
        }
        app.snarl.connect(
            OutPinId {
                node: pk_id,
                output: 0,
            },
            InPinId {
                node: anchor,
                input: 1,
            },
        );
    }
    app.dirty = true;
    Ok(format!("Picked peaks (SNR ≥ {snr:.1}) wired to branch"))
}

fn execute_mult_copy(app: &mut NmrReadApp, ctx: Option<&egui::Context>) -> Result<String, String> {
    app.analysis.page = Page::Integrals;
    app.analysis.set_studio_mode(Studio1DMode::MultipletsGsd);
    app.analysis.queue_gsd_run();
    let Some(sig) = app.first_visible_1d() else {
        return Ok("Switched to 1D Studio Multiplets & GSD".into());
    };
    let multiplets = analyze_multiplets_from_signal(&sig, &MultipletOptions::default())?;
    let report = format_multiplet_report(
        &multiplets,
        &sig.meta.axis.nucleus,
        sig.meta.axis.spectrometer_freq_mhz,
        sig.meta.solvent.as_deref(),
        JournalStyle::Acs,
        JournalFormat::PlainText,
    );
    if let Some(c) = ctx {
        c.copy_text(report.text.clone());
        Ok(format!(
            "Copied ACS multiplet text ({} multiplets)",
            report.multiplets.len()
        ))
    } else {
        Ok(format!(
            "Analyzed {} multiplets: {}",
            report.multiplets.len(),
            report.text
        ))
    }
}

fn execute_xfb(app: &mut NmrReadApp) -> Result<String, String> {
    let anchor = active_2d_anchor(app).ok_or("No 2D dataset in graph for xfb")?;
    let chain = upstream_chain(app, anchor);
    if let Some(&fft_id) = chain
        .iter()
        .find(|&&id| matches!(app.snarl.get_node(id), Some(NmrNode::Fft2D { .. })))
    {
        if let Some(NmrNode::Fft2D { transform_f1, .. }) = app.snarl.get_node_mut(fft_id) {
            *transform_f1 = true;
        }
        app.analysis.page = Page::Explorer;
        app.analysis.plane = Some(anchor.0);
        app.dirty = true;
        return Ok("Executed 2D FFT (xfb) & opened 2D Explorer".into());
    }
    let fft_id = if matches!(
        app.snarl.get_node(anchor),
        Some(NmrNode::HeatmapPlot2D { .. })
    ) {
        splice_before_node(app, anchor, NmrNode::default_fft_2d()).unwrap_or(anchor)
    } else {
        let pos = app
            .snarl
            .get_node_info(anchor)
            .map_or(egui::pos2(360.0, 200.0), |info| {
                egui::pos2(info.pos.x + 280.0, info.pos.y)
            });
        let id = app.snarl.insert_node(pos, NmrNode::default_fft_2d());
        app.snarl.connect(
            OutPinId {
                node: anchor,
                output: 0,
            },
            InPinId { node: id, input: 0 },
        );
        id
    };
    app.analysis.page = Page::Explorer;
    app.analysis.plane = Some(
        if matches!(
            app.snarl.get_node(anchor),
            Some(NmrNode::HeatmapPlot2D { .. })
        ) {
            anchor.0
        } else {
            fft_id.0
        },
    );
    app.dirty = true;
    Ok("Inserted 2D FFT (xfb) & opened 2D Explorer".into())
}

fn execute_svg_export(app: &mut NmrReadApp, ctx: Option<&egui::Context>) -> Result<String, String> {
    if app.analysis.page == Page::Explorer {
        let sig2d = app
            .first_visible_2d()
            .ok_or("No visible 2D frequency plane to export as SVG")?;
        let bytes = build_2d_svg_bytes(
            &sig2d,
            None,
            ContourOptions::default(),
            &SvgOptions {
                title: Some(sig2d.meta.title.clone()),
                ..Default::default()
            },
            None,
            true,
        )?;
        if let Some(c) = ctx {
            trigger_save_bytes("spectrum-2d.svg".into(), bytes, app.tx.clone(), c.clone());
        }
        return Ok("Exporting 2D publication SVG (spectrum-2d.svg)".into());
    }
    let bytes = app.active_svg()?;
    if let Some(c) = ctx {
        trigger_save_bytes("spectrum-1d.svg".into(), bytes, app.tx.clone(), c.clone());
    }
    Ok("Exporting 1D publication SVG (spectrum-1d.svg)".into())
}

fn execute_report_export(
    app: &mut NmrReadApp,
    fmt: ReportFormat,
    ctx: Option<&egui::Context>,
) -> Result<String, String> {
    let (filename, bytes) = app.active_report(fmt)?;
    if let Some(c) = ctx {
        trigger_save_bytes(filename.clone(), bytes, app.tx.clone(), c.clone());
    }
    Ok(format!("Exporting analytical report ({filename})"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::WorkflowPreset;

    #[test]
    fn parse_all_topspin_commands_and_sizes() {
        assert_eq!(parse_command("efp").unwrap(), ParsedCommand::Efp);
        assert_eq!(parse_command("/ft").unwrap(), ParsedCommand::Ft);
        assert_eq!(
            parse_command("ht").unwrap(),
            ParsedCommand::Ht { exact: false }
        );
        assert_eq!(
            parse_command("ht exact").unwrap(),
            ParsedCommand::Ht { exact: true }
        );
        assert_eq!(
            parse_command("apk").unwrap(),
            ParsedCommand::Apk {
                allow_first_order: true
            }
        );
        assert_eq!(
            parse_command("apk0").unwrap(),
            ParsedCommand::Apk {
                allow_first_order: false
            }
        );
        assert_eq!(parse_command("abs").unwrap(), ParsedCommand::Abs);
        assert_eq!(parse_command("airpls").unwrap(), ParsedCommand::AirPls);
        assert_eq!(parse_command("lb 0.35").unwrap(), ParsedCommand::Lb(0.35));
        assert_eq!(parse_command("si 32k").unwrap(), ParsedCommand::Si(32768));
        assert_eq!(parse_command("si 16384").unwrap(), ParsedCommand::Si(16384));
        assert_eq!(
            parse_command("sref cdcl3").unwrap(),
            ParsedCommand::Sref("cdcl3".into())
        );
        assert_eq!(
            parse_command("lp 12 48").unwrap(),
            ParsedCommand::Lp {
                order: 12,
                predict_points: 48
            }
        );
        assert_eq!(parse_command("solv").unwrap(), ParsedCommand::Solv);
        assert_eq!(
            parse_command("pp 8.5").unwrap(),
            ParsedCommand::Pp(Some(8.5))
        );
        assert_eq!(parse_command("int").unwrap(), ParsedCommand::Int);
        assert_eq!(
            parse_command("qnmr").unwrap(),
            ParsedCommand::Qnmr { demo: false }
        );
        assert_eq!(
            parse_command("/qnmr demo").unwrap(),
            ParsedCommand::Qnmr { demo: true }
        );
        assert!(parse_command("qnmr other").is_err());
        assert_eq!(parse_command("gsd").unwrap(), ParsedCommand::Gsd);
        assert_eq!(parse_command("acs").unwrap(), ParsedCommand::Mult);
        assert_eq!(parse_command("xfb").unwrap(), ParsedCommand::Xfb);
        assert_eq!(
            parse_command("dosy").unwrap(),
            ParsedCommand::Dynamics(SyntheticPseudo2DKind::Dosy)
        );
        assert_eq!(parse_command("svg").unwrap(), ParsedCommand::Svg);
        assert_eq!(
            parse_command("report md").unwrap(),
            ParsedCommand::Report(ReportFormat::Markdown)
        );
        assert_eq!(parse_command("help").unwrap(), ParsedCommand::Help);
        assert!(parse_command("bogus_cmd").is_err());
        assert!(parse_command("sref not_a_solvent").is_err());
    }

    #[test]
    fn command_dag_mutations_preserve_valid_evaluating_graph() {
        let mut app = NmrReadApp::default();
        app.preset(WorkflowPreset::EthanolIntegration);
        let ctx = egui::Context::default();
        app.refresh_graph(&ctx);

        for cmd_str in ["lb 0.4", "si 32k", "apk", "abs", "pp 6.0", "ht", "efp"] {
            let parsed = parse_command(cmd_str).expect(cmd_str);
            execute_parsed_command(&mut app, parsed, None)
                .unwrap_or_else(|e| panic!("command '{cmd_str}' failed: {e}"));
        }
        app.refresh_graph(&ctx);
        assert!(
            app.eval.errors.is_empty(),
            "DAG errors after TopSpin macros: {:?}",
            app.eval.errors
        );
        // Verify sref inserts AutoReference1D cleanly onto the active branch.
        execute_parsed_command(&mut app, parse_command("sref cdcl3").unwrap(), None).unwrap();
        assert!(app.snarl.nodes().any(|n| matches!(
            n,
            NmrNode::AutoReference1D { solvent, .. } if solvent == "CDCl3"
        )));
        assert!(app.snarl.nodes().any(|n| matches!(
            n,
            NmrNode::ZeroFill {
                target_len: Some(32768),
                ..
            }
        )));
        assert!(app.snarl.nodes().any(|n| matches!(
            n,
            NmrNode::BaselineCorrect {
                method: BaselineMethod::ArPls,
                ..
            }
        )));
    }

    #[test]
    fn xfb_and_dynamics_commands_switch_pages_cleanly() {
        let mut app = NmrReadApp::default();
        app.preset(WorkflowPreset::Cosy2D);
        let ctx = egui::Context::default();
        app.refresh_graph(&ctx);

        execute_parsed_command(&mut app, ParsedCommand::Xfb, None).unwrap();
        assert_eq!(app.analysis.page, Page::Explorer);

        execute_parsed_command(
            &mut app,
            ParsedCommand::Dynamics(SyntheticPseudo2DKind::Dosy),
            None,
        )
        .unwrap();
        app.refresh_graph(&ctx);
        assert_eq!(app.analysis.page, Page::Dynamics);
        assert!(app.eval.errors.is_empty(), "{:?}", app.eval.errors);
    }
}
