//! Mnova-class 1D Studio state, sub-mode navigation, shared solvent/impurity
//! plot overlay, and unified analytical report assembly.

use super::studio1d_compare::CompareStudioState;
use super::studio1d_deconv::DeconvMultipletState;
use super::studio1d_phase::PhaseRefState;
use super::studio1d_screen::ScreenStudioState;
use crate::a11y;
use egui::{Color32, Ui};
use egui_plot::{LineStyle, PlotPoint, PlotUi, Text, VLine};
use nmr_core::{
    Nucleus, OverlapWarning, Signal1D, SolventId, SvgTheme, impurity_peaks, parse_solvent_id,
    residual_solvent_peaks,
};
use nmr_dsp::solvents::find_impurity_overlaps;

/// Focused sub-modes inside `1D Studio` (evolving `Page::Integrals`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Studio1DMode {
    PhaseRef,
    #[default]
    IntegralsQnmr,
    Qnmr,
    MultipletsGsd,
    Compare,
    Screen,
}

impl Studio1DMode {
    pub const ALL: [Self; 6] = [
        Self::PhaseRef,
        Self::IntegralsQnmr,
        Self::Qnmr,
        Self::MultipletsGsd,
        Self::Compare,
        Self::Screen,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::PhaseRef => "Phase & Ref",
            Self::IntegralsQnmr => "Integrals",
            Self::Qnmr => "qNMR",
            Self::MultipletsGsd => "Multiplets & GSD",
            Self::Compare => "Compare",
            Self::Screen => "Screen",
        }
    }
}

/// Ephemeral interactive state for the sub-modes of `1D Studio`.
pub(super) struct Studio1DState {
    pub mode: Studio1DMode,
    pub overlay_enabled: bool,
    pub solvent: SolventId,
    source: Option<(usize, u64)>,
    analysis_solvent: SolventId,
    source_mhz: Option<f64>,
    pub svg_theme: SvgTheme,
    pub phase: PhaseRefState,
    pub deconv: DeconvMultipletState,
    pub compare: CompareStudioState,
    pub screen: ScreenStudioState,
    pub pending_auto_regions: bool,
    pub pending_gsd_run: bool,
}

impl Default for Studio1DState {
    fn default() -> Self {
        Self {
            mode: Studio1DMode::IntegralsQnmr,
            overlay_enabled: false,
            solvent: SolventId::CdCl3,
            source: None,
            analysis_solvent: SolventId::CdCl3,
            source_mhz: None,
            svg_theme: SvgTheme::Light,
            phase: PhaseRefState::default(),
            deconv: DeconvMultipletState::default(),
            compare: CompareStudioState::default(),
            screen: ScreenStudioState::default(),
            pending_auto_regions: false,
            pending_gsd_run: false,
        }
    }
}

impl Studio1DState {
    /// Called before rendering even the export menu, including on modes that
    /// do not run deconvolution or screening. Node IDs alone can be reused.
    pub fn sync_source(&mut self, node_id: usize, revision: u64, sig: &Signal1D) {
        if self.source != Some((node_id, revision)) || self.source_mhz != sig.known_sf_mhz() {
            self.source_mhz = sig.known_sf_mhz();
            let same_node = self.source.is_some_and(|(id, _)| id == node_id);
            self.invalidate();
            self.source = Some((node_id, revision));
            if !same_node {
                self.solvent = sig
                    .meta
                    .solvent
                    .as_deref()
                    .and_then(parse_solvent_id)
                    .unwrap_or(SolventId::CdCl3);
                self.screen.enabled_compounds.clear();
            }
        }
        self.sync_solvent(sig);
    }

    pub fn owns_source(&self, id: usize) -> bool {
        self.source.is_some_and(|(node, _)| node == id)
    }

    pub fn sync_solvent(&mut self, sig: &Signal1D) {
        if self.analysis_solvent != self.solvent {
            self.analysis_solvent = self.solvent;
            self.screen.invalidate();
            if self.deconv.report.is_some() {
                self.deconv.rebuild_report(sig, self.solvent);
            }
        }
    }

    pub fn invalidate(&mut self) {
        self.deconv.invalidate();
        self.screen.invalidate();
        self.phase.invalidate();
    }

    /// Compute active solvent/impurity overlap warnings for `regions` (`(from_ppm, to_ppm)`).
    pub fn region_overlaps(&self, sig: &Signal1D, regions: &[(f64, f64)]) -> Vec<OverlapWarning> {
        if regions.is_empty() {
            return Vec::new();
        }
        let nucleus = Nucleus::parse(&sig.meta.axis.nucleus);
        let mut warnings = find_impurity_overlaps(regions, self.solvent, &nucleus, 0.04);
        warnings.extend(self.screen.region_overlaps(regions, self.solvent));
        warnings
    }
}

/// Accessible solvent combo box shared across 1D Studio panels.
pub(super) fn solvent_combo(
    ui: &mut Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    solvent: &mut SolventId,
    include_standards: bool,
) -> bool {
    let mut changed = false;
    let list: &[SolventId] = if include_standards {
        &SolventId::ALL
    } else {
        &SolventId::ALL_DEUTERATED
    };
    a11y::labeled_combo_box(
        ui,
        id_salt,
        "NMR reference solvent",
        solvent.display_name(),
        Some(112.0),
        |ui| {
            for &s in list {
                if ui.selectable_value(solvent, s, s.display_name()).changed() {
                    changed = true;
                }
            }
        },
    );
    changed
}

/// Render toggleable vertical residual-solvent and common lab-impurity markers on any 1D plot.
pub(super) fn draw_solvent_impurity_markers(
    plot_ui: &mut PlotUi<'_>,
    sig: &Signal1D,
    solvent: SolventId,
    top_y: f64,
) {
    if sig.len() < 2 {
        return;
    }
    let ax = &sig.meta.axis;
    let hi = ax.index_to_ppm(0, sig.len());
    let lo = ax.index_to_ppm(sig.len() - 1, sig.len());
    let (ppm_min, ppm_max) = (hi.min(lo), hi.max(lo));
    let nucleus = Nucleus::parse(&ax.nucleus);
    let label_y = if top_y > 0.0 { top_y * 0.96 } else { 1.0 };

    let solv_color = Color32::from_rgb(255, 202, 88);
    for pk in residual_solvent_peaks(solvent, &nucleus) {
        if !(ppm_min..=ppm_max).contains(&pk.ppm) {
            continue;
        }
        let name = format!(
            "{} ({:.2} ppm, {})",
            solvent.display_name(),
            pk.ppm,
            pk.multiplicity
        );
        plot_ui.vline(
            VLine::new(&name, -pk.ppm)
                .color(solv_color.gamma_multiply(0.85))
                .style(LineStyle::dashed_dense())
                .width(1.2),
        );
        plot_ui.text(
            Text::new(
                format!("solv_lbl_{:.3}", pk.ppm),
                PlotPoint::new(-pk.ppm, label_y),
                solvent.display_name(),
            )
            .color(solv_color),
        );
    }

    let imp_color = Color32::from_rgb(244, 143, 177);
    let mut last_labeled_ppm = f64::NEG_INFINITY;
    for imp in impurity_peaks(solvent, &nucleus) {
        if !(ppm_min..=ppm_max).contains(&imp.ppm) {
            continue;
        }
        let title = format!(
            "{} {} ({:.2} ppm, {})",
            imp.compound, imp.group, imp.ppm, imp.multiplicity
        );
        plot_ui.vline(
            VLine::new(&title, -imp.ppm)
                .color(imp_color.gamma_multiply(0.45))
                .style(LineStyle::dotted_dense())
                .width(1.0),
        );
        // Space captions to prevent text overlap across dense aliphatic impurities.
        if (imp.ppm - last_labeled_ppm).abs() >= 0.28 {
            last_labeled_ppm = imp.ppm;
            plot_ui.text(
                Text::new(
                    format!("imp_{}_{:.2}", imp.compound, imp.ppm),
                    PlotPoint::new(-imp.ppm, label_y * 0.86),
                    imp.compound,
                )
                .color(imp_color.gamma_multiply(0.85)),
            );
        }
    }
}

/// Format an accessible tooltip listing hover-matched solvent/impurity resonances near `ppm`.
pub(super) fn impurity_tooltip_suffix(sig: &Signal1D, solvent: SolventId, ppm: f64) -> String {
    let nucleus = Nucleus::parse(&sig.meta.axis.nucleus);
    let mut hits = Vec::new();
    for pk in residual_solvent_peaks(solvent, &nucleus) {
        if (pk.ppm - ppm).abs() <= 0.08 {
            hits.push(format!(
                "Solvent {} ({:.2} ppm, {})",
                solvent.display_name(),
                pk.ppm,
                pk.multiplicity
            ));
        }
    }
    for imp in impurity_peaks(solvent, &nucleus) {
        if (imp.ppm - ppm).abs() <= 0.06 {
            hits.push(format!(
                "Impurity: {} {} ({:.2} ppm, {})",
                imp.compound, imp.group, imp.ppm, imp.multiplicity
            ));
        }
    }
    if hits.is_empty() {
        String::new()
    } else {
        format!(
            "\n{}",
            hits.into_iter().take(3).collect::<Vec<_>>().join("\n")
        )
    }
}
