use super::studio1d::{draw_solvent_impurity_markers, impurity_tooltip_suffix};
use super::studio1d_qnmr::QnmrPanel;
use super::{
    Action, CYAN, CompareSpectrum, GOLD, MINT, observe_frequency, spectrum_plot, trace_styled,
};
use crate::a11y;
use crate::trace_cache::{TraceCache, TraceChannel, viewport_from_plot_memory};
use egui::{Color32, DragValue, Ui};
use egui_plot::{
    HoverPosition, Legend, Line, LineStyle, PlotBounds, PlotPoint, PlotPoints, Span, Text, VLine,
};
use nmr_core::{IntegralRegion, OverlapWarning, Signal1D, SolventId};
use nmr_core::{QnmrMethod, QnmrResult};
use nmr_dsp::measure::{
    MeasureOptions, Measurement, Region, auto_regions, batch_measurements_csv, check_batch_axis,
    measurements_csv, quantify,
};
use nmr_workflow::IntegralSettings;
use serde::{Deserialize, Serialize};

const CLOSEUPS_PER_PAGE: usize = 4;

struct CompareCache {
    id: usize,
    name: String,
    color: Color32,
    compatible: bool,
    axis_error: Option<String>,
    result: Result<Vec<Measurement>, String>,
}

#[derive(Serialize, Deserialize)]
#[serde(default)]
pub struct Integrals {
    regions: Vec<Region>,
    pub opts: MeasureOptions,
    padding: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    qnmr: Option<QnmrMethod>,
    #[serde(skip)]
    panel: QnmrPanel,
    #[serde(skip)]
    new_from_ppm: f64,
    #[serde(skip)]
    new_to_ppm: f64,
    #[serde(skip)]
    start: Option<f64>,
    #[serde(skip)]
    zoom: Option<(f64, f64)>,
    #[serde(skip)]
    cached: Option<Result<Vec<Measurement>, String>>,
    #[serde(skip)]
    cached_compare_ids: Vec<usize>,
    #[serde(skip)]
    cached_compare: Option<Vec<CompareCache>>,
    #[serde(skip)]
    undo: Option<(Vec<Region>, MeasureOptions, Option<QnmrMethod>)>,
    #[serde(skip)]
    notice: String,
    #[serde(skip)]
    trace_cache: TraceCache,
    #[serde(skip)]
    detail_cache: TraceCache,
    #[serde(skip)]
    max_real: Option<f64>,
    #[serde(skip)]
    closeup_page: usize,
    #[serde(skip)]
    selected_region: Option<usize>,
    #[serde(skip)]
    hovered_region: Option<usize>,
    #[serde(skip)]
    pin_selected: bool,
    #[serde(skip)]
    show_step_curves: bool,
}

impl Default for Integrals {
    fn default() -> Self {
        Self {
            regions: Vec::new(),
            opts: MeasureOptions::default(),
            padding: 0.04,
            qnmr: None,
            panel: QnmrPanel::default(),
            new_from_ppm: 2.0,
            new_to_ppm: 1.0,
            start: None,
            zoom: None,
            cached: None,
            cached_compare_ids: Vec::new(),
            cached_compare: None,
            undo: None,
            notice: String::new(),
            trace_cache: TraceCache::default(),
            detail_cache: TraceCache::default(),
            max_real: None,
            closeup_page: 0,
            selected_region: None,
            hovered_region: None,
            pin_selected: false,
            show_step_curves: true,
        }
    }
}

pub(super) fn closeup_indices(
    total: usize,
    page: usize,
    per_page: usize,
    selected: Option<usize>,
    pin_selected: bool,
) -> (usize, usize, Vec<usize>) {
    if total == 0 || per_page == 0 {
        return (0, 0, Vec::new());
    }
    let page_count = total.div_ceil(per_page);
    let clamped_page = page.min(page_count - 1);
    if pin_selected && let Some(sel) = selected.filter(|&i| i < total) {
        return (clamped_page, page_count, vec![sel]);
    }
    let start = clamped_page * per_page;
    let end = (start + per_page).min(total);
    (clamped_page, page_count, (start..end).collect())
}

pub(super) fn region_plot_bounds(
    primary: &Signal1D,
    comparisons: &[&Signal1D],
    from_ppm: f64,
    to_ppm: f64,
) -> Option<([f64; 2], [f64; 2])> {
    let hi = from_ppm.max(to_ppm);
    let lo = from_ppm.min(to_ppm);
    let span = hi - lo;
    if !span.is_finite() || span <= 0.0 {
        return None;
    }
    let x_margin = 0.15 * span;
    let x_min = -hi - x_margin;
    let x_max = -lo + x_margin;

    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for sig in std::iter::once(&primary).chain(comparisons.iter()) {
        let n = sig.len();
        if n < 2 {
            continue;
        }
        let ax = &sig.meta.axis;
        let first = ax.index_to_ppm(0, n);
        let step = ax.bin_width_ppm(n);
        if !step.is_finite() || step <= 0.0 {
            continue;
        }
        let start = (((first - hi) / step).floor().max(0.0) as usize).min(n);
        let stop = ((((first - lo) / step).ceil().max(0.0) as usize).saturating_add(1)).min(n);
        for c in &sig.data[start..stop] {
            if c.re.is_finite() {
                y_min = y_min.min(c.re);
                y_max = y_max.max(c.re);
            }
        }
    }
    if !y_min.is_finite() || !y_max.is_finite() {
        return None;
    }
    let y_span = (y_max - y_min).abs();
    let y_pad = if y_span > 0.0 {
        0.15 * y_span
    } else {
        y_max.abs().max(1.0) * 0.15
    };
    Some(([x_min, y_min - y_pad], [x_max, y_max + y_pad]))
}

fn multi_source_json(samples: &[(&str, &[Measurement])]) -> Vec<u8> {
    let mut table = Vec::new();
    for (source, rows) in samples {
        for row in *rows {
            if let Ok(mut entry) = serde_json::to_value(row) {
                entry["source"] = serde_json::json!(source);
                table.push(entry);
            }
        }
    }
    serde_json::to_vec_pretty(&table).unwrap_or_default()
}

fn evaluate_comparisons(
    primary: &Signal1D,
    regions: &[Region],
    opts: &MeasureOptions,
    comparisons: &[CompareSpectrum<'_>],
) -> Vec<CompareCache> {
    comparisons
        .iter()
        .map(|cmp| {
            let Some(sig) = cmp.signal else {
                let err = "Selected output unavailable.".to_owned();
                return CompareCache {
                    id: cmp.id,
                    name: cmp.name.clone(),
                    color: cmp.color,
                    compatible: false,
                    axis_error: Some(err.clone()),
                    result: Err(err),
                };
            };
            let mut nucleus = None;
            let axis_check = check_batch_axis(primary, regions, &mut nucleus)
                .and_then(|()| check_batch_axis(sig, regions, &mut nucleus));
            match axis_check {
                Err(err) => CompareCache {
                    id: cmp.id,
                    name: cmp.name.clone(),
                    color: cmp.color,
                    compatible: false,
                    axis_error: Some(err.clone()),
                    result: Err(err),
                },
                Ok(()) => {
                    let result = if regions.is_empty() {
                        Ok(Vec::new())
                    } else {
                        quantify(sig, regions, opts)
                    };
                    CompareCache {
                        id: cmp.id,
                        name: cmp.name.clone(),
                        color: cmp.color,
                        compatible: true,
                        axis_error: None,
                        result,
                    }
                }
            }
        })
        .collect()
}

impl Integrals {
    pub fn ethanol() -> Self {
        Self::from_settings(IntegralSettings::ethanol())
    }

    pub fn from_settings(settings: IntegralSettings) -> Self {
        Self {
            regions: settings.regions,
            opts: settings.opts,
            padding: settings.padding,
            qnmr: settings.qnmr,
            ..Default::default()
        }
    }

    pub fn to_settings(&self) -> IntegralSettings {
        IntegralSettings {
            regions: self.regions.clone(),
            opts: self.opts,
            padding: self.padding,
            qnmr: self.qnmr.clone(),
        }
    }

    pub fn qnmr_for_report(&self, sig: &Signal1D) -> Result<Option<QnmrResult>, String> {
        self.qnmr
            .as_ref()
            .map(|m| nmr_dsp::qnmr::evaluate_qnmr(sig, &self.regions, self.opts.local_baseline, m))
            .transpose()
    }

    pub fn show_qnmr(&mut self, ui: &mut Ui, sig: &Signal1D) -> Option<Action> {
        let old = self.opts.local_baseline;
        let action = self.panel.show(
            ui,
            sig,
            &self.regions,
            &mut self.opts.local_baseline,
            &mut self.qnmr,
        );
        if old != self.opts.local_baseline {
            self.invalidate_results();
        }
        action
    }

    pub fn invalidate(&mut self) {
        self.panel.invalidate();
        self.cached = None;
        self.cached_compare = None;
        self.cached_compare_ids.clear();
        self.start = None;
        self.zoom = None;
        self.notice.clear();
        self.trace_cache.clear();
        self.detail_cache.clear();
        self.max_real = None;
    }

    fn invalidate_results(&mut self) {
        self.panel.invalidate();
        self.cached = None;
        self.cached_compare = None;
    }

    fn remember(&mut self) {
        self.undo = Some((self.regions.clone(), self.opts, self.qnmr.clone()));
        self.invalidate();
    }

    fn remove(&mut self, index: usize) {
        self.remember();
        let removed = self.regions.remove(index);
        if let Some(m) = &mut self.qnmr {
            if m.standard.region == removed.label.trim() {
                m.standard.region.clear();
            }
            m.analyte_regions
                .retain(|s| s.region != removed.label.trim());
        }
        self.opts.reference = self.opts.reference.and_then(|(i, n)| match i.cmp(&index) {
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some((i - 1, n)),
            std::cmp::Ordering::Less => Some((i, n)),
        });
        self.selected_region = self.selected_region.and_then(|i| match i.cmp(&index) {
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(i - 1),
            std::cmp::Ordering::Less => Some(i),
        });
    }

    fn add_region(&mut self, from_ppm: f64, to_ppm: f64) -> bool {
        if !from_ppm.is_finite() || !to_ppm.is_finite() || (from_ppm - to_ppm).abs() < 1e-10 {
            self.notice = "From ppm and To ppm must be distinct finite values.".into();
            return false;
        }
        self.remember();
        let mut n = self.regions.len() + 1;
        while self.regions.iter().any(|r| r.label == format!("R{n}")) {
            n += 1;
        }
        self.regions.push(Region {
            label: format!("R{n}"),
            from_ppm: from_ppm.max(to_ppm),
            to_ppm: from_ppm.min(to_ppm),
        });
        self.selected_region = Some(self.regions.len() - 1);
        true
    }

    fn click(&mut self, ppm: f64) {
        if let Some(a) = self.start.take() {
            if (ppm - a).abs() < 1e-10 {
                return;
            }
            self.add_region(a, ppm);
        } else {
            self.start = Some(ppm);
        }
    }

    pub fn regions(&self) -> &[Region] {
        &self.regions
    }

    pub fn notice(&self) -> &str {
        &self.notice
    }

    pub fn can_undo(&self) -> bool {
        self.undo.is_some()
    }

    pub fn has_cached_measurements(&self) -> bool {
        self.cached.is_some()
    }

    pub fn clear_regions(&mut self) {
        self.remember();
        self.qnmr = None;
        self.regions.clear();
        self.opts.reference = None;
        self.selected_region = None;
    }

    pub fn undo_list_edit(&mut self) -> bool {
        if let Some((prior, opts, method)) = self.undo.take() {
            self.regions = prior;
            self.qnmr = method;
            self.opts = opts;
            self.invalidate();
            true
        } else {
            false
        }
    }

    pub fn select_reference(&mut self, index: usize) -> bool {
        if index >= self.regions.len() {
            return false;
        }
        self.opts.reference = Some((index, self.opts.reference.map_or(1., |(_, n)| n)));
        self.invalidate_results();
        true
    }

    pub fn unlink_reference(&mut self) -> bool {
        if self.opts.reference.take().is_some() {
            self.invalidate_results();
            true
        } else {
            false
        }
    }

    pub fn set_observe_frequency_override(&mut self, sf_mhz: Option<f64>) {
        if self.opts.sf_mhz != sf_mhz {
            self.opts.sf_mhz = sf_mhz;
            self.invalidate_results();
        }
    }

    pub fn ensure_measurements(&mut self, s: &Signal1D) -> Result<Vec<Measurement>, String> {
        self.cached
            .get_or_insert_with(|| quantify(s, &self.regions, &self.opts))
            .clone()
    }

    pub(super) fn sync_compare_cache(&mut self, s: &Signal1D, comparisons: &[CompareSpectrum<'_>]) {
        let compare_ids: Vec<usize> = comparisons.iter().map(|c| c.id).collect();
        if compare_ids != self.cached_compare_ids {
            self.cached_compare_ids = compare_ids;
            self.cached_compare = None;
            self.trace_cache.clear();
            self.detail_cache.clear();
        }
        if self.cached_compare.is_none() && !comparisons.is_empty() {
            self.cached_compare = Some(evaluate_comparisons(
                s,
                &self.regions,
                &self.opts,
                comparisons,
            ));
        }
    }

    pub fn export_spectrum_csv(&mut self, s: &Signal1D) -> Option<Action> {
        let mut copy = s.clone();
        if let Some(sf) = self.opts.sf_mhz
            && let Err(e) = copy.set_observe_frequency(sf)
        {
            self.notice = e.into();
            return None;
        }
        Some(Action::Export(
            "spectrum.csv".into(),
            nmr_io::export::export_axis_csv(&copy).into_bytes(),
        ))
    }

    fn export_samples<'a>(
        &'a self,
        primary_name: &'a str,
        rows: &'a [Measurement],
    ) -> Vec<(&'a str, &'a [Measurement])> {
        let mut export_samples: Vec<(&str, &[Measurement])> = vec![(primary_name, rows)];
        if let Some(entries) = &self.cached_compare {
            for entry in entries {
                if entry.compatible
                    && let Ok(cmp_rows) = &entry.result
                {
                    export_samples.push((entry.name.as_str(), cmp_rows.as_slice()));
                }
            }
        }
        export_samples
    }

    pub fn build_integrals_csv_export(&self, primary_name: &str, rows: &[Measurement]) -> Action {
        let export_samples = self.export_samples(primary_name, rows);
        let csv = if export_samples.len() > 1 {
            batch_measurements_csv(&export_samples)
        } else {
            measurements_csv(rows)
        };
        Action::Export("integrals.csv".into(), csv.into_bytes())
    }

    pub fn build_integrals_json_export(
        &self,
        id: usize,
        primary_name: &str,
        s: &Signal1D,
        rows: &[Measurement],
    ) -> Action {
        let export_samples = self.export_samples(primary_name, rows);
        let bytes = if export_samples.len() > 1 {
            multi_source_json(&export_samples)
        } else {
            let report = serde_json::json!({
                "source": s.meta.title,
                "node": id,
                "settings": self.opts,
                "measurements": rows,
            });
            serde_json::to_vec_pretty(&report).unwrap_or_default()
        };
        Action::Export("integrals.json".into(), bytes)
    }

    pub fn region_bounds(&self) -> Vec<(f64, f64)> {
        self.regions
            .iter()
            .map(|r| (r.from_ppm.max(r.to_ppm), r.from_ppm.min(r.to_ppm)))
            .collect()
    }

    pub fn trigger_auto_regions(&mut self, s: &Signal1D) {
        match auto_regions(s, self.opts.snr, self.padding) {
            Ok(v) if !v.is_empty() => {
                self.remember();
                self.qnmr = None;
                self.regions = v;
                self.opts.reference = None;
                self.selected_region = None;
            }
            Ok(_) => {
                self.notice = "No lines detected. Lower the threshold or check phasing.".into();
            }
            Err(e) => self.notice = e,
        }
    }

    pub fn integral_regions_for_report(&self, s: &Signal1D) -> Vec<IntegralRegion> {
        let rows = match &self.cached {
            Some(Ok(v)) => v.clone(),
            _ => quantify(s, &self.regions, &self.opts).unwrap_or_default(),
        };
        rows.into_iter()
            .map(|m| IntegralRegion {
                ppm_high: m.from_ppm,
                ppm_low: m.to_ppm,
                raw_integral: m.area,
                normalized_integral: m.relative.unwrap_or(m.area),
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn show(
        &mut self,
        ui: &mut Ui,
        id: usize,
        primary_name: &str,
        s: &Signal1D,
        comparisons: &[CompareSpectrum<'_>],
        overlay_solvent: Option<SolventId>,
        overlaps: &[OverlapWarning],
    ) -> Option<Action> {
        if s.len() < 2 {
            ui.label("Integration requires at least two samples.");
            return None;
        }
        let compare_ids: Vec<usize> = comparisons.iter().map(|c| c.id).collect();
        if compare_ids != self.cached_compare_ids {
            self.cached_compare_ids = compare_ids;
            self.cached_compare = None;
            self.trace_cache.clear();
            self.detail_cache.clear();
        }

        let (mut download, reset) = self.show_toolbar(ui, s);

        if !self.notice.is_empty() {
            a11y::status_banner(ui, ("integrals_notice", id), GOLD, &self.notice);
        } else {
            a11y::clear_live_region(ui, ("integrals_notice", id));
        }
        self.sync_compare_cache(s, comparisons);
        if let Some(entries) = &self.cached_compare {
            for entry in entries {
                if let Some(err) = &entry.axis_error {
                    a11y::error_alert_banner(
                        ui,
                        ("integrals_cmp_err", id, entry.id),
                        &format!("{}: {err}", entry.name),
                    );
                } else if !self.regions.is_empty()
                    && let Err(err) = &entry.result
                {
                    a11y::error_alert_banner(
                        ui,
                        ("integrals_cmp_err", id, entry.id),
                        &format!("{}: {err}", entry.name),
                    );
                } else {
                    a11y::clear_live_region(ui, ("integrals_cmp_err", id, entry.id));
                }
            }
        }

        self.show_main_plot(ui, id, primary_name, s, comparisons, overlay_solvent, reset);

        if self.regions.is_empty() {
            ui.add_space(8.);
            ui.heading("No regions yet");
            ui.label(
                "Use Auto regions or select a range above. Adjust the exact boundaries in the table.",
            );
            ui.weak("For a worked example open Presets > Ethanol integration.");
            return download;
        }
        if self.cached.is_none() {
            ui.ctx().request_repaint();
        }
        let primary_result = self.ensure_measurements(s);

        if let Some(export_action) =
            self.show_summary_and_export(ui, id, primary_name, s, &primary_result)
        {
            download = Some(export_action);
        }

        if let Ok(rows) = &primary_result {
            self.show_closeups(ui, id, s, comparisons, rows);
        }

        self.show_table(ui, &primary_result, overlaps);

        download
    }

    fn show_toolbar(&mut self, ui: &mut Ui, s: &Signal1D) -> (Option<Action>, bool) {
        let mut download = None;
        let mut reset = false;
        let old = self.opts;
        ui.horizontal_wrapped(|ui| {
            let auto_resp = a11y::action_button(ui, "Auto regions");
            a11y::accessible_tooltip(
                &auto_resp,
                "Replace regions with merged windows around positive lines. Undo restores the previous list.",
            );
            if auto_resp.clicked() {
                self.trigger_auto_regions(s);
            }
            ui.add(
                DragValue::new(&mut self.opts.snr)
                    .speed(0.1)
                    .range(0.1..=100000.)
                    .prefix("SNR ≥ "),
            );
            ui.add(
                DragValue::new(&mut self.padding)
                    .speed(0.001)
                    .range(0.00001..=1000.)
                    .prefix("Padding ")
                    .suffix(" ppm"),
            );
            ui.separator();
            let bl_resp = ui.checkbox(&mut self.opts.local_baseline, "Local baseline");
            a11y::accessible_tooltip(
                &bl_resp,
                "Subtract the straight line through the two endpoint intensities of each interval.",
            );
            ui.checkbox(&mut self.show_step_curves, "Integral S-curves");
            observe_frequency(ui, &mut self.opts.sf_mhz);
            ui.separator();
            let mut unlink_ref = false;
            if let Some((_, value)) = &mut self.opts.reference {
                ui.add(
                    DragValue::new(value)
                        .speed(0.1)
                        .range(0.00001..=1e9)
                        .prefix("Ref = "),
                );
                if a11y::action_button(ui, "Unlink").clicked() {
                    unlink_ref = true;
                }
            } else {
                ui.weak("Select a Ref row to normalize");
            }
            if unlink_ref {
                self.unlink_reference();
            }
        });
        ui.horizontal_wrapped(|ui| {
            if let Some(a) = self.start {
                ui.colored_label(
                    GOLD,
                    format!("Start {a:.5} ppm   ·   Click the other boundary"),
                );
                if a11y::action_button(ui, "Cancel").clicked()
                    || ui.input(|i| i.key_pressed(egui::Key::Escape))
                {
                    self.start = None;
                }
            } else {
                ui.colored_label(
                    CYAN,
                    "Click two boundaries on the real spectrum or enter From/To ppm to add a region.",
                );
            }
            ui.add(
                DragValue::new(&mut self.new_from_ppm)
                    .speed(0.01)
                    .min_decimals(2)
                    .max_decimals(5)
                    .prefix("From ")
                    .suffix(" ppm"),
            );
            ui.add(
                DragValue::new(&mut self.new_to_ppm)
                    .speed(0.01)
                    .min_decimals(2)
                    .max_decimals(5)
                    .prefix("To ")
                    .suffix(" ppm"),
            );
            if a11y::action_button(ui, "Add region").clicked()
                && self.add_region(self.new_from_ppm, self.new_to_ppm)
            {
                ui.ctx().request_repaint();
            }
            reset = a11y::action_button(ui, "Full range").clicked();
            if ui
                .add_enabled(!self.regions.is_empty(), egui::Button::new("Clear"))
                .clicked()
            {
                self.clear_regions();
            }
            if ui
                .add_enabled(self.undo.is_some(), egui::Button::new("Undo list edit"))
                .clicked()
            {
                self.undo_list_edit();
            }
            if ui.button("Spectrum + axis CSV").clicked() {
                download = self.export_spectrum_csv(s);
            }
        });
        if old != self.opts {
            self.invalidate_results();
        }
        (download, reset)
    }

    #[allow(clippy::too_many_arguments)]
    #[expect(
        clippy::too_many_lines,
        reason = "Existing Studio view couples drawing, interaction and accessibility"
    )]
    fn show_main_plot(
        &mut self,
        ui: &mut Ui,
        id: usize,
        primary_name: &str,
        s: &Signal1D,
        comparisons: &[CompareSpectrum<'_>],
        overlay_solvent: Option<SolventId>,
        reset: bool,
    ) {
        let compatible_comparisons: Vec<&CompareSpectrum<'_>> = comparisons
            .iter()
            .filter(|cmp| {
                cmp.signal.is_some()
                    && self
                        .cached_compare
                        .as_ref()
                        .and_then(|v| v.iter().find(|e| e.id == cmp.id))
                        .is_some_and(|e| e.compatible)
            })
            .collect();
        let height = (ui.available_height() * 0.50).max(120.);
        let mut top = *self
            .max_real
            .get_or_insert_with(|| s.data.iter().map(|c| c.re).fold(0.0, f64::max));
        for cmp in &compatible_comparisons {
            if let Some(cs) = cmp.signal {
                top = top.max(cs.data.iter().map(|c| c.re).fold(0.0, f64::max));
            }
        }
        let plot_id = ui.make_persistent_id(("integrate", id));
        let zoom = self.zoom.take();
        let (mut x_range, buckets) = viewport_from_plot_memory(
            ui.ctx(),
            plot_id,
            ui.available_width(),
            ui.pixels_per_point(),
            reset,
        );
        let cmp_sigs: Vec<&Signal1D> = compatible_comparisons
            .iter()
            .filter_map(|c| c.signal)
            .collect();
        let zoom_bounds = zoom.map(|(a, b)| {
            if let Some((min, max)) = region_plot_bounds(s, &cmp_sigs, a, b) {
                (Some((min, max)), Some((min[0], max[0])))
            } else {
                let margin = 0.15 * (a - b).abs();
                if margin > 0.0 {
                    (None, Some((-a.max(b) - margin, -a.min(b) + margin)))
                } else {
                    (None, None)
                }
            }
        });
        if let Some((_, Some(zr))) = zoom_bounds {
            x_range = Some(zr);
        }
        self.trace_cache
            .prepare(id, TraceChannel::Real, s, x_range, buckets);
        for cmp in &compatible_comparisons {
            if let Some(cs) = cmp.signal {
                self.trace_cache
                    .prepare(cmp.id, TraceChannel::Real, cs, x_range, buckets);
            }
        }

        let mut plot = spectrum_plot(("integrate", id), height).id(plot_id);
        if let Some(solv) = overlay_solvent {
            plot = plot.label_formatter(move |p| {
                let (HoverPosition::NearDataPoint { position, .. }
                | HoverPosition::Elsewhere { position }) = p;
                let ppm = -position.x;
                let suffix = impurity_tooltip_suffix(s, solv, ppm);
                Some(format!("{ppm:.5} ppm\n{:.5}{suffix}", position.y))
            });
        }
        if !compatible_comparisons.is_empty() {
            plot = plot.legend(Legend::default());
        }
        if reset {
            plot = plot.reset();
        }
        let primary_label = if compatible_comparisons.is_empty() {
            "Intensity"
        } else {
            primary_name
        };
        let main_pts = self.trace_cache.get(id, TraceChannel::Real).unwrap_or(&[]);
        let plot_resp = plot.show(ui, |p| {
            let hovered_on_plot = p.pointer_coordinate().and_then(|pos| {
                let ppm = -pos.x;
                self.regions.iter().position(|r| {
                    let lo = r.from_ppm.min(r.to_ppm);
                    let hi = r.from_ppm.max(r.to_ppm);
                    (lo..=hi).contains(&ppm)
                })
            });
            for (i, r) in self.regions.iter().enumerate() {
                let is_ref = self.opts.reference.is_some_and(|(idx, _)| idx == i);
                let is_selected = self.selected_region == Some(i);
                let is_hovered = hovered_on_plot == Some(i) || self.hovered_region == Some(i);
                let color = if is_ref { GOLD } else { MINT };
                let (a, b) = (r.from_ppm, r.to_ppm);
                if self.regions.len() <= 12 || is_selected || is_hovered {
                    let base_caption = self
                        .cached
                        .as_ref()
                        .and_then(|v| v.as_ref().ok())
                        .and_then(|v| v.get(i))
                        .and_then(|v| v.relative)
                        .map_or_else(|| r.label.clone(), |v| format!("{}   {v:.2}", r.label));
                    let caption = if is_ref {
                        format!("[Ref] {base_caption}")
                    } else {
                        base_caption
                    };
                    p.text(
                        Text::new(
                            format!("region {i}"),
                            PlotPoint::new(-0.5 * (a + b), top * 1.08),
                            caption,
                        )
                        .color(color),
                    );
                }
                let fill_alpha = if is_selected || is_hovered {
                    0.24
                } else if is_ref {
                    0.20
                } else {
                    0.14
                };
                let span = Span::new(&r.label, -a.max(b)..=-a.min(b))
                    .fill(color.gamma_multiply(fill_alpha));
                let span = if is_ref {
                    let width = if is_selected { 2.4 } else { 2.0 };
                    span.border((width, GOLD)).border_style(LineStyle::Solid)
                } else {
                    let width = if is_selected { 1.8 } else { 1.2 };
                    span.border((width, MINT))
                        .border_style(LineStyle::dashed_dense())
                };
                p.span(span);
            }
            p.line(trace_styled(main_pts, primary_label, CYAN));
            if let Some(solv) = overlay_solvent {
                draw_solvent_impurity_markers(p, s, solv, top);
            }
            if self.show_step_curves {
                draw_integral_step_curves(p, s, &self.regions, &self.opts, top);
            }
            for cmp in &compatible_comparisons {
                if let Some(cpts) = self.trace_cache.get(cmp.id, TraceChannel::Real) {
                    p.line(trace_styled(cpts, &cmp.name, cmp.color));
                }
            }
            if let Some(x) = self.start {
                p.vline(VLine::new("First limit", -x).color(GOLD));
            }
            if let Some((full_bounds, x_only)) = zoom_bounds {
                if let Some((min, max)) = full_bounds {
                    p.set_plot_bounds(PlotBounds::from_min_max(min, max));
                } else if let Some((lo, hi)) = x_only {
                    p.set_plot_bounds_x(lo..=hi);
                }
            }
            if p.response().double_clicked() {
                p.ctx().request_repaint();
            }
            if p.response().clicked() {
                p.pointer_coordinate().map(|v| -v.x)
            } else {
                None
            }
        });
        a11y::draw_focus_ring(ui, plot_resp.response.rect, plot_resp.response.has_focus());
        let hit = plot_resp.inner;
        if let Some(x) = hit
            && (s.meta.axis.index_to_ppm(s.len() - 1, s.len())
                ..=s.meta.axis.index_to_ppm(0, s.len()))
                .contains(&x)
        {
            self.click(x);
            ui.ctx().request_repaint();
        }
    }

    fn show_summary_and_export(
        &self,
        ui: &mut Ui,
        id: usize,
        primary_name: &str,
        s: &Signal1D,
        primary_result: &Result<Vec<Measurement>, String>,
    ) -> Option<Action> {
        let mut download = None;
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("{} regions", self.regions.len()));
            if let Ok(rows) = primary_result {
                a11y::clear_live_region(ui, ("integrals_error", id));
                if a11y::action_button(ui, "Export CSV").clicked() {
                    download = Some(self.build_integrals_csv_export(primary_name, rows));
                }
                if a11y::action_button(ui, "Export JSON").clicked() {
                    download = Some(self.build_integrals_json_export(id, primary_name, s, rows));
                }
                ui.weak(
                    "Signed area in intensity × ppm. Patterns and line spacings are estimates.",
                );
            } else if let Err(e) = primary_result {
                a11y::error_alert_banner(ui, ("integrals_error", id), e.as_str());
            }
        });
        download
    }

    fn show_closeups(
        &mut self,
        ui: &mut Ui,
        id: usize,
        s: &Signal1D,
        comparisons: &[CompareSpectrum<'_>],
        rows: &[Measurement],
    ) {
        // Separate, independently scaled close-ups reveal splittings that
        // are only a pixel or two wide on the full spectrum.
        let avail_h = ui.available_height();
        if avail_h <= 235. || rows.is_empty() || ui.available_width() <= 670. {
            return;
        }
        let (clamped_page, page_count, indices) = closeup_indices(
            rows.len(),
            self.closeup_page,
            CLOSEUPS_PER_PAGE,
            self.selected_region,
            self.pin_selected,
        );
        self.closeup_page = clamped_page;
        if indices.is_empty() {
            return;
        }
        if page_count > 1 || self.selected_region.is_some() {
            ui.horizontal_wrapped(|ui| {
                ui.weak("Multiplet close-ups:");
                if page_count > 1 && !self.pin_selected {
                    if ui
                        .add_enabled(clamped_page > 0, egui::Button::new("Previous"))
                        .clicked()
                    {
                        self.closeup_page = clamped_page.saturating_sub(1);
                    }
                    let start = clamped_page * CLOSEUPS_PER_PAGE + 1;
                    let end = (start + indices.len() - 1).min(rows.len());
                    ui.label(format!(
                        "Page {} / {} ({start}–{end} of {})",
                        clamped_page + 1,
                        page_count,
                        rows.len()
                    ));
                    if ui
                        .add_enabled(clamped_page + 1 < page_count, egui::Button::new("Next"))
                        .clicked()
                    {
                        self.closeup_page = (clamped_page + 1).min(page_count - 1);
                    }
                }
                let pin_label = self
                    .selected_region
                    .and_then(|idx| rows.get(idx))
                    .map_or_else(
                        || "Pin selected".to_owned(),
                        |r| format!("Pin selected ({})", r.label),
                    );
                ui.add_enabled_ui(self.selected_region.is_some(), |ui| {
                    ui.toggle_value(&mut self.pin_selected, pin_label);
                });
            });
        }

        let compatible_comparisons: Vec<&CompareSpectrum<'_>> = comparisons
            .iter()
            .filter(|cmp| {
                cmp.signal.is_some()
                    && self
                        .cached_compare
                        .as_ref()
                        .and_then(|v| v.iter().find(|e| e.id == cmp.id))
                        .is_some_and(|e| e.compatible)
            })
            .collect();

        ui.columns(indices.len(), |cols| {
            for (&region_idx, col) in indices.iter().zip(cols.iter_mut()) {
                let row = &rows[region_idx];
                let color = if row.is_reference { GOLD } else { MINT };
                col.horizontal(|ui| {
                    let heading = if row.is_reference {
                        format!("[Ref] {}", row.label)
                    } else {
                        row.label.clone()
                    };
                    ui.colored_label(color, egui::RichText::new(heading).strong());
                    let pattern = match row.suggestion.as_str() {
                        "s" => "Singlet",
                        "d" => "Doublet",
                        "t" => "Triplet",
                        "q" => "Quartet",
                        "m" => "Multiplet",
                        _ => "No lines",
                    };
                    ui.weak(pattern);
                    if let Some(hz) = row.spacing_hz {
                        ui.monospace(format!("{hz:.2} Hz"));
                    }
                });
                let detail_buckets = (col.available_width() * col.pixels_per_point())
                    .round()
                    .max(1.0) as usize;
                let primary_range = region_sample_range(s, row.from_ppm, row.to_ppm);
                self.detail_cache.prepare_range(
                    region_idx,
                    TraceChannel::Real,
                    s,
                    primary_range,
                    detail_buckets,
                );
                for (c_idx, cmp) in compatible_comparisons.iter().enumerate() {
                    if let Some(cs) = cmp.signal {
                        let cmp_range = region_sample_range(cs, row.from_ppm, row.to_ppm);
                        let slot = (c_idx + 1)
                            .saturating_mul(1_000_000)
                            .saturating_add(region_idx);
                        self.detail_cache.prepare_range(
                            slot,
                            TraceChannel::Real,
                            cs,
                            cmp_range,
                            detail_buckets,
                        );
                    }
                }
                let pts = self
                    .detail_cache
                    .get(region_idx, TraceChannel::Real)
                    .unwrap_or(&[]);
                spectrum_plot(
                    ("detail", id, region_idx),
                    (avail_h * 0.40).clamp(86., 160.),
                )
                .x_axis_label("")
                .show_axes([true, false])
                .allow_zoom(false)
                .allow_drag(false)
                .allow_scroll(false)
                .show(col, |p| {
                    p.line(
                        Line::new("Real", PlotPoints::Borrowed(pts))
                            .color(color)
                            .width(1.6),
                    );
                    for (c_idx, cmp) in compatible_comparisons.iter().enumerate() {
                        let slot = (c_idx + 1)
                            .saturating_mul(1_000_000)
                            .saturating_add(region_idx);
                        if let Some(cpts) = self.detail_cache.get(slot, TraceChannel::Real) {
                            p.line(
                                Line::new(&cmp.name, PlotPoints::Borrowed(cpts))
                                    .color(cmp.color)
                                    .width(1.3),
                            );
                        }
                    }
                });
            }
        });
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Existing Studio view couples drawing, interaction and accessibility"
    )]
    fn show_table(
        &mut self,
        ui: &mut Ui,
        primary_result: &Result<Vec<Measurement>, String>,
        overlaps: &[OverlapWarning],
    ) {
        let mut changed = false;
        let mut select_ref = None;
        let mut remove = None;
        self.hovered_region = None;
        let compare_headers: Vec<(String, Color32)> = self
            .cached_compare
            .as_ref()
            .map(|entries| entries.iter().map(|e| (e.name.clone(), e.color)).collect())
            .unwrap_or_default();

        egui::ScrollArea::both()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Grid::new("integral_table")
                    .striped(true)
                    .min_col_width(26.)
                    .spacing([16., 6.])
                    .show(ui, |ui| {
                        for h in ["Ref", "Region", "From / ppm", "To / ppm", "Area", "Relative"] {
                            ui.strong(h);
                        }
                        for (name, color) in &compare_headers {
                            ui.colored_label(*color, egui::RichText::new(name).strong());
                        }
                        for h in ["Lines", "Pattern", "Δ / Hz", "", ""] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        let region_names = a11y::contextual_region_names(
                            self.regions.iter().map(|r| r.label.as_str()),
                        );
                        for (i, r) in self.regions.iter_mut().enumerate() {
                            let region_name = &region_names[i];
                            let is_selected = self.selected_region == Some(i);
                            ui.push_id(i, |ui| {
                                let is_ref = self.opts.reference.is_some_and(|(idx, _)| idx == i);
                                if a11y::labeled_radio(
                                    ui,
                                    is_ref,
                                    if is_ref { "Ref" } else { "Set" },
                                    format!("Set {region_name} as reference region"),
                                )
                                .clicked()
                                {
                                    select_ref = Some(i);
                                }
                            });
                            let mut row_hovered = false;
                            ui.horizontal(|ui| {
                                // A Grid can initially offer just the title width, hiding
                                // CH3 vs CH2 unless an adjacent warning badge grows the cell.
                                ui.set_min_width(156.0);
                                let marker = if is_selected { "●" } else { "○" };
                                let sel_resp = ui.selectable_label(is_selected, marker);
                                a11y::set_accessible_name(
                                    &sel_resp,
                                    format!("Select {region_name}"),
                                );
                                a11y::accessible_tooltip(
                                    &sel_resp,
                                    "Select region for close-up pin and plot label",
                                );
                                if sel_resp.clicked() {
                                    self.selected_region = if is_selected { None } else { Some(i) };
                                }
                                let old_label = r.label.trim().to_owned();
                                let edit = a11y::labeled_text_edit(
                                    ui,
                                    egui::TextEdit::singleline(&mut r.label).desired_width(94.),
                                    format!("Region name for {region_name}"),
                                );
                                if edit.gained_focus() {
                                    self.selected_region = Some(i);
                                }
                                row_hovered |= edit.hovered();
                                if edit.changed() && let Some(m) = &mut self.qnmr {
                                    for signal in std::iter::once(&mut m.standard).chain(&mut m.analyte_regions) {
                                        if signal.region == old_label { signal.region = r.label.trim().to_owned(); }
                                    }
                                }
                                changed |= edit.changed();
                                let r_lo = r.from_ppm.min(r.to_ppm);
                                let r_hi = r.from_ppm.max(r.to_ppm);
                                let region_hits: Vec<&OverlapWarning> = overlaps
                                    .iter()
                                    .filter(|w| w.contaminant_ppm >= r_lo && w.contaminant_ppm <= r_hi)
                                    .collect();
                                if !region_hits.is_empty() {
                                    let tip = region_hits
                                        .iter()
                                        .map(|w| w.message.as_str())
                                        .collect::<Vec<_>>()
                                        .join("\n");
                                    let badge = ui.colored_label(GOLD, "⚠");
                                    a11y::accessible_tooltip(&badge, tip);
                                }
                            });
                            for (bound_label, v) in
                                [("From ppm", &mut r.from_ppm), ("To ppm", &mut r.to_ppm)]
                            {
                                let resp = a11y::labeled_drag_value(
                                    ui,
                                    DragValue::new(v)
                                        .speed(0.0005)
                                        .min_decimals(4)
                                        .max_decimals(7),
                                    format!("{bound_label} for {region_name}"),
                                );
                                row_hovered |= resp.hovered();
                                changed |= resp.changed();
                            }
                            if let Some(row) = primary_result.as_ref().ok().and_then(|v| v.get(i)) {
                                let area_resp = a11y::focusable_label(
                                    ui,
                                    egui::RichText::new(format!("{:.5e}", row.area)).monospace(),
                                    false,
                                );
                                a11y::accessible_tooltip(
                                    &area_resp,
                                    format!(
                                        "Integrated {:.6} to {:.6} ppm",
                                        row.from_ppm, row.to_ppm
                                    ),
                                );
                                row_hovered |= area_resp.hovered();
                                let rel_text = match (row.is_reference, row.relative) {
                                    (true, Some(v)) => format!("[Ref] {v:.3}"),
                                    (true, None) => "[Ref] —".into(),
                                    (false, Some(v)) => format!("{v:.3}"),
                                    (false, None) => "—".into(),
                                };
                                let rel_resp = ui.colored_label(
                                    if row.is_reference { GOLD } else { MINT },
                                    rel_text,
                                );
                                row_hovered |= rel_resp.hovered();
                            } else {
                                ui.weak("—");
                                ui.weak("—");
                            }
                            if let Some(entries) = &self.cached_compare {
                                for entry in entries {
                                    match &entry.result {
                                        Ok(rows) if let Some(crow) = rows.get(i) => {
                                            let resp = ui
                                                .colored_label(
                                                    entry.color,
                                                    crow.relative.map_or_else(
                                                        || "—".into(),
                                                        |v| format!("{v:.3}"),
                                                    ),
                                                )
                                                .on_hover_text(format!(
                                                    "{}\nArea: {:.5e}\nIntegrated {:.6} to {:.6} ppm",
                                                    entry.name,
                                                    crow.area,
                                                    crow.from_ppm,
                                                    crow.to_ppm
                                                ));
                                            row_hovered |= resp.hovered();
                                        }
                                        Err(err) => {
                                            ui.colored_label(Color32::LIGHT_RED, "—")
                                                .on_hover_text(err);
                                        }
                                        _ => {
                                            ui.weak("—");
                                        }
                                    }
                                }
                            }
                            if let Some(row) = primary_result.as_ref().ok().and_then(|v| v.get(i)) {
                                let lines_resp = a11y::focusable_label(
                                    ui,
                                    row.lines_ppm.len().to_string(),
                                    false,
                                );
                                a11y::accessible_tooltip(
                                    &lines_resp,
                                    row.lines_ppm
                                        .iter()
                                        .take(50)
                                        .map(|v| format!("{v:.5}"))
                                        .collect::<Vec<_>>()
                                        .join(", "),
                                );
                                ui.label(&row.suggestion);
                                ui.label(
                                    row.spacing_hz
                                        .map_or_else(|| "—".into(), |v| format!("{v:.2}")),
                                );
                            } else {
                                for _ in 0..3 {
                                    ui.weak("—");
                                }
                            }
                            let zoom_btn = a11y::labeled_action_button(
                                ui,
                                "Zoom",
                                format!("Zoom to {region_name}"),
                            );
                            row_hovered |= zoom_btn.hovered();
                            if zoom_btn.clicked() {
                                self.zoom = Some((r.from_ppm, r.to_ppm));
                                self.selected_region = Some(i);
                            }
                            if a11y::labeled_action_button(
                                ui,
                                "Remove",
                                format!("Remove {region_name}"),
                            )
                            .clicked()
                            {
                                remove = Some(i);
                            }
                            if row_hovered {
                                self.hovered_region = Some(i);
                            }
                            ui.end_row();
                        }
                    });
            });
        if let Some(i) = select_ref {
            self.select_reference(i);
        }
        if changed {
            self.invalidate_results();
        }
        if let Some(i) = remove {
            self.remove(i);
        }
    }
    #[cfg(test)]
    pub(super) fn populate_cache_for_test(&mut self, id: usize, s: &Signal1D) {
        self.trace_cache
            .prepare(id, TraceChannel::Real, s, None, 512);
        self.detail_cache
            .prepare_range(0, TraceChannel::Real, s, 0..s.len(), 256);
        self.max_real = Some(s.data.iter().map(|c| c.re).fold(0.0, f64::max));
    }

    #[cfg(test)]
    pub(super) fn has_cached_display_data(&self) -> bool {
        !self.trace_cache.is_empty() || !self.detail_cache.is_empty() || self.max_real.is_some()
    }
}

/// Render Mnova-style cumulative integral step S-curves across each active integration region.
fn draw_integral_step_curves(
    plot_ui: &mut egui_plot::PlotUi<'_>,
    sig: &Signal1D,
    regions: &[Region],
    opts: &MeasureOptions,
    top_y: f64,
) {
    if sig.len() < 2 || regions.is_empty() {
        return;
    }
    let scale_ref = top_y.abs().max(1e-9);
    let ax = &sig.meta.axis;
    let n = sig.len();

    // Compute per-region cumulative profiles to find global max integral height for proportional S-curves.
    let mut curves: Vec<(usize, Vec<[f64; 2]>, f64)> = Vec::with_capacity(regions.len());
    let mut max_span = 0.0_f64;
    for (idx, r) in regions.iter().enumerate() {
        let range = region_sample_range(sig, r.from_ppm, r.to_ppm);
        if range.len() < 2 {
            continue;
        }
        let start = range.start;
        let end = range.end;
        let y0 = sig.data[start].re;
        let y1 = sig.data[end - 1].re;
        let len_f = (end - 1 - start).max(1) as f64;
        let mut cum = Vec::with_capacity(end - start);
        let mut acc = 0.0_f64;
        let mut lo_acc = 0.0_f64;
        let mut hi_acc = 0.0_f64;
        for i in start..end {
            if i > start {
                let t_prev = (i - 1 - start) as f64 / len_f;
                let t_cur = (i - start) as f64 / len_f;
                let bl_prev = if opts.local_baseline {
                    y0 + t_prev * (y1 - y0)
                } else {
                    0.0
                };
                let bl_cur = if opts.local_baseline {
                    y0 + t_cur * (y1 - y0)
                } else {
                    0.0
                };
                let dx = (ax.index_to_ppm(i - 1, n) - ax.index_to_ppm(i, n)).abs();
                acc += 0.5 * ((sig.data[i - 1].re - bl_prev) + (sig.data[i].re - bl_cur)) * dx;
            }
            lo_acc = lo_acc.min(acc);
            hi_acc = hi_acc.max(acc);
            cum.push([-ax.index_to_ppm(i, n), acc]);
        }
        let span = (hi_acc - lo_acc).abs();
        max_span = max_span.max(span);
        curves.push((idx, cum, lo_acc));
    }
    if max_span <= 1e-18 {
        return;
    }
    let y_base = scale_ref * 0.14;
    let y_height = scale_ref * 0.68;
    for (idx, mut pts, lo_acc) in curves {
        let stride = (pts.len() / 256).max(1);
        for p in &mut pts {
            p[1] = y_base + ((p[1] - lo_acc) / max_span) * y_height;
        }
        let sampled: PlotPoints = pts.into_iter().step_by(stride).collect();
        let is_ref = opts.reference.is_some_and(|(ri, _)| ri == idx);
        let color = if is_ref {
            GOLD
        } else {
            Color32::from_rgb(129, 230, 198)
        };
        plot_ui.line(
            Line::new(format!("Integral {}", regions[idx].label), sampled)
                .color(color)
                .width(1.75),
        );
    }
}

fn region_sample_range(s: &Signal1D, from_ppm: f64, to_ppm: f64) -> std::ops::Range<usize> {
    let n = s.len();
    if n == 0 {
        return 0..0;
    }
    let ax = &s.meta.axis;
    let step = ax.bin_width_ppm(n);
    if !step.is_finite() || step <= 0.0 {
        return 0..n;
    }
    let first = ax.index_to_ppm(0, n);
    let hi = from_ppm.max(to_ppm);
    let lo = from_ppm.min(to_ppm);
    let start = n.min((((first - hi) / step).floor().max(0.0)) as usize);
    let stop = n.min((((first - lo) / step).ceil().max(0.0) as usize).saturating_add(1));
    start..stop.max(start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::{AcquisitionParams, Domain};
    use num_complex::Complex64;

    fn test_signal(n: usize, first_ppm: f64, step_ppm: f64, nucleus: &str) -> Signal1D {
        let mut meta = AcquisitionParams::default();
        meta.axis.nucleus = nucleus.into();
        meta.axis.offset_ppm = Some(first_ppm);
        meta.axis.carrier_ppm = first_ppm - (n / 2) as f64 * step_ppm;
        meta.axis.spectral_width_hz = n as f64 * step_ppm * meta.axis.spectrometer_freq_mhz;
        Signal1D::new(vec![Complex64::default(); n], Domain::Frequency, meta)
    }

    #[test]
    fn two_click_regions_and_reference_survive_edits() {
        let mut a = Integrals::default();
        a.click(1.1);
        a.click(1.3);
        a.click(4.1);
        a.click(3.9);
        assert_eq!(a.regions[0].from_ppm, 1.3);
        assert_eq!(a.regions[1].to_ppm, 3.9);
        a.opts.reference = Some((1, 3.0));
        a.remove(0);
        assert_eq!(a.opts.reference, Some((0, 3.0)));
        a.remove(0);
        assert_eq!(a.opts.reference, None);
    }

    #[test]
    fn closeup_pagination_and_pin_selected_bounds() {
        // 10 regions, 4 per page -> 3 pages: [0..4], [4..8], [8..10]
        assert_eq!(
            closeup_indices(10, 0, 4, None, false),
            (0, 3, vec![0, 1, 2, 3])
        );
        assert_eq!(
            closeup_indices(10, 1, 4, None, false),
            (1, 3, vec![4, 5, 6, 7])
        );
        assert_eq!(closeup_indices(10, 2, 4, None, false), (2, 3, vec![8, 9]));
        // Out-of-range page clamps to last page.
        assert_eq!(closeup_indices(10, 99, 4, None, false), (2, 3, vec![8, 9]));
        // Pinning a valid selected region focuses solely on that region.
        assert_eq!(closeup_indices(10, 0, 4, Some(6), true), (0, 3, vec![6]));
        // Pinning an out-of-range selection falls back to paginated slice.
        assert_eq!(
            closeup_indices(10, 1, 4, Some(15), true),
            (1, 3, vec![4, 5, 6, 7])
        );
        // Empty returns empty.
        assert_eq!(closeup_indices(0, 0, 4, Some(0), true), (0, 0, vec![]));
    }

    #[test]
    fn region_plot_bounds_fits_local_weak_multiplet_y_range() {
        let mut sig = test_signal(1001, 10.0, 0.01, "1H");
        // Huge solvent peak at 4.7 ppm
        sig.data[530].re = 1000.0;
        // Weak multiplet around 2.0 ppm (index ~800)
        sig.data[800].re = 2.0;
        sig.data[802].re = -0.5;
        let (min, max) = region_plot_bounds(&sig, &[], 2.1, 1.9).unwrap();
        // X bounds include 15% margin around [-2.1, -1.9]
        assert!((min[0] - (-2.1 - 0.03)).abs() < 1e-9);
        assert!((max[0] - (-1.9 + 0.03)).abs() < 1e-9);
        // Y bounds fit the weak multiplet [-0.5, 2.0] with 15% margin, not the 1000.0 solvent peak!
        assert!(
            max[1] < 5.0,
            "expected local Y scaling, got max_y={}",
            max[1]
        );
        assert!(min[1] < -0.5 && max[1] > 2.0);
    }

    #[test]
    fn evaluate_comparisons_reports_incompatible_without_blocking_compatible() {
        let mut primary = test_signal(101, 10.0, 0.1, "1H");
        primary.data[20].re = 4.0;
        primary.data[80].re = 2.0;
        let mut compat = primary.clone();
        compat.data[80].re = 1.0;
        let carbon = test_signal(101, 10.0, 0.1, "13C");
        let narrow = test_signal(51, 5.0, 0.1, "1H");

        let regions = vec![
            Region {
                label: "A".into(),
                from_ppm: 8.5,
                to_ppm: 7.5,
            },
            Region {
                label: "B".into(),
                from_ppm: 2.5,
                to_ppm: 1.5,
            },
        ];
        let opts = MeasureOptions {
            reference: Some((0, 2.0)),
            ..Default::default()
        };
        let comparisons = vec![
            CompareSpectrum {
                id: 1,
                name: "denoised".into(),
                signal: Some(&compat),
                color: CYAN,
            },
            CompareSpectrum {
                id: 2,
                name: "carbon".into(),
                signal: Some(&carbon),
                color: GOLD,
            },
            CompareSpectrum {
                id: 3,
                name: "narrow".into(),
                signal: Some(&narrow),
                color: MINT,
            },
        ];
        let results = evaluate_comparisons(&primary, &regions, &opts, &comparisons);
        assert!(results[0].compatible);
        assert!(results[0].axis_error.is_none());
        let rows = results[0].result.as_ref().unwrap();
        assert!((rows[1].relative.unwrap() - 0.5).abs() < 1e-9);

        assert!(!results[1].compatible);
        assert!(
            results[1]
                .axis_error
                .as_deref()
                .unwrap()
                .contains("Incompatible nucleus")
        );

        assert!(!results[2].compatible);
        assert!(
            results[2]
                .axis_error
                .as_deref()
                .unwrap()
                .contains("does not fully cover")
        );
    }

    #[test]
    fn keyboard_add_region_normalizes_bounds_and_rejects_empty() {
        let mut a = Integrals::default();
        assert!(!a.add_region(1.5, 1.5));
        assert!(a.regions.is_empty());

        assert!(a.add_region(1.1, 1.35));
        assert_eq!(a.regions.len(), 1);
        assert_eq!(a.regions[0].label, "R1");
        assert_eq!(a.regions[0].from_ppm, 1.35);
        assert_eq!(a.regions[0].to_ppm, 1.1);
    }

    #[test]
    fn auto_regions_empty_notice_clear_and_undo_restore_state() {
        use nmr_dsp::{SyntheticPreset, fft_1d, generate_synthetic_fid};

        let ethanol = fft_1d(
            &generate_synthetic_fid(SyntheticPreset::Ethanol, 2048, 500.0, 10.0, 4.5, 0.0, 7),
            true,
        );
        let mut integ = Integrals::default();
        integ.trigger_auto_regions(&ethanol);
        assert!(!integ.regions().is_empty());
        assert!(integ.notice().is_empty());
        assert!(integ.can_undo());

        let detected_count = integ.regions().len();
        assert!(integ.select_reference(0));
        assert_eq!(integ.opts.reference, Some((0, 1.0)));

        // Clearing saves undo snapshot and empties regions & reference.
        integ.clear_regions();
        assert!(integ.regions().is_empty());
        assert_eq!(integ.opts.reference, None);
        assert!(integ.can_undo());

        // Undo restores regions and reference from before clear.
        assert!(integ.undo_list_edit());
        assert_eq!(integ.regions().len(), detected_count);
        assert_eq!(integ.opts.reference, Some((0, 1.0)));
        assert!(!integ.can_undo());
        assert!(!integ.undo_list_edit());

        // Flat spectrum triggers empty-detection notice without erasing regions.
        let flat = test_signal(256, 10.0, 0.05, "1H");
        integ.trigger_auto_regions(&flat);
        assert_eq!(
            integ.notice(),
            "No lines detected. Lower the threshold or check phasing."
        );
        assert_eq!(integ.regions().len(), detected_count);
    }

    #[test]
    fn reference_selection_unlinking_and_cache_invalidation() {
        let mut sig = test_signal(101, 10.0, 0.1, "1H");
        sig.data[20].re = 6.0;
        sig.data[80].re = 3.0;

        let mut integ = Integrals::default();
        assert!(integ.add_region(8.5, 7.5));
        assert!(integ.add_region(2.5, 1.5));
        assert!(!integ.has_cached_measurements());

        let rows = integ.ensure_measurements(&sig).unwrap();
        assert_eq!(rows.len(), 2);
        assert!(rows[0].relative.is_none());
        assert!(integ.has_cached_measurements());

        // Selecting reference invalidates cached measurements.
        assert!(!integ.select_reference(99));
        assert!(integ.select_reference(0));
        assert!(!integ.has_cached_measurements());
        let norm_rows = integ.ensure_measurements(&sig).unwrap();
        assert!((norm_rows[0].relative.unwrap() - 1.0).abs() < 1e-6);
        assert!((norm_rows[1].relative.unwrap() - 0.5).abs() < 1e-6);

        // Unlinking reference invalidates cache again.
        assert!(integ.unlink_reference());
        assert!(!integ.has_cached_measurements());
        assert!(!integ.unlink_reference());
        let unlinked_rows = integ.ensure_measurements(&sig).unwrap();
        assert!(unlinked_rows[0].relative.is_none());
    }

    #[test]
    fn observe_frequency_override_errors_and_csv_json_exports() {
        let mut sig = test_signal(101, 10.0, 0.1, "1H");
        sig.meta.title = "Ethanol-1H".into();
        sig.data[20].re = 4.0;
        sig.data[80].re = 2.0;

        let mut integ = Integrals::default();
        assert!(integ.add_region(8.5, 7.5));
        assert!(integ.add_region(2.5, 1.5));
        assert!(integ.select_reference(0));

        // Invalid observe frequency sets notice and returns None.
        integ.set_observe_frequency_override(Some(-100.0));
        assert!(integ.export_spectrum_csv(&sig).is_none());
        assert!(!integ.notice().is_empty());

        // Valid observe frequency produces spectrum.csv bytes.
        integ.set_observe_frequency_override(Some(600.0));
        let Some(Action::Export(name, bytes)) = integ.export_spectrum_csv(&sig) else {
            panic!("expected spectrum.csv export");
        };
        assert_eq!(name, "spectrum.csv");
        let csv_text = String::from_utf8(bytes).unwrap();
        assert!(csv_text.contains("ppm"));

        // Single-source integrals CSV & JSON exports.
        let rows = integ.ensure_measurements(&sig).unwrap();
        let Action::Export(csv_name, csv_bytes) =
            integ.build_integrals_csv_export("Primary", &rows)
        else {
            panic!("expected integrals.csv export");
        };
        assert_eq!(csv_name, "integrals.csv");
        let csv_str = String::from_utf8(csv_bytes).unwrap();
        assert!(csv_str.contains("R1") && csv_str.contains("R2"));

        let Action::Export(json_name, json_bytes) =
            integ.build_integrals_json_export(7, "Primary", &sig, &rows)
        else {
            panic!("expected integrals.json export");
        };
        assert_eq!(json_name, "integrals.json");
        let parsed: serde_json::Value = serde_json::from_slice(&json_bytes).unwrap();
        assert_eq!(parsed["node"], 7);
        assert_eq!(parsed["source"], "Ethanol-1H");
        assert_eq!(parsed["measurements"].as_array().unwrap().len(), 2);

        // Multi-source batch export when compatible comparison is cached.
        let mut cmp_sig = sig.clone();
        cmp_sig.data[80].re = 1.0;
        let comparisons = vec![CompareSpectrum {
            id: 2,
            name: "Denoised".into(),
            signal: Some(&cmp_sig),
            color: CYAN,
        }];
        integ.sync_compare_cache(&sig, &comparisons);
        let Action::Export(_, batch_csv) = integ.build_integrals_csv_export("Primary", &rows)
        else {
            panic!("expected batch integrals.csv");
        };
        let batch_csv_str = String::from_utf8(batch_csv).unwrap();
        assert!(batch_csv_str.contains("Primary") && batch_csv_str.contains("Denoised"));

        let Action::Export(_, batch_json) =
            integ.build_integrals_json_export(7, "Primary", &sig, &rows)
        else {
            panic!("expected batch integrals.json");
        };
        let batch_arr: Vec<serde_json::Value> = serde_json::from_slice(&batch_json).unwrap();
        assert_eq!(batch_arr.len(), 4);
        assert_eq!(batch_arr[0]["source"], "Primary");
        assert_eq!(batch_arr[2]["source"], "Denoised");
    }
}
