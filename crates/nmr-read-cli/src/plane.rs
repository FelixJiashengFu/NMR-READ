use clap::{Args, ValueEnum};
use nmr_core::{Domain, Peak2D, QuadratureMode, Signal1D, Signal2D, SvgOptions};
use nmr_dsp::contour::{ContourOptions, extract_contours_2d, integrate_peak_2d_ellipse};
use nmr_dsp::plane::{Axis, PlaneConfig, Polarity, Projection, projection};
use nmr_io::{
    LoadedDataset,
    export::{export_axis_csv, export_csv},
    export_svg_2d, load_from_path,
};
use nmr_workflow::{
    AnalysisPage, AnalysisSettings, ExplorerSettings, InPinId, NmrNode, NodeId, NodeOutput,
    NodePos, OutPinId, WorkflowDocument, WorkflowGraph, evaluate_document,
    evaluate_saved_explorers,
};
use std::{collections::BTreeMap, error::Error, fs, path::PathBuf, sync::Arc};

#[derive(Clone, Copy, ValueEnum)]
enum Channel {
    Positive,
    Negative,
    Both,
    Magnitude,
}

#[derive(Clone, Copy, ValueEnum)]
enum Reduction {
    MaxAbs,
    Sum,
    MaxMagnitude,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum QuadratureArg {
    Auto,
    States,
    StatesTppi,
    EchoAntiecho,
    Tppi,
    Qseq,
    Qf,
}

impl QuadratureArg {
    fn to_mode(self) -> QuadratureMode {
        match self {
            Self::Auto => QuadratureMode::Undefined,
            Self::States => QuadratureMode::States,
            Self::StatesTppi => QuadratureMode::StatesTppi,
            Self::EchoAntiecho => QuadratureMode::EchoAntiecho,
            Self::Tppi => QuadratureMode::Tppi,
            Self::Qseq => QuadratureMode::Qseq,
            Self::Qf => QuadratureMode::Qf,
        }
    }
}

#[derive(Args)]
pub(crate) struct Analyze2d {
    input: PathBuf,
    /// Complete the FFT on time-domain axes before analysis.
    #[arg(long)]
    fft: bool,
    /// Indirect-dimension quadrature detection mode for phase-sensitive 2D FFT.
    #[arg(long, value_enum, default_value_t = QuadratureArg::Auto)]
    quadrature: QuadratureArg,
    /// Direct-dimension (F2) zero-order phase correction in degrees.
    #[arg(long, allow_negative_numbers = true)]
    f2_p0: Option<f64>,
    /// Direct-dimension (F2) first-order phase correction in degrees.
    #[arg(long, allow_negative_numbers = true)]
    f2_p1: Option<f64>,
    /// Indirect-dimension (F1) zero-order phase correction in degrees.
    #[arg(long, allow_negative_numbers = true)]
    f1_p0: Option<f64>,
    /// Indirect-dimension (F1) first-order phase correction in degrees.
    #[arg(long, allow_negative_numbers = true)]
    f1_p1: Option<f64>,
    /// Pick signed real peaks or local maxima of the complex modulus.
    #[arg(long, value_enum, default_value_t = Channel::Magnitude)]
    polarity: Channel,
    /// Minimum height / adjacent-bin noise proxy (0 disables this threshold).
    #[arg(long, default_value_t = PlaneConfig::default().min_snr)]
    min_snr: f64,
    /// Minimum percent of the strongest eligible bin (0 to 100).
    #[arg(long, default_value_t = PlaneConfig::default().min_percent)]
    min_percent: f64,
    /// Reject centres this close to F1 = F2 (same nucleus only, 0 disables).
    #[arg(long, default_value_t = PlaneConfig::default().exclude_diagonal_ppm)]
    exclude_diagonal_ppm: f64,
    /// Keep at most this many candidates, strongest first.
    #[arg(long, default_value_t = PlaneConfig::default().max_peaks)]
    max_peaks: usize,
    /// Integrate elliptical 2D peak volumes around each picked cross-peak.
    #[arg(long)]
    integrate_volume: bool,
    /// Half-radius in bins used for elliptical 2D peak volume integration.
    #[arg(long, default_value_t = 3)]
    radius_bins: usize,
    /// Write the peak table as CSV with zero-based bin indices.
    #[arg(long, value_name = "CSV")]
    out_peaks: Option<PathBuf>,
    /// Export a publication vector SVG contour plot with linked F2/F1 projections.
    #[arg(long, value_name = "SVG")]
    out_svg: Option<PathBuf>,
    /// Number of geometric contour levels for --out-svg.
    #[arg(long, default_value_t = 12)]
    contour_levels: usize,
    /// Geometric spacing factor between contour levels (> 1.0).
    #[arg(long, default_value_t = 1.4)]
    contour_factor: f64,
    /// Base contour floor fraction of peak max (0..1).
    #[arg(long, default_value_t = 0.05)]
    contour_floor: f64,
    /// Print a calibrated JSON peak report instead of the text table.
    #[arg(long)]
    json: bool,
    /// Include an axis metadata comment in slice and projection CSV exports.
    #[arg(long)]
    axis_csv: bool,
    /// Select the nearest row at this F1 chemical shift.
    #[arg(
        long,
        value_name = "PPM",
        allow_negative_numbers = true,
        requires = "out_row"
    )]
    row_at_f1: Option<f64>,
    /// Export the selected row along F2 as a 1D spectrum.
    #[arg(long, value_name = "CSV", requires = "row_at_f1")]
    out_row: Option<PathBuf>,
    /// Select the nearest column at this F2 chemical shift.
    #[arg(
        long,
        value_name = "PPM",
        allow_negative_numbers = true,
        requires = "out_col"
    )]
    col_at_f2: Option<f64>,
    /// Export the selected column along F1 as a 1D spectrum.
    #[arg(long, value_name = "CSV", requires = "col_at_f2")]
    out_col: Option<PathBuf>,
    /// Project by signed real extremum, complex sum, or largest modulus.
    #[arg(long, value_enum, default_value_t = Reduction::MaxMagnitude)]
    projection: Reduction,
    /// Export the 1D projection along F1, collapsing F2.
    #[arg(long, value_name = "CSV")]
    out_f1: Option<PathBuf>,
    /// Export the 1D projection along F2, collapsing F1.
    #[arg(long, value_name = "CSV")]
    out_f2: Option<PathBuf>,
    /// Save a Studio workflow that can also be replayed by nmr-read run.
    #[arg(long, value_name = "METHOD.nmrflow.json")]
    out_workflow: Option<PathBuf>,
}

struct CompiledAnalyze2d {
    dataset_key: String,
    doc: WorkflowDocument,
    plane_node: NodeId,
    row_node: Option<NodeId>,
    col_node: Option<NodeId>,
    f1_node: Option<NodeId>,
    f2_node: Option<NodeId>,
}

impl Analyze2d {
    fn compile_workflow(
        &self,
        raw_plane: &Signal2D,
        cfg: &PlaneConfig,
        kind: Projection,
    ) -> Result<CompiledAnalyze2d, Box<dyn Error>> {
        let has_phase = self.f2_p0.is_some()
            || self.f2_p1.is_some()
            || self.f1_p0.is_some()
            || self.f1_p1.is_some();
        let (f2_p0, f2_p1, f1_p0, f1_p1) = (
            self.f2_p0.unwrap_or(0.0),
            self.f2_p1.unwrap_or(0.0),
            self.f1_p0.unwrap_or(0.0),
            self.f1_p1.unwrap_or(0.0),
        );
        if [f2_p0, f2_p1, f1_p0, f1_p1].iter().any(|v| !v.is_finite()) {
            return Err("2D phase correction angles must be finite.".into());
        }
        let needs_fft = [raw_plane.f1_domain, raw_plane.f2_domain].contains(&Domain::Time);
        if needs_fft && !self.fft {
            return Err("Use --fft to transform time-domain axes before 2D analysis.".into());
        }

        let dataset_key = self
            .input
            .file_name()
            .ok_or("Input needs a dataset name.")?
            .to_string_lossy()
            .into_owned();
        let mut graph = WorkflowGraph::new();
        let src_id = graph.insert_node(
            NodePos::new(48.0, 96.0),
            NmrNode::LoadedDataset2D {
                dataset_key: dataset_key.clone(),
            },
        );
        let mut plane_node = src_id;
        let mut trace_x = 268.0f32;

        if needs_fft || has_phase {
            let quad = match self.quadrature.to_mode() {
                QuadratureMode::Undefined => None,
                mode => Some(mode),
            };
            let fft_id = graph.insert_node(
                NodePos::new(268.0, 96.0),
                NmrNode::Fft2D {
                    transform_f1: true,
                    quadrature_mode: quad,
                    f2_p0_deg: f2_p0,
                    f2_p1_deg: f2_p1,
                    f1_p0_deg: f1_p0,
                    f1_p1_deg: f1_p1,
                    f2_zero_fill: 0,
                    f1_zero_fill: 0,
                    remove_df_f2: false,
                },
            );
            graph.connect(
                OutPinId {
                    node: src_id,
                    output: 0,
                },
                InPinId {
                    node: fft_id,
                    input: 0,
                },
            );
            plane_node = fft_id;
            trace_x = 488.0;
        }

        let mut trace_y = 96.0f32;
        let mut add_trace = |axis: Axis, fixed_ppm: f64, projection: Option<Projection>| {
            let id = graph.insert_node(
                NodePos::new(trace_x, trace_y),
                NmrNode::Trace2D {
                    axis,
                    fixed_ppm,
                    projection,
                },
            );
            graph.connect(
                OutPinId {
                    node: plane_node,
                    output: 0,
                },
                InPinId { node: id, input: 0 },
            );
            trace_y += 120.0;
            id
        };

        let row_node = self
            .out_row
            .as_ref()
            .zip(self.row_at_f1)
            .map(|(_, ppm)| add_trace(Axis::F2, ppm, None));
        let col_node = self
            .out_col
            .as_ref()
            .zip(self.col_at_f2)
            .map(|(_, ppm)| add_trace(Axis::F1, ppm, None));
        let f1_node = self
            .out_f1
            .as_ref()
            .map(|_| add_trace(Axis::F1, 0.0, Some(kind)));
        let f2_node = self
            .out_f2
            .as_ref()
            .map(|_| add_trace(Axis::F2, 0.0, Some(kind)));

        let mut analysis = AnalysisSettings {
            page: AnalysisPage::Explorer,
            plane: Some(plane_node.0),
            ..Default::default()
        };
        analysis.maps.insert(
            plane_node.0,
            ExplorerSettings {
                cfg: *cfg,
                contour_levels: self.contour_levels,
                contour_factor: self.contour_factor,
                contour_floor_pct: self.contour_floor * 100.0,
                ..Default::default()
            },
        );

        Ok(CompiledAnalyze2d {
            dataset_key,
            doc: WorkflowDocument::from_graph(graph, analysis),
            plane_node,
            row_node,
            col_node,
            f1_node,
            f2_node,
        })
    }

    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        if self.out_workflow.as_ref().is_some_and(|p| {
            !p.to_string_lossy()
                .to_lowercase()
                .ends_with(".nmrflow.json")
        }) {
            return Err("Use the .nmrflow.json extension for a Studio workflow.".into());
        }
        let LoadedDataset::D2(raw_plane) = load_from_path(&self.input)? else {
            return Err("analyze2d requires a 2D dataset.".into());
        };
        let original_domains = [raw_plane.f1_domain, raw_plane.f2_domain];
        let cfg = PlaneConfig {
            polarity: match self.polarity {
                Channel::Positive => Polarity::Positive,
                Channel::Negative => Polarity::Negative,
                Channel::Both => Polarity::Both,
                Channel::Magnitude => Polarity::Magnitude,
            },
            min_snr: self.min_snr,
            min_percent: self.min_percent,
            exclude_diagonal_ppm: self.exclude_diagonal_ppm,
            max_peaks: self.max_peaks,
        };
        let kind = match self.projection {
            Reduction::MaxAbs => Projection::MaxAbs,
            Reduction::Sum => Projection::Sum,
            Reduction::MaxMagnitude => Projection::MaxMagnitude,
        };

        let compiled = self.compile_workflow(&raw_plane, &cfg, kind)?;
        let mut datasets_2d = BTreeMap::new();
        datasets_2d.insert(compiled.dataset_key.clone(), Arc::new(raw_plane));
        let eval = evaluate_document(&compiled.doc, &BTreeMap::new(), &datasets_2d);
        if !eval.errors.is_empty() {
            let errs: Vec<String> = eval
                .errors
                .iter()
                .map(|(&id, msg)| (id, format!("node #{}: {msg}", id.0)))
                .collect::<BTreeMap<_, _>>()
                .into_values()
                .collect();
            return Err(errs.join("; ").into());
        }
        let mut explorers = evaluate_saved_explorers(&eval, &compiled.doc.analysis);
        let report = explorers
            .remove(&compiled.plane_node.0)
            .ok_or("2D explorer evaluation produced no report.")??;
        let Some(NodeOutput::D2(plane)) = eval.outputs.get(&compiled.plane_node) else {
            return Err("Compiled 2D workflow did not produce a 2D plane.".into());
        };

        let use_mag = matches!(self.polarity, Channel::Magnitude);
        let volumes: Vec<Option<f64>> = report
            .peaks
            .iter()
            .map(|p| {
                self.integrate_volume.then(|| {
                    integrate_peak_2d_ellipse(
                        plane,
                        p.row,
                        p.col,
                        self.radius_bins,
                        self.radius_bins,
                        use_mag,
                    )
                })
            })
            .collect();

        let trace_sig = |node: Option<NodeId>| -> Option<&Signal1D> {
            node.and_then(|id| eval.outputs.get(&id))
                .and_then(|out| match out {
                    NodeOutput::D1(s) => Some(s.as_ref()),
                    _ => None,
                })
        };
        let trace_csv = if self.axis_csv {
            export_axis_csv
        } else {
            export_csv
        };

        let mut files = Vec::new();
        if let Some(wf_path) = &self.out_workflow {
            files.push((wf_path.clone(), compiled.doc.to_json_pretty()?));
        }
        if let Some(path) = &self.out_peaks {
            files.push((path.clone(), report.to_csv()));
        }
        for (path, node) in [
            (&self.out_row, compiled.row_node),
            (&self.out_col, compiled.col_node),
            (&self.out_f1, compiled.f1_node),
            (&self.out_f2, compiled.f2_node),
        ] {
            if let (Some(path), Some(sig)) = (path, trace_sig(node)) {
                files.push((path.clone(), trace_csv(sig)));
            }
        }
        if let Some(svg_path) = &self.out_svg {
            let svg = self.render_2d_svg(
                plane,
                &report.peaks,
                &volumes,
                kind,
                use_mag,
                trace_sig(compiled.f2_node),
                trace_sig(compiled.f1_node),
            )?;
            files.push((svg_path.clone(), svg));
        }

        crate::output::validate([&self.input], files.iter().map(|(path, _)| path))?;
        for (path, text) in files {
            fs::write(path, text)?;
        }

        if self.json {
            let mut json = serde_json::to_value(&report)?;
            if self.integrate_volume
                && let Some(arr) = json["peaks"].as_array_mut()
            {
                for (entry, vol) in arr.iter_mut().zip(&volumes) {
                    entry["volume"] = serde_json::json!(vol);
                }
            }
            json["title"] = serde_json::json!(plane.meta.title);
            json["shape"] = serde_json::json!([plane.rows, plane.cols]);
            json["axes"] = serde_json::json!([plane.meta.indirect_axis, plane.meta.axis]);
            json["input_domains"] = serde_json::json!(original_domains);
            json["config"] = serde_json::json!(cfg);
            println!("{}", serde_json::to_string_pretty(&json)?);
        } else {
            self.print_text_summary(plane, &cfg, &report, &volumes);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn render_2d_svg(
        &self,
        plane: &Signal2D,
        peaks: &[nmr_dsp::plane::Peak2D],
        volumes: &[Option<f64>],
        kind: Projection,
        use_mag: bool,
        f2_trace: Option<&Signal1D>,
        f1_trace: Option<&Signal1D>,
    ) -> Result<String, Box<dyn Error>> {
        if !self.contour_floor.is_finite()
            || self.contour_floor <= 0.0
            || self.contour_floor >= 1.0
            || !self.contour_factor.is_finite()
            || self.contour_factor <= 1.0
        {
            return Err("Expected 0 < --contour-floor < 1 and --contour-factor > 1.".into());
        }
        let copts = ContourOptions {
            base_fraction: self.contour_floor,
            level_factor: self.contour_factor,
            num_levels: self.contour_levels.max(1),
            positive: true,
            negative: !use_mag,
            use_magnitude: use_mag,
        };
        let contours = extract_contours_2d(plane, &copts)?;
        let f2_proj = match f2_trace {
            Some(s) => s.real(),
            None => projection(plane, Axis::F2, kind)?.real(),
        };
        let f1_proj = match f1_trace {
            Some(s) => s.real(),
            None => projection(plane, Axis::F1, kind)?.real(),
        };
        let peak_markers: Vec<Peak2D> = peaks
            .iter()
            .zip(volumes)
            .map(|(p, &vol)| Peak2D {
                f1_index: p.row as f64,
                f2_index: p.col as f64,
                f1_ppm: p.f1_ppm,
                f2_ppm: p.f2_ppm,
                intensity: p.intensity,
                snr: p.snr.unwrap_or(0.0),
                volume: vol,
                label: None,
            })
            .collect();
        Ok(export_svg_2d(
            plane,
            &contours,
            &SvgOptions::default(),
            Some(&peak_markers),
            Some(&f2_proj),
            Some(&f1_proj),
        ))
    }

    fn print_text_summary(
        &self,
        plane: &Signal2D,
        cfg: &PlaneConfig,
        report: &nmr_dsp::plane::PlaneReport,
        volumes: &[Option<f64>],
    ) {
        println!(
            "{} | F1 × F2: {} × {} | {:?} | noise={:.4e}, threshold={:.4e} | {} of {} candidates",
            plane.meta.title,
            plane.rows,
            plane.cols,
            cfg.polarity,
            report.noise_sigma,
            report.threshold,
            report.peaks.len(),
            report.total_candidates
        );
        if self.integrate_volume {
            println!("    F1 (ppm)     F2 (ppm)      Intensity        SNR         Volume");
        } else {
            println!("    F1 (ppm)     F2 (ppm)      Intensity        SNR");
        }
        for (p, &vol) in report.peaks.iter().zip(volumes) {
            let snr = p
                .snr
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "n/a".into());
            if let Some(v) = vol {
                println!(
                    "{:12.6} {:12.6} {:14.5e} {:>10} {:14.5e}",
                    p.f1_ppm, p.f2_ppm, p.intensity, snr, v
                );
            } else {
                println!(
                    "{:12.6} {:12.6} {:14.5e} {:>10}",
                    p.f1_ppm, p.f2_ppm, p.intensity, snr
                );
            }
        }
    }
}
