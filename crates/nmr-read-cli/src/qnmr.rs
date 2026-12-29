//! Internal-standard measurements and replayable methods.
use clap::Args;
use nmr_core::{
    AnalyticalReport, IntegralRegion, QnmrMethod, QnmrOptions, QnmrResult, QnmrSignal,
    ReportFormat, Signal1D, SvgOptions, parse_solvent_id,
};
use nmr_dsp::measure::{MeasureOptions, Region};
use nmr_dsp::qnmr::evaluate_qnmr;
use nmr_io::{export_qnmr_csv, export_qnmr_json, export_report, export_svg_1d, load_from_path};
use nmr_workflow::{
    AnalysisPage, AnalysisSettings, IntegralSettings, NmrNode, NodePos, WorkflowDocument,
    WorkflowGraph,
};
use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};

fn parse_ppm_pair(raw: &str) -> Result<(f64, f64), String> {
    let Some((a, b)) = raw.split_once(':') else {
        return Err("Expected HIGH:LOW ppm range, e.g. --analyte-region 4.2:4.0".into());
    };
    let hi: f64 = a.trim().parse().map_err(|_| "Invalid HIGH ppm value")?;
    let lo: f64 = b.trim().parse().map_err(|_| "Invalid LOW ppm value")?;
    if !hi.is_finite() || !lo.is_finite() {
        return Err("Region bounds must be finite ppm values".into());
    }
    Ok((hi.max(lo), hi.min(lo)))
}

#[derive(Args)]
pub(crate) struct Qnmr {
    /// Phased, baseline-corrected frequency-domain 1D spectrum.
    input: PathBuf,
    /// Downfield bound (ppm) of internal standard resonance.
    #[arg(long, allow_negative_numbers = true)]
    std_from: f64,
    /// Upfield bound (ppm) of internal standard resonance.
    #[arg(long, allow_negative_numbers = true)]
    std_to: f64,
    /// Molar mass of internal standard (g/mol).
    #[arg(long)]
    std_mw: f64,
    /// Weighed mass of internal standard (mg).
    #[arg(long)]
    std_mass: f64,
    /// Certified purity fraction of standard in (0, 1] (or percent in (1, 100]).
    #[arg(long, default_value_t = 0.999)]
    std_purity: f64,
    /// Number of equivalent protons in the internal standard resonance.
    #[arg(long)]
    std_h: f64,
    /// Analyte integration window HIGH:LOW in ppm (repeatable).
    #[arg(long = "analyte-region", value_name = "HIGH:LOW", value_parser = parse_ppm_pair, allow_hyphen_values = true, required = true)]
    analyte_regions: Vec<(f64, f64)>,
    /// Molar mass of analyte (g/mol).
    #[arg(long)]
    analyte_mw: f64,
    /// Weighed analyte sample mass (mg) for mass-% purity calculation.
    #[arg(long)]
    analyte_mass: Option<f64>,
    /// NMR solution volume (mL) for molar concentration (mM) calculation.
    #[arg(long)]
    analyte_volume: Option<f64>,
    /// Equivalent protons per analyte region (provide once for all regions or once per region).
    #[arg(long = "analyte-h", required = true)]
    analyte_h: Vec<f64>,
    /// Solvent for possible impurity overlaps, otherwise use recognized metadata.
    #[arg(long)]
    solvent: Option<String>,
    /// Subtract the straight chord through each pair of interpolated endpoints.
    #[arg(long)]
    local_baseline: bool,
    /// Signal-free ppm interval for sample SD (at least 16 bins, no overlap).
    #[arg(long, value_name="HIGH:LOW", value_parser=parse_ppm_pair, allow_hyphen_values=true)]
    noise_region: Option<(f64, f64)>,
    /// Advisory linear peak SNR threshold. This is not a compliance test.
    #[arg(long, default_value_t = 150.0)]
    min_snr: f64,
    /// Relative standard uncertainty of standard mass (%).
    #[arg(long, default_value_t = 0.2)]
    std_mass_u_pct: f64,
    /// Relative standard uncertainty of standard purity (%).
    #[arg(long, default_value_t = 0.1)]
    std_purity_u_pct: f64,
    /// Relative standard uncertainty of sample mass (%).
    #[arg(long, default_value_t = 0.2)]
    sample_mass_u_pct: f64,
    /// Relative standard uncertainty of final solution volume (%).
    #[arg(long, default_value_t = 0.5)]
    volume_u_pct: f64,
    /// Relative standard uncertainty of standard area (%). Overrides SNR proxy.
    #[arg(long)]
    std_area_u_pct: Option<f64>,
    /// Relative standard uncertainty per analyte region (%). Overrides SNR proxy.
    #[arg(long)]
    analyte_area_u_pct: Option<f64>,
    /// Write a per-window table of signed areas, SNR, sensitivity and estimates.
    #[arg(long)]
    out_csv: Option<PathBuf>,
    /// Write a self-contained .html, .md or .json analytical report.
    #[arg(long)]
    out_report: Option<PathBuf>,
    /// Save a Studio method that can also be replayed by nmr-read run.
    #[arg(long, value_name = "METHOD.nmrflow.json")]
    out_workflow: Option<PathBuf>,
    /// Print the complete numerical result including assumptions and QC to stdout.
    #[arg(long)]
    json: bool,
}

impl Qnmr {
    fn inputs(&self, sig: &Signal1D) -> Result<(Vec<Region>, QnmrMethod), String> {
        if self.analyte_h.len() != 1 && self.analyte_h.len() != self.analyte_regions.len() {
            return Err("Pass --analyte-h once or once per --analyte-region.".into());
        }
        let solvent = match &self.solvent {
            Some(name) => {
                Some(parse_solvent_id(name).ok_or_else(|| format!("Unknown solvent '{name}'."))?)
            }
            None => sig.meta.solvent.as_deref().and_then(parse_solvent_id),
        };
        let mut regions = vec![Region {
            label: "Standard".into(),
            from_ppm: self.std_from,
            to_ppm: self.std_to,
        }];
        let mut analyte_regions = Vec::new();
        for (i, &(from_ppm, to_ppm)) in self.analyte_regions.iter().enumerate() {
            let label = format!("R{}", i + 1);
            let protons = self.analyte_h.get(i).copied().unwrap_or(self.analyte_h[0]);
            regions.push(Region {
                label: label.clone(),
                from_ppm,
                to_ppm,
            });
            analyte_regions.push(QnmrSignal {
                region: label,
                protons,
            });
        }
        let method = QnmrMethod {
            standard: QnmrSignal {
                region: "Standard".into(),
                protons: self.std_h,
            },
            standard_name: "Internal standard".into(),
            standard_mw_g_mol: self.std_mw,
            standard_mass_mg: self.std_mass,
            standard_purity_fraction: if self.std_purity > 1.0 {
                self.std_purity / 100.0
            } else {
                self.std_purity
            },
            standard_mass_rel: self.std_mass_u_pct / 100.0,
            standard_purity_rel: self.std_purity_u_pct / 100.0,
            analyte_name: "Analyte".into(),
            analyte_mw_g_mol: self.analyte_mw,
            sample_mass_mg: self.analyte_mass,
            volume_ml: self.analyte_volume,
            analyte_regions,
            solvent,
            noise_ppm: self.noise_region.map(|(hi, lo)| [hi, lo]),
            options: QnmrOptions {
                min_snr: self.min_snr,
                sample_mass_rel: self.sample_mass_u_pct / 100.0,
                volume_rel: self.volume_u_pct / 100.0,
                standard_area_rel: self.std_area_u_pct.map(|v| v / 100.0),
                analyte_area_rel: self.analyte_area_u_pct.map(|v| v / 100.0),
            },
        };
        Ok((regions, method))
    }

    fn workflow(&self, regions: Vec<Region>, method: QnmrMethod) -> Result<String, Box<dyn Error>> {
        let mut graph = WorkflowGraph::new();
        let key = self
            .input
            .file_name()
            .ok_or("Input needs a dataset name.")?
            .to_string_lossy()
            .into_owned();
        let id = graph.insert_node(
            NodePos::new(48.0, 96.0),
            NmrNode::LoadedDataset1D { dataset_key: key },
        );
        let mut analysis = AnalysisSettings {
            page: AnalysisPage::Integrals,
            spectrum: Some(id.0),
            ..Default::default()
        };
        analysis.areas.insert(
            id.0,
            IntegralSettings {
                regions,
                opts: MeasureOptions {
                    local_baseline: self.local_baseline,
                    ..Default::default()
                },
                qnmr: Some(method),
                ..Default::default()
            },
        );
        Ok(WorkflowDocument::from_graph(graph, analysis).to_json_pretty()?)
    }

    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        crate::output::validate(
            [&self.input],
            self.out_csv
                .iter()
                .chain(&self.out_report)
                .chain(&self.out_workflow),
        )?;
        if self.out_workflow.as_ref().is_some_and(|p| {
            !p.to_string_lossy()
                .to_lowercase()
                .ends_with(".nmrflow.json")
        }) {
            return Err("Use the .nmrflow.json extension for a Studio workflow.".into());
        }
        let sig = load_from_path(&self.input)?.into_1d()?;
        let (regions, method) = self.inputs(&sig)?;
        let result = evaluate_qnmr(&sig, &regions, self.local_baseline, &method)?;
        let report = self
            .out_report
            .as_ref()
            .map(|path| render_report(path, &sig, &result))
            .transpose()?;
        let workflow = if self.out_workflow.is_some() {
            Some(self.workflow(regions, method)?)
        } else {
            None
        };
        if let Some(path) = &self.out_csv {
            fs::write(path, export_qnmr_csv(&result))?;
        }
        if let Some((path, data)) = self.out_report.zip(report) {
            fs::write(path, data)?;
        }
        if let Some((path, data)) = self.out_workflow.zip(workflow) {
            fs::write(path, data)?;
        }
        if self.json {
            println!("{}", export_qnmr_json(&result)?);
        } else {
            if let (Some(p), Some(u)) = (result.purity_percent, result.purity_uncertainty_percent) {
                println!("Purity:        {p:.3} ± {u:.3} % w/w");
            }
            if let (Some(c), Some(u)) =
                (result.concentration_mm, result.concentration_uncertainty_mm)
            {
                println!("Concentration: {c:.3} ± {u:.3} mM");
            }
            println!("Molar ratio:   {:.6}", result.molar_ratio);
            println!(
                "Estimated 1σ only. Review input assumptions and region diagnostics with --json."
            );
            for w in &result.warnings {
                println!("WARNING [{}]: {}", w.code, w.message);
            }
        }
        Ok(())
    }
}

fn render_report(path: &Path, sig: &Signal1D, result: &QnmrResult) -> Result<String, String> {
    let format = match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase()
        .as_str()
    {
        "html" | "htm" => ReportFormat::Html,
        "md" => ReportFormat::Markdown,
        "json" => ReportFormat::Json,
        _ => return Err("Use a .html, .md or .json extension for --out-report.".into()),
    };
    let audit = result.audit.as_ref().ok_or("Missing qNMR audit.")?;
    let integrals: Vec<_> = audit
        .windows
        .iter()
        .map(|w| IntegralRegion {
            ppm_high: w.ppm_high,
            ppm_low: w.ppm_low,
            raw_integral: w.integral,
            normalized_integral: w.integral / audit.windows[0].integral,
        })
        .collect();
    let svg = export_svg_1d(
        sig,
        &SvgOptions {
            title: Some(sig.meta.title.clone()),
            show_integrals: true,
            ..Default::default()
        },
        None,
        Some(&integrals),
        None,
        None,
    );
    let report = AnalyticalReport {
        title: sig.meta.title.clone(),
        nucleus: sig.meta.axis.nucleus.clone(),
        spectrometer_freq_mhz: sig.known_sf_mhz().unwrap_or(0.0),
        format_source: format!("{:?}", sig.meta.format),
        solvent: audit.method.solvent.map(|s| s.display_name().to_owned()),
        integrals,
        qnmr: Some(result.clone()),
        ..Default::default()
    };
    Ok(export_report(&report, Some(&svg), format))
}
