use crate::ExportFormat;
use clap::Args;
use nmr_core::{QualityMetrics, Signal1D, Signal2D};
use nmr_dsp::measure::{Measurement, measurements_csv};
use nmr_io::export::{export_axis_csv, export_csv, export_peaks_csv};
use nmr_io::jcamp::write_jcamp_dx;
use nmr_io::pipe::write_nmrpipe_1d;
use nmr_io::{LoadedDataset, load_from_path};
use nmr_workflow::{
    EvalResults, NodeId, NodeOutput, WorkflowDocument, evaluate_document, evaluate_saved_explorers,
    evaluate_saved_integrals, evaluate_saved_qnmr,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

type DynResult<T> = Result<T, Box<dyn Error>>;

#[derive(Args)]
#[command(
    after_help = "Examples:\n  nmr-read run workflow.nmrflow.json samples/*.fid --out-dir out/ --format axis-csv\n  nmr-read run compare.nmrflow.json --bind sample=a.csv --bind ref=b.csv --json\n  nmr-read run compare.nmrflow.json batch/*.csv --bind ref=ref.csv --source-key sample --out-dir out/"
)]
pub(crate) struct Run {
    /// Path to a saved Studio workflow (.nmrflow.json).
    workflow: PathBuf,
    /// One or more input datasets to bind to the workflow's single unbound source node (or --source-key).
    inputs: Vec<PathBuf>,
    /// Explicitly bind a workflow loaded dataset key: KEY=PATH (repeatable).
    #[arg(long = "bind", value_name = "KEY=PATH", value_parser = parse_binding)]
    bindings: Vec<(String, PathBuf)>,
    /// Designate which loaded dataset key receives each positional input in multi-source workflows.
    #[arg(long, value_name = "KEY")]
    source_key: Option<String>,
    /// Directory where per-sample exports and combined summary files are written.
    #[arg(long, value_name = "DIR")]
    out_dir: Option<PathBuf>,
    /// Export format for 1D spectra written to --out-dir.
    #[arg(long, value_enum, default_value_t = ExportFormat::Csv)]
    format: ExportFormat,
    /// Print a machine-readable JSON summary report to stdout.
    #[arg(long)]
    json: bool,
    /// Continue processing remaining batch inputs after a sample fails; exit non-zero if any fail.
    #[arg(long)]
    continue_on_error: bool,
}

fn parse_binding(raw: &str) -> Result<(String, PathBuf), String> {
    let Some((key, path)) = raw.split_once('=') else {
        return Err("Expected KEY=PATH, e.g. --bind sample.fid=data/sample1.fid".into());
    };
    let key = key.trim();
    let path = path.trim();
    if key.is_empty() || path.is_empty() {
        return Err("Both KEY and PATH must be non-empty in --bind KEY=PATH".into());
    }
    Ok((key.to_string(), PathBuf::from(path)))
}

#[derive(Default, Clone, Copy)]
struct SourceExpectation {
    needs_1d: bool,
    needs_2d: bool,
}

struct SampleJob {
    stem: String,
    source_label: String,
    input_path: Option<PathBuf>,
    target_key: Option<String>,
}

#[derive(Serialize)]
struct RunSummary {
    workflow: String,
    total: usize,
    succeeded: usize,
    failed: usize,
    samples: Vec<SampleReport>,
}

#[derive(Serialize)]
struct SampleReport {
    sample: String,
    source: String,
    status: &'static str,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    errors: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    exported_files: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    peaks: Vec<PeakNodeSummary>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    metrics: Vec<MetricsNodeSummary>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    integrals: BTreeMap<usize, Vec<Measurement>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    qnmr: BTreeMap<usize, nmr_core::QnmrResult>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    explorers_2d: Vec<Explorer2DSummary>,
}

#[derive(Serialize)]
struct PeakNodeSummary {
    node_id: usize,
    count: usize,
    peaks_ppm: Vec<f64>,
}

#[derive(Serialize)]
struct MetricsNodeSummary {
    node_id: usize,
    label: String,
    metrics: QualityMetrics,
}

#[derive(Serialize)]
struct Explorer2DSummary {
    node_id: usize,
    peak_count: usize,
    total_candidates: usize,
    threshold: f64,
}

fn collect_expected_sources(doc: &WorkflowDocument) -> BTreeMap<String, SourceExpectation> {
    let mut map: BTreeMap<String, SourceExpectation> = BTreeMap::new();
    for src in doc.loaded_sources() {
        let entry = map.entry(src.dataset_key).or_default();
        if src.is_2d {
            entry.needs_2d = true;
        } else {
            entry.needs_1d = true;
        }
    }
    map
}

fn format_key_list(keys: impl IntoIterator<Item = String>) -> String {
    keys.into_iter()
        .map(|k| format!("'{k}'"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn plan_jobs(
    workflow: &Path,
    inputs: &[PathBuf],
    bindings: &[(String, PathBuf)],
    source_key: Option<&str>,
    expected: &BTreeMap<String, SourceExpectation>,
) -> DynResult<(BTreeMap<String, PathBuf>, Vec<SampleJob>)> {
    let expected_list = format_key_list(expected.keys().cloned());
    let mut fixed_binds = BTreeMap::new();
    for (key, path) in bindings {
        if !expected.contains_key(key) {
            return Err(format!(
                "Unknown --bind dataset key '{key}'. Expected workflow dataset keys: {}",
                if expected.is_empty() {
                    "(none — workflow has no loaded dataset nodes)".to_string()
                } else {
                    expected_list
                }
            )
            .into());
        }
        if fixed_binds.insert(key.clone(), path.clone()).is_some() {
            return Err(format!("Duplicate --bind key '{key}'.").into());
        }
    }

    if let Some(key) = source_key {
        if !expected.contains_key(key) {
            return Err(format!(
                "Unknown --source-key '{key}'. Expected workflow dataset keys: {expected_list}."
            )
            .into());
        }
        if fixed_binds.contains_key(key) {
            return Err(format!(
                "Dataset key '{key}' cannot be specified in both --bind and --source-key."
            )
            .into());
        }
        if inputs.is_empty() {
            return Err(format!(
                "--source-key '{key}' requires at least one positional input dataset."
            )
            .into());
        }
    }

    if expected.is_empty() {
        if !inputs.is_empty() {
            return Err(
                "Workflow has no loaded dataset source nodes; omit positional input paths.".into(),
            );
        }
        let stem = sanitize_stem(workflow);
        return Ok((
            fixed_binds,
            vec![SampleJob {
                stem,
                source_label: workflow.display().to_string(),
                input_path: None,
                target_key: None,
            }],
        ));
    }

    if inputs.is_empty() {
        let missing: Vec<String> = expected
            .keys()
            .filter(|k| !fixed_binds.contains_key(*k))
            .cloned()
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "Missing dataset binding(s) for workflow key(s): {}. Pass input path(s) or --bind KEY=PATH (expected keys: {expected_list}).",
                format_key_list(missing)
            )
            .into());
        }
        let stem = if fixed_binds.len() == 1 {
            sanitize_stem(fixed_binds.values().next().unwrap())
        } else {
            sanitize_stem(workflow)
        };
        let label = fixed_binds
            .iter()
            .map(|(k, p)| format!("{k}={}", p.display()))
            .collect::<Vec<_>>()
            .join(", ");
        return Ok((
            fixed_binds,
            vec![SampleJob {
                stem,
                source_label: label,
                input_path: None,
                target_key: None,
            }],
        ));
    }

    let target_key = if let Some(key) = source_key {
        key.to_string()
    } else {
        let unbound: Vec<String> = expected
            .keys()
            .filter(|k| !fixed_binds.contains_key(*k))
            .cloned()
            .collect();
        match unbound.as_slice() {
            [only] => only.clone(),
            [] => {
                return Err(format!(
                    "All workflow dataset keys ({expected_list}) are already bound via --bind; omit positional inputs or remove the conflicting --bind."
                )
                .into());
            }
            _ => {
                return Err(format!(
                    "Ambiguous dataset binding: workflow expects multiple unbound dataset keys ({}). Pass --bind KEY=PATH for fixed sources and/or --source-key KEY for batch inputs.",
                    format_key_list(unbound)
                )
                .into());
            }
        }
    };

    let missing_fixed: Vec<String> = expected
        .keys()
        .filter(|k| *k != &target_key && !fixed_binds.contains_key(*k))
        .cloned()
        .collect();
    if !missing_fixed.is_empty() {
        return Err(format!(
            "Missing --bind KEY=PATH for remaining workflow dataset key(s): {} (expected keys: {expected_list}).",
            format_key_list(missing_fixed)
        )
        .into());
    }

    let stems = disambiguate_stems(inputs);
    let jobs = inputs
        .iter()
        .zip(stems)
        .map(|(path, stem)| SampleJob {
            stem,
            source_label: path.display().to_string(),
            input_path: Some(path.clone()),
            target_key: Some(target_key.clone()),
        })
        .collect();

    Ok((fixed_binds, jobs))
}

fn sanitize_stem(path: &Path) -> String {
    let raw = path
        .file_stem()
        .or_else(|| path.file_name())
        .map(|s| s.to_string_lossy())
        .unwrap_or_default();
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        "sample".into()
    } else {
        trimmed.to_string()
    }
}

fn disambiguate_stems(paths: &[PathBuf]) -> Vec<String> {
    let raw: Vec<String> = paths.iter().map(|p| sanitize_stem(p)).collect();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for s in &raw {
        *counts.entry(s.to_ascii_lowercase()).or_insert(0) += 1;
    }
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut out = Vec::with_capacity(raw.len());
    for s in raw {
        let key = s.to_ascii_lowercase();
        let candidate = if counts[&key] == 1 && !used.contains(&key) {
            s
        } else {
            let idx = seen.entry(key).or_insert(0);
            loop {
                *idx += 1;
                let numbered = format!("{s}_{}", *idx);
                if !used.contains(&numbered.to_ascii_lowercase()) {
                    break numbered;
                }
            }
        };
        used.insert(candidate.to_ascii_lowercase());
        out.push(candidate);
    }
    out
}

fn insert_dataset_for_key(
    key: &str,
    path: &Path,
    expectation: SourceExpectation,
    datasets_1d: &mut BTreeMap<String, Arc<Signal1D>>,
    datasets_2d: &mut BTreeMap<String, Arc<Signal2D>>,
) -> Result<(), String> {
    let ds = load_from_path(path).map_err(|e| format!("{}: {e}", path.display()))?;
    match ds {
        LoadedDataset::D1(sig) => {
            if !expectation.needs_1d {
                return Err(format!(
                    "{}: loaded 1D dataset, but workflow source key '{key}' expects a 2D dataset.",
                    path.display()
                ));
            }
            datasets_1d.insert(key.to_string(), Arc::new(sig));
        }
        LoadedDataset::D2(mat) => {
            if !expectation.needs_2d {
                return Err(format!(
                    "{}: loaded 2D dataset, but workflow source key '{key}' expects a 1D dataset.",
                    path.display()
                ));
            }
            datasets_2d.insert(key.to_string(), Arc::new(mat));
        }
    }
    Ok(())
}

fn select_1d_exports<'a>(
    doc: &WorkflowDocument,
    eval: &'a EvalResults,
) -> Vec<(NodeId, &'a Signal1D)> {
    let mut visible_plots: Vec<(NodeId, &Signal1D)> = eval
        .outputs
        .iter()
        .filter_map(|(&id, out)| match out {
            NodeOutput::Plot1D {
                signal,
                visible: true,
                ..
            } => Some((id, signal.as_ref())),
            _ => None,
        })
        .collect();
    visible_plots.sort_by_key(|(id, _)| id.0);
    if !visible_plots.is_empty() {
        return visible_plots;
    }

    let mut all_plots: Vec<(NodeId, &Signal1D)> = eval
        .outputs
        .iter()
        .filter_map(|(&id, out)| match out {
            NodeOutput::Plot1D { signal, .. } => Some((id, signal.as_ref())),
            _ => None,
        })
        .collect();
    all_plots.sort_by_key(|(id, _)| id.0);
    if !all_plots.is_empty() {
        return all_plots;
    }

    let has_outgoing: BTreeSet<NodeId> = doc.wires.iter().map(|w| w.out_pin.node).collect();
    let mut sinks: Vec<(NodeId, &Signal1D)> = eval
        .outputs
        .iter()
        .filter_map(|(&id, out)| match out {
            NodeOutput::D1(sig) if !has_outgoing.contains(&id) => Some((id, sig.as_ref())),
            _ => None,
        })
        .collect();
    sinks.sort_by_key(|(id, _)| id.0);
    sinks
}

fn encode_1d(sig: &Signal1D, format: ExportFormat) -> (&'static str, Vec<u8>) {
    match format {
        ExportFormat::Csv => ("csv", export_csv(sig).into_bytes()),
        ExportFormat::AxisCsv => ("csv", export_axis_csv(sig).into_bytes()),
        ExportFormat::Jdx => ("jdx", write_jcamp_dx(sig).into_bytes()),
        ExportFormat::Pipe => ("ft1", write_nmrpipe_1d(sig)),
    }
}

#[allow(clippy::too_many_arguments)]
#[expect(
    clippy::too_many_lines,
    reason = "Existing workflow runner combines evaluation and exports"
)]
fn execute_sample(
    doc: &WorkflowDocument,
    job: &SampleJob,
    expected: &BTreeMap<String, SourceExpectation>,
    base_1d: &BTreeMap<String, Arc<Signal1D>>,
    base_2d: &BTreeMap<String, Arc<Signal2D>>,
    out_dir: Option<&Path>,
    format: ExportFormat,
    pending_writes: &mut Vec<(PathBuf, Vec<u8>)>,
) -> SampleReport {
    let mut datasets_1d = base_1d.clone();
    let mut datasets_2d = base_2d.clone();

    if let (Some(path), Some(key)) = (&job.input_path, &job.target_key)
        && let Err(e) =
            insert_dataset_for_key(key, path, expected[key], &mut datasets_1d, &mut datasets_2d)
    {
        return SampleReport {
            sample: job.stem.clone(),
            source: job.source_label.clone(),
            status: "error",
            errors: vec![e],
            exported_files: Vec::new(),
            peaks: Vec::new(),
            metrics: Vec::new(),
            integrals: BTreeMap::new(),
            qnmr: BTreeMap::new(),
            explorers_2d: Vec::new(),
        };
    }

    let eval = evaluate_document(doc, &datasets_1d, &datasets_2d);
    let mut errors: Vec<String> = eval
        .errors
        .iter()
        .map(|(&id, msg)| (id, format!("node #{}: {msg}", id.0)))
        .collect::<BTreeMap<_, _>>()
        .into_values()
        .collect();

    let integral_results = evaluate_saved_integrals(&eval, &doc.analysis);
    let mut integrals = BTreeMap::new();
    for (node_id, res) in integral_results {
        match res {
            Ok(rows) => {
                integrals.insert(node_id, rows);
            }
            Err(e) => errors.push(format!("integrals node #{node_id}: {e}")),
        }
    }

    let mut qnmr = BTreeMap::new();
    for (id, result) in evaluate_saved_qnmr(&eval, &doc.analysis) {
        match result {
            Ok(value) => {
                qnmr.insert(id, value);
            }
            Err(e) => errors.push(format!("qNMR node #{id}: {e}")),
        }
    }
    let explorer_results = evaluate_saved_explorers(&eval, &doc.analysis);
    let mut explorer_reports = Vec::new();
    for (node_id, res) in explorer_results {
        match res {
            Ok(report) => explorer_reports.push((node_id, report)),
            Err(e) => errors.push(format!("2D explorer node #{node_id}: {e}")),
        }
    }

    if !errors.is_empty() {
        return SampleReport {
            sample: job.stem.clone(),
            source: job.source_label.clone(),
            status: "error",
            errors,
            exported_files: Vec::new(),
            peaks: Vec::new(),
            metrics: Vec::new(),
            integrals: BTreeMap::new(),
            qnmr: BTreeMap::new(),
            explorers_2d: Vec::new(),
        };
    }

    let mut exported_files = Vec::new();
    if let Some(dir) = out_dir {
        let spectra = select_1d_exports(doc, &eval);
        let multi_spec = spectra.len() > 1;
        for (id, sig) in spectra {
            let (ext, bytes) = encode_1d(sig, format);
            let name = if multi_spec {
                format!("{}_node{}.{ext}", job.stem, id.0)
            } else {
                format!("{}.{ext}", job.stem)
            };
            exported_files.push(name.clone());
            pending_writes.push((dir.join(name), bytes));
        }

        let mut peak_nodes: Vec<(NodeId, &nmr_core::PeakList)> = eval
            .outputs
            .iter()
            .filter_map(|(&id, out)| match out {
                NodeOutput::Peaks(p) => Some((id, p.as_ref())),
                _ => None,
            })
            .collect();
        peak_nodes.sort_by_key(|(id, _)| id.0);
        let multi_peaks = peak_nodes.len() > 1;
        for (id, peaks) in &peak_nodes {
            let name = if multi_peaks {
                format!("{}_node{}_peaks.csv", job.stem, id.0)
            } else {
                format!("{}_peaks.csv", job.stem)
            };
            exported_files.push(name.clone());
            pending_writes.push((dir.join(name), export_peaks_csv(peaks).into_bytes()));
        }

        let multi_integrals = integrals.len() > 1;
        for (&node_id, rows) in &integrals {
            let name = if multi_integrals {
                format!("{}_node{node_id}_integrals.csv", job.stem)
            } else {
                format!("{}_integrals.csv", job.stem)
            };
            exported_files.push(name.clone());
            pending_writes.push((dir.join(name), measurements_csv(rows).into_bytes()));
        }

        for (id, result) in &qnmr {
            let stem = if qnmr.len() == 1 {
                job.stem.clone()
            } else {
                format!("{}_node{id}", job.stem)
            };
            let name = format!("{stem}_qnmr.csv");
            exported_files.push(name.clone());
            pending_writes.push((dir.join(name), nmr_io::export_qnmr_csv(result).into_bytes()));
        }
        let multi_exp = explorer_reports.len() > 1;
        for (node_id, report) in &explorer_reports {
            let name = if multi_exp {
                format!("{}_node{node_id}_peaks2d.csv", job.stem)
            } else {
                format!("{}_peaks2d.csv", job.stem)
            };
            exported_files.push(name.clone());
            pending_writes.push((dir.join(name), report.to_csv().into_bytes()));
        }
    }

    let mut peaks: Vec<PeakNodeSummary> = eval
        .outputs
        .iter()
        .filter_map(|(&id, out)| match out {
            NodeOutput::Peaks(p) => Some(PeakNodeSummary {
                node_id: id.0,
                count: p.peaks.len(),
                peaks_ppm: p.peaks.iter().map(|pk| pk.ppm).collect(),
            }),
            _ => None,
        })
        .collect();
    peaks.sort_by_key(|p| p.node_id);

    let mut metrics: Vec<MetricsNodeSummary> = eval
        .outputs
        .iter()
        .filter_map(|(&id, out)| match out {
            NodeOutput::Metrics(m) => {
                let label = match doc.nodes.get(&id).map(|n| &n.value) {
                    Some(nmr_workflow::NmrNode::CompareMetrics { label }) => label.clone(),
                    _ => format!("node #{}", id.0),
                };
                Some(MetricsNodeSummary {
                    node_id: id.0,
                    label,
                    metrics: m.clone(),
                })
            }
            _ => None,
        })
        .collect();
    metrics.sort_by_key(|m| m.node_id);

    let explorers_2d = explorer_reports
        .into_iter()
        .map(|(node_id, report)| Explorer2DSummary {
            node_id,
            peak_count: report.peaks.len(),
            total_candidates: report.total_candidates,
            threshold: report.threshold,
        })
        .collect();

    SampleReport {
        sample: job.stem.clone(),
        source: job.source_label.clone(),
        status: "ok",
        errors: Vec::new(),
        exported_files,
        peaks,
        metrics,
        integrals,
        qnmr,
        explorers_2d,
    }
}

fn combined_integrals_csv(samples: &[SampleReport]) -> Option<String> {
    let mut out = String::new();
    for sample in samples {
        for (&node_id, rows) in &sample.integrals {
            let table = measurements_csv(rows);
            let mut lines = table.lines();
            let Some(header) = lines.next() else {
                continue;
            };
            if out.is_empty() {
                let _ = writeln!(out, "sample,source,node_id,{header}");
            }
            let escaped_source = sample.source.replace('"', "\"\"");
            for line in lines {
                let _ = writeln!(
                    out,
                    "{},\"{escaped_source}\",{node_id},{line}",
                    sample.sample
                );
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

fn combined_qnmr_csv(samples: &[SampleReport]) -> Option<String> {
    let mut out = String::new();
    for sample in samples {
        for (id, r) in &sample.qnmr {
            if out.is_empty() {
                out.push_str("sample,node_id,molar_ratio,purity_percent,purity_u_percent,concentration_mm,concentration_u_mm,region_rsd_percent,warnings\n");
            }
            let value = |v: Option<f64>| v.map(|x| x.to_string()).unwrap_or_default();
            let codes: BTreeSet<_> = r.warnings.iter().map(|w| w.code.as_str()).collect();
            let _ = writeln!(
                out,
                "{},{id},{},{},{},{},{},{},{}",
                sample.sample,
                r.molar_ratio,
                value(r.purity_percent),
                value(r.purity_uncertainty_percent),
                value(r.concentration_mm),
                value(r.concentration_uncertainty_mm),
                value(r.budget.as_ref().and_then(|b| b.region_rsd_percent)),
                codes.into_iter().collect::<Vec<_>>().join(" | ")
            );
        }
    }
    (!out.is_empty()).then_some(out)
}

fn print_text_summary(summary: &RunSummary, out_dir: Option<&Path>) {
    println!(
        "Workflow: {} | {}/{} succeeded{}",
        summary.workflow,
        summary.succeeded,
        summary.total,
        if summary.failed > 0 {
            format!(" ({} failed)", summary.failed)
        } else {
            String::new()
        }
    );
    for s in &summary.samples {
        if s.status == "ok" {
            let peak_total: usize = s.peaks.iter().map(|p| p.count).sum();
            let int_total: usize = s.integrals.values().map(Vec::len).sum();
            println!(
                "  [ok] {} ({}) | peaks={peak_total} | integrals={int_total} | metrics={}",
                s.sample,
                s.source,
                s.metrics.len()
            );
            for (id, res) in &s.qnmr {
                println!(
                    "    qNMR #{id} | molar ratio {:.6} | {} warnings",
                    res.molar_ratio,
                    res.warnings.len()
                );
                for warning in &res.warnings {
                    println!("    [{}] {}", warning.code, warning.message);
                }
            }
        } else {
            println!(
                "  [error] {} ({}): {}",
                s.sample,
                s.source,
                s.errors.join("; ")
            );
        }
    }
    if let Some(dir) = out_dir {
        println!("Outputs written to {}", dir.display());
    }
}

impl Run {
    pub(crate) fn run(self) -> DynResult<()> {
        let bytes = fs::read(&self.workflow)
            .map_err(|e| format!("Failed to read workflow {}: {e}", self.workflow.display()))?;
        let doc = WorkflowDocument::from_json_bytes(&bytes)
            .map_err(|e| format!("Invalid workflow {}: {e}", self.workflow.display()))?;

        let expected = collect_expected_sources(&doc);
        let (fixed_binds, jobs) = plan_jobs(
            &self.workflow,
            &self.inputs,
            &self.bindings,
            self.source_key.as_deref(),
            &expected,
        )?;

        if let Some(dir) = &self.out_dir
            && dir.exists()
            && !dir.is_dir()
        {
            return Err(format!("--out-dir is not a directory: {}", dir.display()).into());
        }

        let mut base_1d = BTreeMap::new();
        let mut base_2d = BTreeMap::new();
        for (key, path) in &fixed_binds {
            insert_dataset_for_key(key, path, expected[key], &mut base_1d, &mut base_2d)?;
        }

        let mut pending_writes: Vec<(PathBuf, Vec<u8>)> = Vec::new();
        let mut reports = Vec::with_capacity(jobs.len());
        for job in &jobs {
            let report = execute_sample(
                &doc,
                job,
                &expected,
                &base_1d,
                &base_2d,
                self.out_dir.as_deref(),
                self.format,
                &mut pending_writes,
            );
            let failed = report.status != "ok";
            if failed && !self.continue_on_error {
                return Err(format!("{}: {}", report.source, report.errors.join("; ")).into());
            }
            reports.push(report);
        }

        let succeeded = reports.iter().filter(|r| r.status == "ok").count();
        let failed = reports.len() - succeeded;
        let summary = RunSummary {
            workflow: self.workflow.display().to_string(),
            total: reports.len(),
            succeeded,
            failed,
            samples: reports,
        };

        if let Some(dir) = &self.out_dir {
            fs::create_dir_all(dir)?;
            let summary_json = serde_json::to_vec_pretty(&summary)?;
            pending_writes.push((dir.join("summary.json"), summary_json));
            if let Some(csv) = combined_integrals_csv(&summary.samples) {
                pending_writes.push((dir.join("integrals_summary.csv"), csv.into_bytes()));
            }
            if let Some(csv) = combined_qnmr_csv(&summary.samples) {
                pending_writes.push((dir.join("qnmr_summary.csv"), csv.into_bytes()));
            }
            let all_inputs: Vec<&PathBuf> = std::iter::once(&self.workflow)
                .chain(self.inputs.iter())
                .chain(fixed_binds.values())
                .collect();
            crate::output::validate(all_inputs, pending_writes.iter().map(|(p, _)| p))?;
            for (path, data) in pending_writes {
                fs::write(path, data)?;
            }
        }

        if self.json {
            println!("{}", serde_json::to_string_pretty(&summary)?);
        } else {
            print_text_summary(&summary, self.out_dir.as_deref());
        }

        if failed > 0 {
            return Err(format!("{failed} of {} workflow run(s) failed.", summary.total).into());
        }
        Ok(())
    }
}
