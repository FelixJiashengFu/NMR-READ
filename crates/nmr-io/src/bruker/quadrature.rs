use crate::bruker::params::parse_bruker_usize;
use crate::bruker::{Params, bruker_malformed};
use crate::error::Result;
use crate::virtual_fs::VirtualTree;
use nmr_core::QuadratureMode;

fn parse_f1_coef_str(raw: &str) -> Option<[f64; 8]> {
    let vals: Vec<f64> = raw
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<f64>().ok())
        .collect::<Option<Vec<_>>>()?;
    if vals.len() == 8 && vals.iter().all(|v| v.is_finite()) {
        let mut out = [0.0; 8];
        out.copy_from_slice(&vals);
        Some(out)
    } else {
        None
    }
}

pub(super) fn parse_bruker_quadrature(
    acqus: &Params,
    acqu2s: Option<&Params>,
    procs: Option<&Params>,
    proc2s: Option<&Params>,
) -> (QuadratureMode, Option<[f64; 8]>) {
    let mut mode = acqu2s
        .and_then(|a2| a2.get("FnMODE"))
        .and_then(|s| s.parse::<i32>().ok())
        .map(QuadratureMode::from_bruker_fnmode)
        .unwrap_or(QuadratureMode::Undefined);
    if mode == QuadratureMode::Undefined
        && let Some(mc2) = proc2s
            .and_then(|p2| p2.get("MC2"))
            .and_then(|s| s.parse::<i32>().ok())
    {
        mode = QuadratureMode::from_bruker_mc2(mc2);
    }
    let f1_coef = [acqu2s, Some(acqus), proc2s, procs]
        .into_iter()
        .flatten()
        .find_map(|m| m.get("F1COEF").or_else(|| m.get("f1coef")))
        .and_then(|s| parse_f1_coef_str(s));
    if mode == QuadratureMode::Undefined
        && let Some(c) = f1_coef
    {
        mode = QuadratureMode::Custom(c);
    }
    (mode, f1_coef)
}

/// Parse a Bruker `nuslist` file (handling `#` comments, blank lines, and 0-based vs legacy 1-based auto-detection).
pub fn parse_bruker_nuslist(
    bytes: &[u8],
    full_points_hint: Option<usize>,
) -> Result<(Vec<usize>, usize)> {
    let text = String::from_utf8_lossy(bytes);
    let mut raw = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let idx = line
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<usize>().ok())
            .ok_or_else(|| bruker_malformed(format!("Invalid nuslist index '{line}'")))?;
        raw.push(idx);
    }
    if raw.is_empty() {
        return Err(bruker_malformed(
            "nuslist contains no sample indices".into(),
        ));
    }
    let min_idx = raw.iter().copied().min().unwrap_or(0);
    let max_idx = raw.iter().copied().max().unwrap_or(0);
    let has_zero = min_idx == 0;
    let is_one_based = min_idx == 1 && !has_zero && full_points_hint.is_none_or(|n| max_idx == n);
    if is_one_based {
        for v in &mut raw {
            *v -= 1;
        }
    }
    let final_max = raw.iter().copied().max().unwrap_or(0);
    let full_points = full_points_hint.unwrap_or(final_max + 1).max(final_max + 1);
    Ok((raw, full_points))
}

pub(super) fn parse_bruker_nus(
    tree: &VirtualTree,
    acqus: &Params,
    acqu2s: Option<&Params>,
    quad_mode: QuadratureMode,
) -> Result<(Option<Vec<usize>>, Option<usize>)> {
    let fn_type = acqus
        .get("FnTYPE")
        .or_else(|| acqu2s.and_then(|a2| a2.get("FnTYPE")))
        .and_then(|s| s.parse::<i32>().ok());
    let list_bytes = tree.get("nuslist");
    let is_nus = fn_type == Some(2) || (fn_type.is_none() && list_bytes.is_some());
    if !is_nus {
        return Ok((None, None));
    }

    let nus_td = acqu2s
        .and_then(|a2| parse_bruker_usize(a2, "NusTD"))
        .or_else(|| parse_bruker_usize(acqus, "NusTD"))
        .filter(|&n| n > 0);
    let nus_points = acqu2s
        .and_then(|a2| parse_bruker_usize(a2, "NusPOINTS"))
        .or_else(|| parse_bruker_usize(acqus, "NusPOINTS"))
        .filter(|&n| n > 0);

    let paired_hint = quad_mode.is_hypercomplex_paired() || quad_mode == QuadratureMode::Undefined;
    let Some(bytes) = list_bytes else {
        let full = nus_td
            .map(|td| if paired_hint && td >= 2 { td / 2 } else { td })
            .or(nus_points);
        return Ok((None, full));
    };

    // Peek raw max/min to disambiguate whether NusTD counts hypercomplex rows (2*N) or complex points (N).
    let (probe_sched, _) = parse_bruker_nuslist(bytes, None)?;
    let probe_max = probe_sched.iter().copied().max().unwrap_or(0);
    let hint = nus_td.map(|td| {
        if paired_hint && td >= 2 {
            let half = td / 2;
            if probe_max < half { half } else { td }
        } else {
            td
        }
    });
    let (schedule, full_points) = parse_bruker_nuslist(bytes, hint)?;
    let full_points = full_points.max(nus_points.unwrap_or(0));
    Ok((Some(schedule), Some(full_points)))
}
