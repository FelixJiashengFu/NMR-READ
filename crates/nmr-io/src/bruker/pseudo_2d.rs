use crate::bruker::params::parse_bruker_f64_array;
use crate::bruker::{Params, bruker_malformed};
use crate::error::Result;
use crate::virtual_fs::VirtualTree;
use nmr_core::{DosySequence, Nucleus, Pseudo2DAxis, Pseudo2DAxisKind};
use std::f64::consts::PI;

fn shape_factor_from_name(name: &str) -> Option<f64> {
    let up = name
        .trim()
        .trim_matches(|c| c == '<' || c == '>')
        .to_ascii_uppercase();
    if up.is_empty() {
        None
    } else if up.contains("SMSQ") {
        Some(0.9)
    } else if up.contains("SINE") {
        Some(2.0 / PI)
    } else if up.contains("RECT") {
        Some(1.0)
    } else {
        None
    }
}

pub(super) fn parse_bruker_shape_factor(acqus: &Params) -> f64 {
    for key in ["GPNAM6", "GPNAM1", "GPNAM0"] {
        if let Some(val) = acqus.get(key)
            && let Some(sigma) = shape_factor_from_name(val)
        {
            return sigma;
        }
    }
    if let Some(arr) = acqus.get("GPNAM") {
        for tok in arr.split_whitespace() {
            if let Some(sigma) = shape_factor_from_name(tok) {
                return sigma;
            }
        }
    }
    1.0
}

fn split_number_and_unit(token: &str) -> Option<(f64, &str)> {
    let s = token.trim();
    if s.is_empty() {
        return None;
    }
    // Find end of numeric prefix (handles signs, decimals, and scientific notation e.g. 1e-3).
    let bytes = s.as_bytes();
    let mut idx = 0;
    let mut seen_digit = false;
    let mut seen_dot = false;
    let mut seen_exp = false;
    while idx < bytes.len() {
        let b = bytes[idx];
        if b.is_ascii_digit() {
            seen_digit = true;
            idx += 1;
        } else if (b == b'+' || b == b'-') && idx == 0 {
            idx += 1;
        } else if b == b'.' && !seen_dot && !seen_exp {
            seen_dot = true;
            idx += 1;
        } else if (b == b'e' || b == b'E') && seen_digit && !seen_exp {
            let next = bytes.get(idx + 1).copied();
            let valid_exp = match next {
                Some(c) if c.is_ascii_digit() => true,
                Some(b'+' | b'-') => bytes.get(idx + 2).is_some_and(u8::is_ascii_digit),
                _ => false,
            };
            if valid_exp {
                seen_exp = true;
                idx += 1;
                if matches!(bytes.get(idx), Some(b'+' | b'-')) {
                    idx += 1;
                }
            } else {
                break;
            }
        } else {
            break;
        }
    }
    if !seen_digit {
        return None;
    }
    let val = s[..idx].parse::<f64>().ok()?;
    Some((val, s[idx..].trim()))
}

/// Parse a Bruker variable-delay list (`vdlist`) into delays in seconds.
/// Supports `s`, `ms`, `m` (milliseconds), `us`, `u` (microseconds), and `ns` suffixes.
pub fn parse_bruker_vdlist(bytes: &[u8]) -> Result<Vec<f64>> {
    let text = String::from_utf8_lossy(bytes);
    let mut default_scale = 1.0_f64;
    let mut values = Vec::new();
    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if let Some(comment) = trimmed.strip_prefix('#') {
            for tok in comment.split_whitespace() {
                match tok.trim_matches(|c| matches!(c, '(' | ')' | '[' | ']' | ':' | ',')) {
                    "ms" | "msec" => default_scale = 1e-3,
                    "us" | "usec" | "µs" => default_scale = 1e-6,
                    "s" | "sec" => default_scale = 1.0,
                    _ => {}
                }
            }
            continue;
        }
        let line = trimmed.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let (val, unit) = split_number_and_unit(line)
            .ok_or_else(|| bruker_malformed(format!("Invalid vdlist entry '{line}'")))?;
        let scale = match unit.to_ascii_lowercase().as_str() {
            "" => default_scale,
            "s" | "sec" => 1.0,
            "ms" | "m" | "msec" => 1e-3,
            "us" | "u" | "µs" | "µ" | "usec" => 1e-6,
            "ns" => 1e-9,
            other => {
                return Err(bruker_malformed(format!(
                    "Unsupported vdlist unit '{other}' in '{line}'"
                )));
            }
        };
        let seconds = val * scale;
        if !seconds.is_finite() {
            return Err(bruker_malformed(format!(
                "Non-finite delay in vdlist entry '{line}'"
            )));
        }
        values.push(seconds);
    }
    if values.is_empty() {
        return Err(bruker_malformed("vdlist contains no delay values".into()));
    }
    Ok(values)
}

/// Parse a Bruker variable-counter list (`vclist`). When `acqus` provides `D[20] > 0`,
/// converts counts into CPMG echo times `n_k * (2 * D[20] + P[2]*1e-6)` (`DelayS`);
/// otherwise returns raw loop counts (`LoopCount`).
pub fn parse_bruker_vclist(bytes: &[u8], acqus: &Params) -> Result<Pseudo2DAxis> {
    let text = String::from_utf8_lossy(bytes);
    let mut counts = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let count = line
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u64>().ok())
            .ok_or_else(|| bruker_malformed(format!("Invalid vclist entry '{line}'")))?;
        counts.push(count as f64);
    }
    if counts.is_empty() {
        return Err(bruker_malformed("vclist contains no counter values".into()));
    }
    let d_arr = parse_bruker_f64_array(acqus, "D");
    let p_arr = parse_bruker_f64_array(acqus, "P");
    let d20 = d_arr.get(20).copied().filter(|v| v.is_finite() && *v > 0.0);
    let p2_s = p_arr
        .get(2)
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|us| us * 1e-6)
        .unwrap_or(0.0);
    if let Some(d20_val) = d20 {
        let echo_s = 2.0 * d20_val + p2_s;
        let times = counts.into_iter().map(|n| n * echo_s).collect();
        Ok(Pseudo2DAxis::new(Pseudo2DAxisKind::DelayS, times))
    } else {
        Ok(Pseudo2DAxis::new(Pseudo2DAxisKind::LoopCount, counts))
    }
}

/// Parse a Bruker diffusion gradient list (`difflist`) into T/m with DOSY pulse timing metadata.
/// Default unit is `G/cm` (`* 0.01 T/m`); also supports `T/m`, `mT/m`, and `%` (of `0.535 T/m`).
pub fn parse_bruker_difflist(bytes: &[u8], acqus: &Params) -> Result<Pseudo2DAxis> {
    const DEFAULT_GMAX_T_M: f64 = 0.535;
    let text = String::from_utf8_lossy(bytes);
    let mut default_scale = 0.01_f64; // G/cm -> T/m
    let mut values = Vec::new();
    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if let Some(comment) = trimmed.strip_prefix('#') {
            let lower = comment.to_ascii_lowercase();
            if lower.contains("mt/m") {
                default_scale = 1e-3;
            } else if lower.contains("t/m") {
                default_scale = 1.0;
            } else if lower.contains("g/cm") {
                default_scale = 0.01;
            } else if lower.contains('%') {
                default_scale = DEFAULT_GMAX_T_M / 100.0;
            }
            continue;
        }
        let line = trimmed.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let (val, unit) = split_number_and_unit(line)
            .ok_or_else(|| bruker_malformed(format!("Invalid difflist entry '{line}'")))?;
        let scale = match unit.to_ascii_lowercase().as_str() {
            "" => default_scale,
            "g/cm" | "gauss/cm" => 0.01,
            "t/m" => 1.0,
            "mt/m" => 1e-3,
            "%" => DEFAULT_GMAX_T_M / 100.0,
            other => {
                return Err(bruker_malformed(format!(
                    "Unsupported difflist unit '{other}' in '{line}'"
                )));
            }
        };
        let g_tm = val * scale;
        if !g_tm.is_finite() {
            return Err(bruker_malformed(format!(
                "Non-finite gradient in difflist entry '{line}'"
            )));
        }
        values.push(g_tm);
    }
    if values.is_empty() {
        return Err(bruker_malformed(
            "difflist contains no gradient values".into(),
        ));
    }

    let d_arr = parse_bruker_f64_array(acqus, "D");
    let p_arr = parse_bruker_f64_array(acqus, "P");
    let pulprog = acqus
        .get("PULPROG")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let dosy_seq = if pulprog.contains("dstebpgp") || pulprog.contains("dste") {
        DosySequence::Dstebpgp3s
    } else if pulprog.contains("ledbpgp") || pulprog.contains("bpgp") || pulprog.contains("bipolar")
    {
        DosySequence::BipolarLed
    } else {
        DosySequence::Monopolar
    };
    let p30_s = p_arr
        .get(30)
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|us| us * 1e-6);
    let little_delta_s = p30_s.map(|p30| match dosy_seq {
        DosySequence::Monopolar => p30,
        DosySequence::BipolarLed | DosySequence::Dstebpgp3s => 2.0 * p30,
    });
    let big_delta_s = d_arr.get(20).copied().filter(|v| v.is_finite() && *v > 0.0);
    let d16 = d_arr
        .get(16)
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0);
    let p1_s = p_arr
        .get(1)
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|us| us * 1e-6);
    let tau_s = match (d16, p1_s) {
        (Some(d), Some(p)) => Some(d + 2.0 * p),
        (Some(d), None) => Some(d),
        (None, Some(p)) => Some(2.0 * p),
        (None, None) => None,
    };
    let gamma_rad_s_t = acqus
        .get("NUC1")
        .and_then(|n| Nucleus::parse(n).gyromagnetic_ratio());
    let mut axis = Pseudo2DAxis::new(Pseudo2DAxisKind::GradientTm, values);
    axis.little_delta_s = little_delta_s;
    axis.big_delta_s = big_delta_s;
    axis.tau_s = tau_s;
    axis.gradient_shape_factor = parse_bruker_shape_factor(acqus);
    axis.gamma_rad_s_t = gamma_rad_s_t;
    axis.dosy_sequence = Some(dosy_seq);
    Ok(axis)
}

pub(super) fn parse_bruker_pseudo_2d(
    tree: &VirtualTree,
    acqus: &Params,
) -> Result<Option<Pseudo2DAxis>> {
    if let Some(bytes) = tree.get("difflist") {
        return parse_bruker_difflist(bytes, acqus).map(Some);
    }
    if let Some(bytes) = tree.get("vdlist") {
        let vals = parse_bruker_vdlist(bytes)?;
        return Ok(Some(Pseudo2DAxis::new(Pseudo2DAxisKind::DelayS, vals)));
    }
    if let Some(bytes) = tree.get("vclist") {
        return parse_bruker_vclist(bytes, acqus).map(Some);
    }
    Ok(None)
}
