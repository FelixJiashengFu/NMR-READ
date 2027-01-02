use crate::binread::Endian;
use crate::bruker::Params;
use nmr_core::{AxisMeta, parse_solvent_id};
use std::collections::BTreeMap;

/// Parse Bruker JCAMP-DX style parameter files (`acqus`, `acqu2s`, `procs`, `proc2s`).
pub fn parse_bruker_params(bytes: &[u8]) -> BTreeMap<String, String> {
    let text = String::from_utf8_lossy(bytes);
    let mut map = BTreeMap::new();
    let mut current_key: Option<String> = None;
    let mut current_val = String::new();
    let mut in_array = false;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.starts_with("$$") || line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("##") {
            if let Some(prev) = current_key.take() {
                map.insert(prev, clean_bruker_value(&current_val));
                current_val.clear();
            }
            in_array = false;

            if rest.eq_ignore_ascii_case("END=") {
                break;
            }
            if let Some((k_part, v_part)) = rest.split_once('=') {
                let key = k_part.trim().trim_start_matches('$').to_string();
                let val = v_part.trim();
                if val.starts_with('(') && val.contains("..") {
                    // Array header e.g. "(0..31)" -> values follow on subsequent lines
                    current_key = Some(key);
                    in_array = true;
                } else if val.starts_with('<') && !val.ends_with('>') {
                    current_key = Some(key);
                    current_val.push_str(val);
                } else {
                    map.insert(key, clean_bruker_value(val));
                }
            }
        } else if let Some(ref _k) = current_key {
            if !current_val.is_empty() {
                current_val.push(' ');
            }
            current_val.push_str(line);
            if !in_array && line.ends_with('>') {
                let prev = current_key.take().unwrap();
                map.insert(prev, clean_bruker_value(&current_val));
                current_val.clear();
            }
        }
    }

    if let Some(prev) = current_key {
        map.insert(prev, clean_bruker_value(&current_val));
    }
    map
}

fn clean_bruker_value(v: &str) -> String {
    let s = v.trim();
    if s.starts_with('<') && s.ends_with('>') && s.len() >= 2 {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

pub(super) fn parse_bruker_usize(map: &BTreeMap<String, String>, key: &str) -> Option<usize> {
    map.get(key).and_then(|s| s.parse::<usize>().ok())
}

pub(super) fn parse_bruker_f64_array(params: &Params, key: &str) -> Vec<f64> {
    params
        .get(key)
        .map(|s| {
            s.split_whitespace()
                .filter_map(|tok| tok.parse::<f64>().ok())
                .collect()
        })
        .unwrap_or_default()
}

pub(super) fn parse_bruker_solvent(acqus: &Params, procs: Option<&Params>) -> Option<String> {
    let raw = acqus
        .get("SOLVENT")
        .or_else(|| procs.and_then(|p| p.get("SOLVENT")))?;
    let cleaned = raw.trim().trim_matches(|c| c == '<' || c == '>').trim();
    if cleaned.is_empty()
        || cleaned.eq_ignore_ascii_case("none")
        || cleaned.eq_ignore_ascii_case("off")
    {
        return None;
    }
    Some(
        parse_solvent_id(cleaned)
            .map(|id| id.display_name().to_string())
            .unwrap_or_else(|| cleaned.to_string()),
    )
}

/// `offset_ppm` is procs `OFFSET` verbatim: the ppm of the first processed
/// point. Consumers derive the remaining points with the physical bin
/// spacing `SW/N` (core `AxisMeta`), not `SW/(N-1)`.
pub(super) fn build_bruker_axis(
    acqu: &BTreeMap<String, String>,
    procs: Option<&BTreeMap<String, String>>,
) -> AxisMeta {
    let nucleus = procs
        .and_then(|p| p.get("AXNUC"))
        .filter(|s| !s.is_empty())
        .or_else(|| acqu.get("NUC1"))
        .cloned()
        .unwrap_or_else(|| "1H".to_string());
    let sf = procs
        .and_then(|p| p.get("SF"))
        .or_else(|| acqu.get("BF1"))
        .or_else(|| acqu.get("SFO1"))
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|&v| v > 0.0)
        .unwrap_or(500.0);
    let sw_hz = procs
        .and_then(|p| p.get("SW_p"))
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| acqu.get("SW_h").and_then(|s| s.parse::<f64>().ok()))
        .or_else(|| {
            acqu.get("SW")
                .and_then(|s| s.parse::<f64>().ok())
                .map(|ppm| ppm * sf)
        })
        .unwrap_or(6000.0);
    let offset_ppm = procs
        .and_then(|p| p.get("OFFSET"))
        .and_then(|s| s.parse::<f64>().ok());
    let carrier_ppm = acqu
        .get("O1")
        .and_then(|s| s.parse::<f64>().ok())
        .map(|o1_hz| o1_hz / sf)
        .or_else(|| {
            let n = parse_bruker_usize(procs?, "SI").filter(|&size| size > 0)?;
            Some(offset_ppm? - (n / 2) as f64 * sw_hz / (n as f64 * sf))
        })
        .unwrap_or(5.0);
    AxisMeta {
        nucleus,
        spectrometer_freq_mhz: sf,
        spectral_width_hz: sw_hz,
        offset_ppm,
        carrier_ppm,
    }
}

pub(super) fn bruker_endian(map: &BTreeMap<String, String>, key: &str) -> Endian {
    match map
        .get(key)
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(0)
    {
        1 => Endian::Big,
        _ => Endian::Little,
    }
}

pub(super) fn bruker_dtypa(map: &BTreeMap<String, String>, key: &str) -> i32 {
    map.get(key)
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(0)
}
