use crate::error::{NmrIoError, Result};
use nmr_core::{AcquisitionParams, AxisMeta, Domain, NmrFormat, Signal1D};
use num_complex::Complex64;
use std::collections::BTreeMap;

/// Parse a JCAMP-DX (`.dx` / `.jdx`) text buffer, supporting AFFN numbers,
/// ASDF compressed encoding (SQZ, DIF, DUP), and multi-page `NTUPLES` (e.g. Real + Imaginary).
pub fn load_jcamp_str(filename: &str, text: &str) -> Result<Signal1D> {
    let scan = scan_jcamp_pages(text)?;
    let domain_info = validate_jcamp_domain(&scan.headers)?;
    let mut data = select_jcamp_complex_data(&scan.pages, &scan.headers)?;

    let sf = scan
        .headers
        .get(".OBSERVE FREQUENCY")
        .or_else(|| scan.headers.get("$BF1"))
        .or_else(|| scan.headers.get("$SF"))
        .and_then(|s| parse_first_f64(s))
        .filter(|&v| v > 0.0)
        .unwrap_or(500.0);

    let (sw_hz, offset_ppm, carrier_ppm) =
        calibrate_jcamp_axis(&domain_info, &scan, sf, &mut data)?;

    let title = scan
        .headers
        .get("TITLE")
        .cloned()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| filename.to_string());
    let nucleus = scan
        .headers
        .get(".OBSERVE NUCLEUS")
        .map(|s| s.trim_start_matches('^').to_string())
        .unwrap_or_else(|| "1H".to_string());

    let meta = AcquisitionParams {
        title,
        format: NmrFormat::JcampDx,
        axis: AxisMeta {
            nucleus,
            spectrometer_freq_mhz: sf,
            spectral_width_hz: sw_hz,
            offset_ppm,
            carrier_ppm,
        },
        indirect_axis: None,
        group_delay: None,
        num_scans: 1,
        vendor_params: scan.headers,
        ..Default::default()
    };

    Ok(Signal1D::new(data, domain_info.domain, meta))
}

struct JcampScan {
    headers: BTreeMap<String, String>,
    pages: Vec<(String, Vec<f64>)>,
    page_firstx: Option<f64>,
    page_lastx: Option<f64>,
    page_deltax: Option<f64>,
}

struct JcampDomainInfo {
    domain: Domain,
    is_hz: bool,
    seconds_per_unit: Option<f64>,
    x_units: String,
}

fn scan_jcamp_pages(text: &str) -> Result<JcampScan> {
    let mut headers = BTreeMap::<String, String>::new();
    let mut pages: Vec<(String, Vec<f64>)> = Vec::new();
    let mut current_page_symbol = String::from("Y");
    let mut current_y: Vec<f64> = Vec::new();
    let mut in_xydata = false;
    let mut current_pairs = false;
    let mut page_yfactor: Option<f64> = None;
    let mut page_firstx: Option<f64> = None;
    let mut page_lastx: Option<f64> = None;
    let mut page_deltax: Option<f64> = None;

    for raw_line in text.lines() {
        let line = raw_line.split("$$").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("##") {
            if in_xydata && !current_y.is_empty() {
                let yf = page_yfactor
                    .or_else(|| headers.get("YFACTOR").and_then(|s| parse_first_f64(s)))
                    .unwrap_or(1.0);
                let scaled: Vec<f64> = current_y.iter().map(|v| v * yf).collect();
                pages.push((current_page_symbol.clone(), scaled));
                current_y.clear();
            }
            in_xydata = false;

            if rest.eq_ignore_ascii_case("END=") {
                break;
            }

            if let Some((k_raw, v_raw)) = rest.split_once('=') {
                let key = k_raw.trim().to_ascii_uppercase();
                let val = v_raw.trim();
                if key == "XYDATA" || key == "DATA TABLE" {
                    // A DATA TABLE that is not XYDATA (e.g. a PEAK TABLE) holds
                    // peak positions, not the spectrum; never append it as points.
                    if key == "DATA TABLE" && !val.to_ascii_uppercase().contains("XYDATA") {
                        continue;
                    }
                    in_xydata = true;
                    current_pairs = val.to_ascii_uppercase().contains("XY..XY");
                    continue;
                }
                if key == "PAGE" {
                    // e.g. ##PAGE= N=1 or ##PAGE= SYMBOL= R
                    if let Some(idx) = val.to_ascii_uppercase().find("SYMBOL=") {
                        current_page_symbol = val[idx + 7..]
                            .split(',')
                            .next()
                            .unwrap_or("Y")
                            .trim()
                            .to_string();
                    } else if let Some(idx) = val.to_ascii_uppercase().find("N=") {
                        current_page_symbol = format!("PAGE_{}", val[idx + 2..].trim());
                    }
                    continue;
                }
                match key.as_str() {
                    "YFACTOR" => page_yfactor = parse_first_f64(val),
                    "FIRSTX" => page_firstx = parse_first_f64(val),
                    "LASTX" => page_lastx = parse_first_f64(val),
                    "DELTAX" => page_deltax = parse_first_f64(val),
                    _ => {}
                }
                headers.entry(key).or_insert_with(|| val.to_string());
            }
        } else if in_xydata {
            let mut decoded = if current_pairs {
                parse_xy_pairs_line(line)?
            } else {
                parse_asdf_xy_line(line)?
            };
            current_y.append(&mut decoded);
        }
    }

    if !current_y.is_empty() {
        let yf = page_yfactor
            .or_else(|| headers.get("YFACTOR").and_then(|s| parse_first_f64(s)))
            .unwrap_or(1.0);
        let scaled: Vec<f64> = current_y.iter().map(|v| v * yf).collect();
        pages.push((current_page_symbol, scaled));
    }

    if pages.is_empty() {
        return Err(malformed(
            "No XYDATA or DATA TABLE samples found".to_string(),
        ));
    }

    Ok(JcampScan {
        headers,
        pages,
        page_firstx,
        page_lastx,
        page_deltax,
    })
}

fn validate_jcamp_domain(headers: &BTreeMap<String, String>) -> Result<JcampDomainInfo> {
    let data_type = headers
        .get("DATA TYPE")
        .map(|s| s.to_ascii_uppercase())
        .unwrap_or_default();
    let x_units = headers
        .get("XUNITS")
        .map(|s| s.trim().to_ascii_uppercase())
        .unwrap_or_default();
    if data_type.contains("INFRARED")
        || [
            "CM-1",
            "CM^-1",
            "WAVENUMBER",
            "NANOMETER",
            "NANOMETRE",
            "MICROMETER",
        ]
        .iter()
        .any(|u| x_units.contains(u))
    {
        return Err(malformed(format!(
            "Unsupported non-NMR XUNITS '{x_units}' or DATA TYPE '{data_type}'"
        )));
    }
    let is_hz = x_units.contains("HZ") || x_units.contains("HERTZ");
    let seconds_per_unit = match x_units.as_str() {
        "S" | "SEC" | "SECOND" | "SECONDS" => Some(1.0),
        "MS" | "MSEC" | "MILLISECOND" | "MILLISECONDS" => Some(1e-3),
        "US" | "µS" | "μS" | "USEC" | "MICROSECOND" | "MICROSECONDS" => Some(1e-6),
        _ => None,
    };
    let domain = if data_type.contains("FID") || seconds_per_unit.is_some() {
        Domain::Time
    } else {
        Domain::Frequency
    };
    Ok(JcampDomainInfo {
        domain,
        is_hz,
        seconds_per_unit,
        x_units,
    })
}

fn select_jcamp_complex_data(
    pages: &[(String, Vec<f64>)],
    headers: &BTreeMap<String, String>,
) -> Result<Vec<Complex64>> {
    // Select Real/Imaginary pages by SYMBOL when labelled; two unlabelled
    // sequential pages are Real then Imaginary by position (legacy files).
    let norm_sym = |s: &str| s.trim().trim_start_matches('^').to_ascii_uppercase();
    let is_real_sym = |s: &str| matches!(norm_sym(s).as_str(), "R" | "REAL");
    let is_imag_sym = |s: &str| matches!(norm_sym(s).as_str(), "I" | "IMAG" | "IMAGINARY");
    let (re_idx, im_idx) = if pages.len() == 1 {
        (0usize, None)
    } else if pages.len() == 2 {
        if is_imag_sym(&pages[0].0) && is_real_sym(&pages[1].0) {
            (1usize, Some(0usize))
        } else {
            (0usize, Some(1usize))
        }
    } else {
        let reals: Vec<usize> = pages
            .iter()
            .enumerate()
            .filter(|(_, p)| is_real_sym(&p.0))
            .map(|(i, _)| i)
            .collect();
        let imags: Vec<usize> = pages
            .iter()
            .enumerate()
            .filter(|(_, p)| is_imag_sym(&p.0))
            .map(|(i, _)| i)
            .collect();
        if reals.len() == 1 && imags.len() == 1 {
            (reals[0], Some(imags[0]))
        } else {
            return Err(malformed(format!(
                "Expected at most one Real and one Imaginary page, found {} pages ({})",
                pages.len(),
                pages
                    .iter()
                    .map(|p| p.0.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
    };
    let n = pages[re_idx].1.len();
    if let Some(ii) = im_idx
        && pages[ii].1.len() != n
    {
        return Err(malformed(format!(
            "Real page has {n} points but Imaginary page has {} points; refusing to pad or truncate",
            pages[ii].1.len()
        )));
    }
    if let Some(np) = headers
        .get("NPOINTS")
        .and_then(|s| parse_first_f64(s))
        .filter(|v| *v > 0.0)
    {
        let np = np as usize;
        if np != n && np != n * pages.len() {
            return Err(malformed(format!(
                "NPOINTS={np} does not match decoded point count {n} per page"
            )));
        }
    }
    let data = match im_idx {
        Some(ii) => (0..n)
            .map(|i| Complex64::new(pages[re_idx].1[i], pages[ii].1[i]))
            .collect(),
        None => pages[re_idx]
            .1
            .iter()
            .map(|&r| Complex64::new(r, 0.0))
            .collect(),
    };
    Ok(data)
}

fn calibrate_jcamp_axis(
    domain_info: &JcampDomainInfo,
    scan: &JcampScan,
    sf: f64,
    data: &mut [Complex64],
) -> Result<(f64, Option<f64>, f64)> {
    let n = data.len();
    let first_hdr = scan
        .page_firstx
        .or_else(|| scan.headers.get("FIRSTX").and_then(|s| parse_first_f64(s)));
    let last_hdr = scan
        .page_lastx
        .or_else(|| scan.headers.get("LASTX").and_then(|s| parse_first_f64(s)));
    let delta_hdr = scan
        .page_deltax
        .or_else(|| scan.headers.get("DELTAX").and_then(|s| parse_first_f64(s)));
    if domain_info.domain == Domain::Time
        && delta_hdr.is_none()
        && (first_hdr.is_none() || last_hdr.is_none())
    {
        return Err(malformed(
            "Time-domain JCAMP-DX without FIRSTX/LASTX or DELTAX cannot give a dwell time"
                .to_string(),
        ));
    }
    let (first_x, last_x) = match (first_hdr, last_hdr, delta_hdr) {
        (Some(f), Some(l), _) => (f, l),
        (Some(f), None, Some(d)) if n > 1 => (f, f + d * (n - 1) as f64),
        (None, Some(l), Some(d)) if n > 1 => (l - d * (n - 1) as f64, l),
        (Some(f), None, None) => (f, 0.0),
        (None, Some(l), None) => (10.0, l),
        (None, None, Some(d)) => (0.0, if n > 1 { d * (n - 1) as f64 } else { 0.0 }),
        (None, None, None) => (10.0, 0.0),
        (f, l, _) => (f.unwrap_or(10.0), l.unwrap_or(0.0)),
    };

    if domain_info.domain == Domain::Frequency {
        // FIRSTX/LASTX are the first and last *sampled* coordinates, so the
        // sampled span covers N-1 of the N physical bins: SW = span * N/(N-1).
        // Explicit OFFSET is that first sampled coordinate; the carrier is
        // derived coherently so carrier + floor(N/2)*SWppm/N reproduces it.
        if first_x < last_x {
            data.reverse();
        }
        let span = (first_x - last_x).abs();
        let step = if n > 1 {
            span / (n - 1) as f64
        } else {
            delta_hdr.map(f64::abs).filter(|v| *v > 0.0).unwrap_or(1.0)
        };
        let sw_hz = step * n as f64 * if domain_info.is_hz { 1.0 } else { sf };
        if !sw_hz.is_finite() || sw_hz <= 0.0 {
            return Err(malformed("Invalid frequency axis width".into()));
        }
        let sw_ppm = sw_hz / sf;
        let left = if domain_info.is_hz {
            first_x.max(last_x) / sf
        } else {
            first_x.max(last_x)
        };
        let carrier = left - (n / 2) as f64 * sw_ppm / n.max(1) as f64;
        Ok((sw_hz, Some(left), carrier))
    } else {
        let unit_scale = domain_info
            .seconds_per_unit
            .or(domain_info.x_units.is_empty().then_some(1.0))
            .ok_or_else(|| {
                malformed(format!(
                    "Unsupported FID time unit '{}'",
                    domain_info.x_units
                ))
            })?;
        let dt = if n > 1 {
            (last_x - first_x) / (n - 1) as f64
        } else {
            delta_hdr.unwrap_or(1.0)
        } * unit_scale;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(malformed("Expected a positive dwell time".into()));
        }
        Ok((1.0 / dt, None, 5.0))
    }
}

/// Decode one JCAMP-DX `(X++(Y..Y))` line supporting AFFN numbers and ASDF SQZ/DIF/DUP compression.
///
/// Reference encoding rules per IUPAC JCAMP-DX specification:
/// - Leading number on the line is the X coordinate (ignored because Y values are uniformly spaced).
/// - SQZ: `@`=`+0`, `A..I`=`+1..+9`, `a..i`=`-1..-9`
/// - DIF: `%`=`+0`, `J..R`=`+1..+9`, `j..r`=`-1..-9`
/// - DUP: `S..Z`=`1..8`, `s`=`9` (multi-digit counts e.g. `s0` = 90)
fn parse_first_f64(s: &str) -> Option<f64> {
    s.split(|c: char| c == ',' || c.is_ascii_whitespace())
        .find(|t| !t.is_empty())
        .and_then(|t| t.parse::<f64>().ok())
}

fn malformed(detail: String) -> NmrIoError {
    NmrIoError::Malformed {
        format: "JCAMP-DX",
        detail,
    }
}

/// Consume one AFFN number token starting at `i` (sign, digits, optional
/// fraction and exponent). Stops before a following sign, separator or ASDF
/// pseudo-digit, so packed forms such as `10-20` or `10.0A00` stay intact.
fn consume_affn_number(chars: &[char], i: &mut usize) -> Result<f64> {
    let start = *i;
    if *i < chars.len() && matches!(chars[*i], '+' | '-') {
        *i += 1;
    }
    let mut seen_digit = false;
    let mut seen_dot = false;
    while *i < chars.len() {
        let c = chars[*i];
        if c.is_ascii_digit() {
            seen_digit = true;
            *i += 1;
        } else if c == '.' && !seen_dot {
            seen_dot = true;
            *i += 1;
        } else {
            break;
        }
    }
    if !seen_digit {
        return Err(malformed(format!(
            "Invalid AFFN number near '{}'",
            chars[start..].iter().collect::<String>()
        )));
    }
    // Exponent only when e/E is followed by a digit or a signed digit;
    // otherwise the letter belongs to ASDF (e.g. SQZ 'E').
    if *i < chars.len() && matches!(chars[*i], 'e' | 'E') {
        let mut j = *i + 1;
        if j < chars.len() && matches!(chars[j], '+' | '-') {
            j += 1;
        }
        if j < chars.len() && chars[j].is_ascii_digit() {
            *i = j;
            while *i < chars.len() && chars[*i].is_ascii_digit() {
                *i += 1;
            }
        }
    }
    let tok: String = chars[start..*i].iter().collect();
    tok.parse::<f64>()
        .map_err(|_| malformed(format!("Invalid AFFN number '{tok}'")))
}

fn is_affn_separator(c: char) -> bool {
    c.is_ascii_whitespace() || matches!(c, ',' | ';' | '/')
}

/// Scan a whole string for AFFN numbers, erroring on any other character
/// instead of silently dropping tokens (which would shift every later point).
fn scan_affn_numbers(text: &str) -> Result<Vec<f64>> {
    let chars: Vec<char> = text.chars().collect();
    let mut vals = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if is_affn_separator(c) {
            i += 1;
        } else if c.is_ascii_digit() || matches!(c, '+' | '-' | '.') {
            vals.push(consume_affn_number(&chars, &mut i)?);
        } else {
            return Err(malformed(format!(
                "Unexpected character '{c}' in JCAMP-DX data line"
            )));
        }
    }
    Ok(vals)
}

/// Decode one `(XY..XY)` line: alternating X and Y AFFN values.
fn parse_xy_pairs_line(line: &str) -> Result<Vec<f64>> {
    let nums = scan_affn_numbers(line)?;
    if nums.len() < 2 || nums.len() % 2 != 0 {
        return Err(malformed(format!(
            "(XY..XY) line must contain complete X/Y pairs, found {} numbers",
            nums.len()
        )));
    }
    Ok(nums.into_iter().skip(1).step_by(2).collect())
}

fn parse_asdf_xy_line(line: &str) -> Result<Vec<f64>> {
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0usize;
    while i < chars.len() && chars[i].is_ascii_whitespace() {
        i += 1;
    }
    // Skip exactly one leading X token when the line starts with a number.
    if i < chars.len()
        && (chars[i].is_ascii_digit()
            || chars[i] == '.'
            || (matches!(chars[i], '+' | '-')
                && i + 1 < chars.len()
                && (chars[i + 1].is_ascii_digit() || chars[i + 1] == '.')))
    {
        consume_affn_number(&chars, &mut i)?;
    }

    let rest: String = chars[i..].iter().collect();
    if !rest.bytes().any(is_asdf_pseudo_digit) {
        return scan_affn_numbers(&rest);
    }

    // ASDF decoder over the remaining characters.
    let mut y_vals: Vec<f64> = Vec::new();
    let mut last_dif: Option<i64> = None;
    let mut last_val: f64 = 0.0;

    while i < chars.len() {
        let ch = chars[i];
        if is_affn_separator(ch) {
            i += 1;
            continue;
        }
        if let Some(dup_first) = dup_digit(ch) {
            if y_vals.is_empty() {
                return Err(malformed(
                    "ASDF DUP repeat before any data value".to_string(),
                ));
            }
            let mut count_str = dup_first.to_string();
            i += 1;
            while i < chars.len() && chars[i].is_ascii_digit() {
                count_str.push(chars[i]);
                i += 1;
            }
            let count: usize = count_str
                .parse()
                .map_err(|_| malformed(format!("Invalid ASDF DUP count '{count_str}'")))?;
            let repeat = count.saturating_sub(1);
            for _ in 0..repeat {
                if let Some(d) = last_dif {
                    last_val += d as f64;
                }
                y_vals.push(last_val);
            }
            continue;
        }

        if let Some((is_dif, first_digit)) = sqz_or_dif_digit(ch) {
            i += 1;
            let mut num_str = first_digit;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                num_str.push(chars[i]);
                i += 1;
            }
            let parsed: f64 = num_str
                .parse()
                .map_err(|_| malformed(format!("Invalid ASDF token '{num_str}'")))?;
            if is_dif {
                let d = parsed.round() as i64;
                last_val += d as f64;
                last_dif = Some(d);
            } else {
                last_val = parsed;
                last_dif = None;
            }
            y_vals.push(last_val);
            continue;
        }

        if ch.is_ascii_digit() || matches!(ch, '+' | '-' | '.') {
            let parsed = consume_affn_number(&chars, &mut i)?;
            last_val = parsed;
            last_dif = None;
            y_vals.push(last_val);
            continue;
        }

        return Err(malformed(format!(
            "Unexpected character '{ch}' in ASDF data line"
        )));
    }

    Ok(y_vals)
}

fn is_asdf_pseudo_digit(b: u8) -> bool {
    matches!(b, b'@' | b'%' | b'A'..=b'Z' | b'a'..=b'i' | b'j'..=b'r' | b's')
}

fn sqz_or_dif_digit(c: char) -> Option<(bool, String)> {
    match c {
        '@' => Some((false, "0".into())),
        'A'..='I' => Some((false, ((c as u8 - b'A') + 1).to_string())),
        'a'..='i' => Some((false, format!("-{}", (c as u8 - b'a') + 1))),
        '%' => Some((true, "0".into())),
        'J'..='R' => Some((true, ((c as u8 - b'J') + 1).to_string())),
        'j'..='r' => Some((true, format!("-{}", (c as u8 - b'j') + 1))),
        _ => None,
    }
}

fn dup_digit(c: char) -> Option<u8> {
    match c {
        'S'..='Z' => Some((c as u8 - b'S') + 1),
        's' => Some(9),
        _ => None,
    }
}

/// Export a [`Signal1D`] to a standard AFFN JCAMP-DX string (supports Real + Imaginary `NTUPLES`).
pub fn write_jcamp_dx(sig: &Signal1D) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let n = sig.len();
    let (data_type, x_units, first_x, last_x) = match sig.domain {
        // FIRSTX/LASTX must be the first and last *sampled* coordinates, not
        // the SW-wide axis edges (one bin beyond the last sample).
        Domain::Frequency => (
            "NMR SPECTRUM",
            "PPM",
            sig.meta.axis.index_to_ppm(0, n),
            sig.meta.axis.index_to_ppm(n.saturating_sub(1), n),
        ),
        Domain::Time => (
            "NMR FID",
            "SECONDS",
            0.0,
            sig.meta.axis.index_to_time_s(n.saturating_sub(1)),
        ),
    };
    let delta_x = if n > 1 {
        (last_x - first_x) / (n - 1) as f64
    } else {
        0.0
    };

    let _ = writeln!(out, "##TITLE= {}", sig.meta.title);
    let _ = writeln!(out, "##JCAMP-DX= 5.00");
    let _ = writeln!(out, "##DATA TYPE= {data_type}");
    let _ = writeln!(out, "##XUNITS= {x_units}");
    let _ = writeln!(out, "##DATA CLASS= NTUPLES");
    let _ = writeln!(out, "##.OBSERVE NUCLEUS= ^{}", sig.meta.axis.nucleus);
    let _ = writeln!(
        out,
        "##.OBSERVE FREQUENCY= {:.6}",
        sig.meta.axis.spectrometer_freq_mhz
    );
    let _ = writeln!(out, "##NTUPLES= {data_type}");
    let _ = writeln!(out, "##VAR_NAME=  X, REAL, IMAG");
    let _ = writeln!(out, "##SYMBOL=    X, R, I");
    let _ = writeln!(out, "##VAR_DIM=   {n}, {n}, {n}");
    let _ = writeln!(
        out,
        "##UNITS=     {x_units}, ARBITRARY UNITS, ARBITRARY UNITS"
    );
    let _ = writeln!(out, "##FIRST=     {first_x:.10e}, 0, 0");
    let _ = writeln!(out, "##LAST=      {last_x:.10e}, 0, 0");
    let _ = writeln!(out, "##XFACTOR=   1.0");
    let _ = writeln!(out, "##YFACTOR=   1.0");
    let _ = writeln!(out, "##FIRSTX=    {first_x:.10e}");
    let _ = writeln!(out, "##LASTX=     {last_x:.10e}");
    let _ = writeln!(out, "##NPOINTS=   {n}");

    for (page_idx, sym, getter) in [
        (
            1,
            "R",
            Box::new(|c: Complex64| c.re) as Box<dyn Fn(Complex64) -> f64>,
        ),
        (
            2,
            "I",
            Box::new(|c: Complex64| c.im) as Box<dyn Fn(Complex64) -> f64>,
        ),
    ] {
        let _ = writeln!(out, "##PAGE= N={page_idx} SYMBOL={sym}");
        let _ = writeln!(out, "##DATA TABLE= (X++(Y..Y)), XYDATA");
        for chunk_start in (0..n).step_by(8) {
            let x = first_x + chunk_start as f64 * delta_x;
            let _ = write!(out, "{x:.10e}");
            for &c in &sig.data[chunk_start..(chunk_start + 8).min(n)] {
                let _ = write!(out, " {:.10e}", getter(c));
            }
            out.push('\n');
        }
    }
    let _ = writeln!(out, "##END NTUPLES= {data_type}");
    let _ = writeln!(out, "##END=");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_asdf_sqz_dif_dup_and_ntuples() {
        // First line: X=10.0, Y=100 (@=0 -> A00 = +100), then DIF J0 (+10 -> 110), DUP T (repeat 2 -> 120), SQZ b0 (-20)
        let dx = "\
##TITLE= Test ASDF
##JCAMP-DX= 5.00
##DATA TYPE= NMR SPECTRUM
##XUNITS= PPM
##.OBSERVE FREQUENCY= 400.0
##FIRSTX= 10.0
##LASTX= 2.0
##YFACTOR= 0.5
##PAGE= N=1 SYMBOL=R
##XYDATA= (X++(Y..Y))
10.0 A00J0Tb0
##PAGE= N=2 SYMBOL=I
##XYDATA= (X++(Y..Y))
10.0 10.0 20.0 30.0 40.0
##END=
";
        let sig = load_jcamp_str("test.jdx", dx).unwrap();
        assert_eq!(sig.len(), 4);
        assert_eq!(sig.domain, Domain::Frequency);
        assert!((sig.data[0].re - 50.0).abs() < 1e-9); // 100 * 0.5
        assert!((sig.data[1].re - 55.0).abs() < 1e-9); // 110 * 0.5
        assert!((sig.data[2].re - 60.0).abs() < 1e-9); // 120 * 0.5
        assert!((sig.data[3].re + 10.0).abs() < 1e-9); // -20 * 0.5
        assert!((sig.data[1].im - 10.0).abs() < 1e-9); // 20 * 0.5
    }

    fn minimal_dx(xydata_form: &str, data_lines: &str, extra_headers: &str) -> String {
        format!(
            "##TITLE= T\n##JCAMP-DX= 5.00\n##DATA TYPE= NMR SPECTRUM\n##XUNITS= PPM\n\
             ##.OBSERVE FREQUENCY= 400.0\n##FIRSTX= 10.0\n##LASTX= 0.0\n{extra_headers}\
             ##XYDATA= {xydata_form}\n{data_lines}\n##END=\n"
        )
    }

    #[test]
    fn jcamp_mismatched_page_lengths_are_an_error_not_padded() {
        let dx = "##TITLE= T\n##DATA TYPE= NMR SPECTRUM\n##XUNITS= PPM\n##FIRSTX= 10.0\n##LASTX= 0.0\n\
                  ##PAGE= N=1 SYMBOL=R\n##XYDATA= (X++(Y..Y))\n10.0 1.0 2.0 3.0\n\
                  ##PAGE= N=2 SYMBOL=I\n##XYDATA= (X++(Y..Y))\n10.0 1.0 2.0\n##END=\n";
        assert!(load_jcamp_str("t.jdx", dx).is_err());
    }

    #[test]
    fn jcamp_garbage_affn_token_is_an_error_not_dropped() {
        // Dropping "bogus" would shift every later point by one.
        let dx = minimal_dx("(X++(Y..Y))", "10.0 1.0 bogus 3.0", "");
        assert!(load_jcamp_str("t.jdx", &dx).is_err());
    }

    #[test]
    fn jcamp_xy_pairs_form_keeps_only_y_values() {
        let dx = minimal_dx("(XY..XY)", "10.0 100.0 9.0 110.0 8.0 120.0", "");
        let sig = load_jcamp_str("t.jdx", &dx).unwrap();
        assert_eq!(sig.len(), 3);
        assert!((sig.data[1].re - 110.0).abs() < 1e-9);
    }

    #[test]
    fn jcamp_packed_affn_signs_are_separators() {
        let dx = minimal_dx("(X++(Y..Y))", "10.0 100-20+30", "");
        let sig = load_jcamp_str("t.jdx", &dx).unwrap();
        assert_eq!(sig.len(), 3);
        assert!((sig.data[1].re + 20.0).abs() < 1e-9);
        assert!((sig.data[2].re - 30.0).abs() < 1e-9);
    }

    #[test]
    fn jcamp_hertz_units_are_not_read_as_ppm() {
        let dx = "##TITLE= T\n##DATA TYPE= NMR SPECTRUM\n##XUNITS= HERTZ\n\
                  ##.OBSERVE FREQUENCY= 500.0\n##FIRSTX= 1000.0\n##LASTX= -1000.0\n\
                  ##XYDATA= (X++(Y..Y))\n1000 1.0 2.0\n##END=\n";
        let sig = load_jcamp_str("t.jdx", dx).unwrap();
        // Sampled span 2000 Hz over N-1=1 intervals; SW = span * N/(N-1).
        assert!((sig.meta.axis.spectral_width_hz - 4000.0).abs() < 1e-6);
        assert!((sig.meta.axis.offset_ppm.unwrap() - 2.0).abs() < 1e-9);
    }

    #[test]
    fn jcamp_ppm_width_is_span_times_n_over_n_minus_1() {
        // 5 samples from 10 to 0 ppm (either direction): sampled span 10 ppm,
        // bin spacing 2.5 ppm, physical SW = 12.5 ppm = 5000 Hz at 400 MHz.
        for (first, last) in [(10.0, 0.0), (0.0, 10.0)] {
            let dx = format!(
                "##TITLE= T\n##DATA TYPE= NMR SPECTRUM\n##XUNITS= PPM\n\
                 ##.OBSERVE FREQUENCY= 400.0\n##FIRSTX= {first}\n##LASTX= {last}\n\
                 ##XYDATA= (X++(Y..Y))\n{first} 1.0 2.0 3.0 4.0 5.0\n##END=\n"
            );
            let sig = load_jcamp_str("t.jdx", &dx).unwrap();
            assert_eq!(sig.data[0].re, if first < last { 5.0 } else { 1.0 });
            assert!(
                (sig.meta.axis.spectral_width_hz - 5000.0).abs() < 1e-6,
                "{first}->{last}"
            );
            assert!((sig.meta.axis.offset_ppm.unwrap() - 10.0).abs() < 1e-9);
            // Coherent carrier: 10 - floor(5/2) * 12.5/5 = 5.0.
            assert!((sig.meta.axis.carrier_ppm - 5.0).abs() < 1e-9);
        }
    }

    #[test]
    fn jcamp_deltax_supplies_missing_lastx() {
        let dx = "##TITLE= T\n##DATA TYPE= NMR SPECTRUM\n##XUNITS= PPM\n\
                  ##.OBSERVE FREQUENCY= 400.0\n##FIRSTX= 10.0\n##DELTAX= -2.5\n\
                  ##XYDATA= (X++(Y..Y))\n10.0 1.0 2.0 3.0 4.0 5.0\n##END=\n";
        let sig = load_jcamp_str("t.jdx", dx).unwrap();
        // Span is 4 steps * 2.5 ppm = 10 ppm sampled; SW = 10 * 5/4 = 12.5 ppm at 400 MHz.
        assert!((sig.meta.axis.spectral_width_hz - 5000.0).abs() < 1e-6);
    }

    #[test]
    fn jcamp_npoints_mismatch_is_an_error() {
        let dx = minimal_dx("(X++(Y..Y))", "10.0 1.0 2.0", "##NPOINTS= 5\n");
        assert!(load_jcamp_str("t.jdx", &dx).is_err());
    }

    #[test]
    fn jcamp_peak_table_is_not_appended_as_points() {
        let dx = "##TITLE= T\n##DATA TYPE= NMR SPECTRUM\n##XUNITS= PPM\n##FIRSTX= 10.0\n##LASTX= 0.0\n\
                  ##XYDATA= (X++(Y..Y))\n10.0 1.0 2.0 3.0\n\
                  ##DATA TABLE= (XY..XY), PEAK TABLE\n5.0 999.0 4.0 888.0\n##END=\n";
        let sig = load_jcamp_str("t.jdx", dx).unwrap();
        assert_eq!(sig.len(), 3);
    }

    #[test]
    fn jcamp_asdf_dup_before_any_value_is_an_error() {
        let dx = minimal_dx("(X++(Y..Y))", "10.0 T", "");
        assert!(load_jcamp_str("t.jdx", &dx).is_err());
    }

    #[test]
    fn roundtrip_jcamp_time_domain_dwell_and_axis() {
        let mut meta = AcquisitionParams {
            title: "FID".into(),
            ..Default::default()
        };
        meta.axis.spectral_width_hz = 4000.0; // dwell 250 us
        meta.axis.spectrometer_freq_mhz = 400.0;
        let sig = Signal1D::new(
            vec![
                Complex64::new(1.0, 2.0),
                Complex64::new(3.0, 4.0),
                Complex64::new(5.0, 6.0),
            ],
            Domain::Time,
            meta,
        );
        let text = write_jcamp_dx(&sig);
        assert!(text.contains("##XUNITS= SECONDS"));
        let loaded = load_jcamp_str("fid.jdx", &text).unwrap();
        assert_eq!(loaded.domain, Domain::Time);
        assert!((loaded.meta.axis.spectral_width_hz - 4000.0).abs() < 1e-6);
        assert!((loaded.data[2].im - 6.0).abs() < 1e-9);
    }

    #[test]
    fn roundtrip_jcamp_frequency_axis_endpoints() {
        let mut meta = AcquisitionParams {
            title: "Spec".into(),
            ..Default::default()
        };
        meta.axis.spectrometer_freq_mhz = 600.0;
        meta.axis.spectral_width_hz = 7200.0; // 12 ppm
        meta.axis.offset_ppm = Some(11.25);
        meta.axis.carrier_ppm = 5.25;
        let sig = Signal1D::new(
            vec![Complex64::new(1e-7, -2.5), Complex64::new(3.0, 4.0)],
            Domain::Frequency,
            meta,
        );
        let text = write_jcamp_dx(&sig);
        // FIRSTX/LASTX are actual sample coordinates via index_to_ppm.
        let first = sig.meta.axis.index_to_ppm(0, 2);
        let last = sig.meta.axis.index_to_ppm(1, 2);
        assert!(
            text.contains(&format!("##FIRSTX=    {first:.10e}")),
            "{text}"
        );
        assert!(
            text.contains(&format!("##LASTX=     {last:.10e}")),
            "{text}"
        );
        let loaded = load_jcamp_str("spec.jdx", &text).unwrap();
        assert!((loaded.meta.axis.offset_ppm.unwrap() - 11.25).abs() < 1e-9);
        // SW recovered as sampled span * N/(N-1), not the span itself.
        assert!((loaded.meta.axis.spectral_width_hz - 7200.0).abs() < 1e-6);
        assert!((loaded.data[0].re - 1e-7).abs() < 1e-12);
    }

    #[test]
    fn roundtrip_jcamp_dx() {
        let meta = AcquisitionParams {
            title: "Roundtrip".into(),
            ..Default::default()
        };
        let sig = Signal1D::new(
            vec![Complex64::new(1.5, -0.5), Complex64::new(2.25, 0.75)],
            Domain::Frequency,
            meta,
        );
        let text = write_jcamp_dx(&sig);
        let loaded = load_jcamp_str("out.jdx", &text).unwrap();
        assert_eq!(loaded.len(), 2);
        assert!((loaded.data[0].re - 1.5).abs() < 1e-6);
        assert!((loaded.data[1].im - 0.75).abs() < 1e-6);
    }
}
