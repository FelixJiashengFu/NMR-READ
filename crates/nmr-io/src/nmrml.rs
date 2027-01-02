use crate::error::{NmrIoError, Result};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use nmr_core::{AcquisitionParams, AxisMeta, Domain, NmrFormat, Signal1D};
use num_complex::Complex64;
use quick_xml::Reader;
use quick_xml::events::Event;
use std::collections::BTreeMap;

/// Parse an open standard `nmrML` XML document containing `<fidData>` or `<spectrumDataArray>`.
pub fn load_nmrml_str(filename: &str, xml: &str) -> Result<Signal1D> {
    let scan = scan_nmrml_xml(xml)?;
    decode_nmrml_payload(scan, filename)
}

struct NmrMlScan {
    byte_format: String,
    encoded_text: String,
    is_frequency: bool,
    compressed: bool,
    sf_mhz: f64,
    sw_hz: f64,
    nucleus: String,
    num_scans: usize,
    group_delay: Option<f64>,
    vendor_params: BTreeMap<String, String>,
}

fn scan_nmrml_xml(xml: &str) -> Result<NmrMlScan> {
    let mut reader = Reader::from_str(xml);
    let mut buf = Vec::new();
    let mut in_fid_data = false;
    let mut in_spec_data = false;
    let mut byte_format = String::from("complex128");
    let mut encoded_text = String::new();
    let mut is_frequency = false;
    let mut compressed = false;

    let mut sf_mhz = 500.0_f64;
    let mut sw_hz = 6000.0_f64;
    let mut nucleus = String::from("1H");
    let mut num_scans = 1;
    let mut group_delay = None;
    let mut vendor_params = BTreeMap::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) | Ok(Event::Empty(e)) => {
                let qname = e.name();
                let tag = qname.as_ref();
                let local = tag.rsplit(':').next().unwrap_or(tag);
                if local == "fidData" || local == "spectrumDataArray" {
                    in_fid_data = local == "fidData";
                    in_spec_data = !in_fid_data;
                    is_frequency = in_spec_data;
                    encoded_text.clear();
                    compressed = false;
                    byte_format = "complex128".into();
                    for attr in e.attributes() {
                        let attr = attr.map_err(|e| NmrIoError::Xml(e.to_string()))?;
                        match attr.key.as_ref() {
                            "byteFormat" => byte_format = attr.value.to_string(),
                            "compressed" => {
                                compressed = match attr.value.as_ref().trim() {
                                    "true" | "1" => true,
                                    "false" | "0" => false,
                                    value => {
                                        return Err(malformed(format!(
                                            "Invalid compressed flag '{value}'"
                                        )));
                                    }
                                };
                            }
                            _ => {}
                        }
                    }
                } else if local == "effectiveExcitationFrequency" || local == "irradiationFrequency"
                {
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == "value"
                            && let Ok(v) = attr.value.parse::<f64>()
                        {
                            // Convert Hz -> MHz if large
                            sf_mhz = if v > 1e5 { v / 1e6 } else { v };
                            vendor_params.insert(local.to_string(), v.to_string());
                        }
                    }
                } else if local == "sweepWidth" {
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == "value"
                            && let Ok(v) = attr.value.parse::<f64>()
                        {
                            sw_hz = v;
                            vendor_params.insert("sweepWidth".to_string(), v.to_string());
                        }
                    }
                } else if local == "acquisitionParameterSet" {
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == "numberOfScans"
                            && let Ok(n) = attr.value.parse::<usize>()
                        {
                            num_scans = n;
                        }
                    }
                } else if local == "groupDelay" {
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == "value"
                            && let Ok(delay) = attr.value.parse::<f64>()
                            && delay.is_finite()
                            && delay >= 0.
                        {
                            group_delay = Some(delay);
                        }
                    }
                } else if local == "acquisitionNucleus" {
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == "name" {
                            nucleus = attr.value.to_string();
                        }
                    }
                }
            }
            Ok(Event::Text(t)) => {
                if in_fid_data || in_spec_data {
                    let s = t.into_inner();
                    encoded_text.push_str(s.trim());
                }
            }
            Ok(Event::End(e)) => {
                let qname = e.name();
                let tag = qname.as_ref();
                let local = tag.rsplit(':').next().unwrap_or(tag);
                if local == "fidData" || local == "spectrumDataArray" {
                    in_fid_data = false;
                    in_spec_data = false;
                    if !encoded_text.is_empty() {
                        break;
                    }
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => return Err(NmrIoError::Xml(e.to_string())),
            _ => {}
        }
        buf.clear();
    }

    if encoded_text.is_empty() {
        return Err(malformed(
            "No <fidData> or <spectrumDataArray> payload found",
        ));
    }

    Ok(NmrMlScan {
        byte_format,
        encoded_text,
        is_frequency,
        compressed,
        sf_mhz,
        sw_hz,
        nucleus,
        num_scans,
        group_delay,
        vendor_params,
    })
}

fn decode_nmrml_payload(scan: NmrMlScan, filename: &str) -> Result<Signal1D> {
    let clean_b64: String = scan
        .encoded_text
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    let raw = BASE64
        .decode(clean_b64)
        .map_err(|e| malformed(format!("Invalid base64 payload: {e}")))?;

    let raw = if scan.compressed {
        inflate_zlib(&raw)?
    } else {
        raw
    };
    let data = decode_samples(&raw, &scan.byte_format, !scan.is_frequency)?;

    let meta = AcquisitionParams {
        title: filename.to_string(),
        format: NmrFormat::NmrMl,
        axis: AxisMeta {
            nucleus: scan.nucleus,
            spectrometer_freq_mhz: scan.sf_mhz,
            spectral_width_hz: scan.sw_hz,
            offset_ppm: None,
            carrier_ppm: 5.0,
        },
        indirect_axis: None,
        group_delay: scan.group_delay,
        num_scans: scan.num_scans,
        vendor_params: scan.vendor_params,
        ..Default::default()
    };

    Ok(Signal1D::new(
        data,
        if scan.is_frequency {
            Domain::Frequency
        } else {
            Domain::Time
        },
        meta,
    ))
}

fn malformed(detail: impl Into<String>) -> NmrIoError {
    NmrIoError::Malformed {
        format: "nmrML",
        detail: detail.into(),
    }
}

fn inflate_zlib(bytes: &[u8]) -> Result<Vec<u8>> {
    use flate2::{Decompress, FlushDecompress, Status};

    // Same per-file budget as directory import; bound expansion before growing the vector.
    const LIMIT: usize = 256 * 1024 * 1024;
    let mut decoder = Decompress::new(true);
    let mut result = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        let before_in = decoder.total_in();
        let before_out = decoder.total_out();
        let status = decoder
            .decompress(
                &bytes[before_in as usize..],
                &mut chunk,
                FlushDecompress::None,
            )
            .map_err(|e| malformed(format!("Invalid zlib payload: {e}")))?;
        let written = (decoder.total_out() - before_out) as usize;
        if written > LIMIT - result.len() {
            return Err(malformed("Decompressed array exceeds 256 MiB"));
        }
        result.extend_from_slice(&chunk[..written]);
        if status == Status::StreamEnd {
            if decoder.total_in() != bytes.len() as u64 {
                return Err(malformed("Trailing bytes after zlib payload"));
            }
            return Ok(result);
        }
        if written == 0 && decoder.total_in() == before_in {
            return Err(malformed("Incomplete zlib payload"));
        }
    }
}

fn read_samples<const N: usize>(
    bytes: &[u8],
    decode: impl Fn([u8; N]) -> Complex64,
) -> Result<Vec<Complex64>> {
    let (samples, remainder) = bytes.as_chunks::<N>();
    if samples.is_empty() || !remainder.is_empty() {
        return Err(malformed(format!(
            "Array length {} does not contain a whole, nonempty sequence of {N}-byte samples",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(samples.len());
    for chunk in samples {
        let sample = decode(*chunk);
        if !sample.is_finite() {
            return Err(malformed("Non-finite sample value in binary payload"));
        }
        out.push(sample);
    }
    Ok(out)
}

fn decode_samples(raw: &[u8], format: &str, is_fid: bool) -> Result<Vec<Complex64>> {
    // nmrML BinaryDataArrayType uses little-endian scalar or interleaved complex samples.
    match format.trim().to_ascii_lowercase().as_str() {
        "float32" => read_samples(raw, |b| Complex64::from(f32::from_le_bytes(b) as f64)),
        "float64" => read_samples(raw, |b| Complex64::from(f64::from_le_bytes(b))),
        "integer32" => read_samples(raw, |b| Complex64::from(i32::from_le_bytes(b) as f64)),
        "integer64" => read_samples(raw, |b| Complex64::from(i64::from_le_bytes(b) as f64)),
        "complex64" => read_samples(raw, |b: [u8; 8]| {
            let (re, im) = b.split_at(4);
            Complex64::new(
                f32::from_le_bytes(re.try_into().unwrap()) as f64,
                f32::from_le_bytes(im.try_into().unwrap()) as f64,
            )
        }),
        "complex128" => read_samples(raw, |b: [u8; 16]| {
            let (re, im) = b.split_at(8);
            Complex64::new(
                f64::from_le_bytes(re.try_into().unwrap()),
                f64::from_le_bytes(im.try_into().unwrap()),
            )
        }),
        // Older Java FID exports (e.g. MTBLS1) used big-endian interleaved int32 pairs.
        "class java.lang.integer" if is_fid => read_samples(raw, |b: [u8; 8]| {
            let (re, im) = b.split_at(4);
            Complex64::new(
                i32::from_be_bytes(re.try_into().unwrap()) as f64,
                i32::from_be_bytes(im.try_into().unwrap()) as f64,
            )
        }),
        _ => Err(malformed(format!("Unsupported byteFormat '{format}'"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_and_complex_layouts_preserve_sign_and_point_count() {
        let values = [1.25f32, -2.5, 3.75, -4.0];
        let raw = values
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let real = decode_samples(&raw, "Float32", false).unwrap();
        let complex = decode_samples(&raw, "Complex64", true).unwrap();
        assert_eq!(real.len(), 4);
        assert_eq!(real[1], Complex64::new(-2.5, 0.0));
        assert_eq!(
            complex,
            [Complex64::new(1.25, -2.5), Complex64::new(3.75, -4.0)]
        );
        assert!(decode_samples(&raw[..9], "Complex64", true).is_err());
        assert!(decode_samples(&raw, "Unknown", true).is_err());
    }

    #[test]
    fn legacy_java_integer_fids_use_big_endian_pairs() {
        let raw = [12i32, -456]
            .into_iter()
            .flat_map(i32::to_be_bytes)
            .collect::<Vec<_>>();
        let signal = decode_samples(&raw, "class java.lang.Integer", true).unwrap();
        assert_eq!(signal, [Complex64::new(12., -456.)]);
    }

    #[test]
    fn zlib_compressed_spectrum_reaches_decoder() {
        use flate2::{Compression, write::ZlibEncoder};
        use std::io::Write;

        let mut writer = ZlibEncoder::new(Vec::new(), Compression::default());
        writer.write_all(&42.125f64.to_le_bytes()).unwrap();
        let compressed = writer.finish().unwrap();
        let xml = format!(
            r#"<nmrML><spectrumDataArray byteFormat="Float64" compressed="true">{}</spectrumDataArray></nmrML>"#,
            BASE64.encode(&compressed)
        );
        let signal = load_nmrml_str("spectrum.nmrML", &xml).unwrap();
        assert_eq!(signal.domain, Domain::Frequency);
        assert_eq!(signal.data, [Complex64::new(42.125, 0.)]);
        assert!(inflate_zlib(&compressed[..compressed.len() - 2]).is_err());
        assert!(inflate_zlib(b"invalid").is_err());
    }

    #[test]
    fn loads_nmrml_complex128_fid() {
        let mut raw = Vec::new();
        for (re, im) in [(1.0_f64, -2.0_f64), (3.0, 4.0)] {
            raw.extend_from_slice(&re.to_le_bytes());
            raw.extend_from_slice(&im.to_le_bytes());
        }
        let b64 = BASE64.encode(raw);
        let xml = format!(
            r#"<?xml version="1.0"?>
<nmrML>
  <acquisition>
    <acquisitionParameterSet numberOfScans="128">
      <groupDelay value="69.551"/>
      <DirectDimensionParameterSet>
        <acquisitionNucleus name="1H"/>
        <effectiveExcitationFrequency value="500.13"/>
        <sweepWidth value="6000.0"/>
      </DirectDimensionParameterSet>
    </acquisitionParameterSet>
    <fidData byteFormat="complex128">{b64}</fidData>
  </acquisition>
</nmrML>"#
        );
        let sig = load_nmrml_str("test.nmrML", &xml).unwrap();
        assert_eq!(sig.len(), 2);
        assert_eq!(sig.meta.num_scans, 128);
        assert_eq!(sig.meta.group_delay, Some(69.551));
        assert_eq!(sig.domain, Domain::Time);
        assert!((sig.meta.axis.spectrometer_freq_mhz - 500.13).abs() < 1e-6);
        assert!((sig.data[1].re - 3.0).abs() < 1e-9);
        assert!((sig.data[1].im - 4.0).abs() < 1e-9);
    }

    #[test]
    fn non_finite_binary_samples_are_rejected() {
        for bad_f32 in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let f32_raw: Vec<u8> = [1.0f32, bad_f32]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            assert!(decode_samples(&f32_raw, "float32", false).is_err());
            assert!(decode_samples(&f32_raw, "complex64", true).is_err());
        }
        for bad_f64 in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let f64_raw: Vec<u8> = [1.0f64, bad_f64]
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect();
            assert!(decode_samples(&f64_raw, "float64", false).is_err());
            assert!(decode_samples(&f64_raw, "complex128", true).is_err());
        }
    }
}
