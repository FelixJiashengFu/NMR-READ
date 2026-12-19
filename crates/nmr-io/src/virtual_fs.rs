use crate::error::{NmrIoError, Result};
use crate::{bruker, jcamp, jeol, nmrml, pipe, sparky, spinsolve, varian};
use nmr_core::{Signal1D, Signal2D};
use std::collections::BTreeMap;
use std::io::Read;

pub(crate) const MAX_ZIP_ENTRY_BYTES: u64 = 512 * 1024 * 1024;
pub(crate) const MAX_ZIP_TOTAL_BYTES: u64 = 512 * 1024 * 1024;
pub(crate) const MAX_ZIP_ENTRIES: usize = 4_096;
pub(crate) const MAX_ZIP_DEPTH: usize = 4;
const MAX_ZIP_INITIAL_ALLOC_BYTES: u64 = 1024 * 1024;

/// Unified loaded NMR dataset (either 1D or 2D).
#[derive(Debug, Clone)]
pub enum LoadedDataset {
    D1(Signal1D),
    D2(Signal2D),
}

impl LoadedDataset {
    pub fn title(&self) -> &str {
        match self {
            LoadedDataset::D1(s) => &s.meta.title,
            LoadedDataset::D2(s) => &s.meta.title,
        }
    }

    pub fn into_1d(self) -> Result<Signal1D> {
        match self {
            LoadedDataset::D1(s) => Ok(s),
            LoadedDataset::D2(_) => Err(NmrIoError::Malformed {
                format: "Dataset",
                detail: "Expected 1D dataset, got 2D".to_string(),
            }),
        }
    }
}

/// Platform-independent in-memory directory tree (normalized `/` paths, lowercase lookup helper).
#[derive(Debug, Clone, Default)]
pub struct VirtualTree {
    pub root_name: String,
    pub files: BTreeMap<String, Vec<u8>>,
}

impl VirtualTree {
    pub fn new(root_name: impl Into<String>) -> Self {
        Self {
            root_name: root_name.into(),
            files: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, rel_path: impl AsRef<str>, bytes: Vec<u8>) {
        let norm = normalize_rel_path(rel_path.as_ref());
        if !norm.is_empty() {
            self.files.insert(norm, bytes);
        }
    }

    /// Find a file by exact relative path or common nested prefix (strips leading single wrapper folder in ZIPs).
    pub fn get(&self, rel: &str) -> Option<&[u8]> {
        let norm = normalize_rel_path(rel);
        if let Some(b) = self.files.get(&norm) {
            return Some(b.as_slice());
        }
        // Fallback: match `<wrapper>/<norm>` if user zipped a top-level folder
        let suffix = format!("/{norm}");
        self.files
            .iter()
            .find(|(k, _)| {
                k.eq_ignore_ascii_case(&norm)
                    || k.to_ascii_lowercase()
                        .ends_with(&suffix.to_ascii_lowercase())
            })
            .map(|(_, v)| v.as_slice())
    }

    pub fn contains(&self, rel: &str) -> bool {
        self.get(rel).is_some()
    }

    /// Unpack a ZIP archive into a [`VirtualTree`] entirely in memory.
    pub fn from_zip_bytes(name: impl Into<String>, zip_bytes: &[u8]) -> Result<Self> {
        let mut remaining_bytes = MAX_ZIP_TOTAL_BYTES;
        Self::from_zip_bytes_with_budget(name, zip_bytes, &mut remaining_bytes)
    }

    pub(crate) fn from_zip_bytes_with_budget(
        name: impl Into<String>,
        zip_bytes: &[u8],
        remaining_bytes: &mut u64,
    ) -> Result<Self> {
        let reader = std::io::Cursor::new(zip_bytes);
        let mut archive = zip::ZipArchive::new(reader)?;
        if archive.len() > MAX_ZIP_ENTRIES {
            return Err(NmrIoError::Malformed {
                format: "ZIP archive",
                detail: format!(
                    "Archive contains {} entries, over the {MAX_ZIP_ENTRIES}-entry limit",
                    archive.len()
                ),
            });
        }
        let mut tree = Self::new(name);
        for i in 0..archive.len() {
            let file = archive.by_index(i)?;
            if file.is_dir() {
                continue;
            }
            let raw_name = file.name()?.to_string();
            // Skip macOS AppleDouble / metadata noise
            if raw_name.contains("__MACOSX")
                || raw_name
                    .rsplit('/')
                    .next()
                    .is_some_and(|f| f.starts_with("._"))
            {
                continue;
            }
            let declared_size = file.size();
            if declared_size > MAX_ZIP_ENTRY_BYTES {
                return Err(NmrIoError::Malformed {
                    format: "ZIP archive",
                    detail: format!(
                        "Entry '{raw_name}' declares {declared_size} bytes, over the {MAX_ZIP_ENTRY_BYTES}-byte in-memory limit; refusing to load a partial entry"
                    ),
                });
            }
            if declared_size > *remaining_bytes {
                return Err(NmrIoError::Malformed {
                    format: "ZIP archive",
                    detail: format!(
                        "Entry '{raw_name}' declares {declared_size} bytes, exceeding the remaining {}-byte cumulative archive budget",
                        *remaining_bytes
                    ),
                });
            }
            let norm = normalize_rel_path(&raw_name);
            if !norm.is_empty() && tree.files.contains_key(&norm) {
                return Err(NmrIoError::Malformed {
                    format: "ZIP archive",
                    detail: format!(
                        "Duplicate entry '{raw_name}'; refusing to silently keep only one copy"
                    ),
                });
            }
            let entry_limit = MAX_ZIP_ENTRY_BYTES.min(*remaining_bytes);
            let initial_cap = declared_size
                .min(entry_limit)
                .min(MAX_ZIP_INITIAL_ALLOC_BYTES) as usize;
            let mut buf = Vec::with_capacity(initial_cap);
            file.take(entry_limit.saturating_add(1))
                .read_to_end(&mut buf)
                .map_err(|e| {
                    if e.kind() == std::io::ErrorKind::InvalidData {
                        NmrIoError::Malformed {
                            format: "ZIP archive",
                            detail: format!("Entry '{raw_name}' failed decompression: {e}"),
                        }
                    } else {
                        NmrIoError::Io(e)
                    }
                })?;
            if buf.len() as u64 > entry_limit {
                return Err(NmrIoError::Malformed {
                    format: "ZIP archive",
                    detail: format!(
                        "Entry '{raw_name}' decompressed past the {entry_limit}-byte limit (remaining cumulative budget: {} bytes)",
                        *remaining_bytes
                    ),
                });
            }
            *remaining_bytes -= buf.len() as u64;
            tree.insert(&raw_name, buf);
        }
        Ok(tree)
    }
}

/// Deterministically pick the single data file from a tree that matched no
/// vendor directory profile: metadata noise is skipped, known NMR data
/// names/magic outrank other files, ties break by sorted path (BTreeMap
/// order). Falls back to the first non-noise entry to preserve legacy
/// behaviour for unrecognised single files.
fn pick_single_file(tree: &VirtualTree) -> Option<(&String, &Vec<u8>)> {
    fn is_noise(path: &str) -> bool {
        path.contains("__MACOSX")
            || path
                .rsplit('/')
                .next()
                .is_some_and(|f| f.starts_with("._") || f.eq_ignore_ascii_case("Thumbs.db"))
    }
    fn score(name: &str, bytes: &[u8]) -> i32 {
        let lower = name.to_ascii_lowercase();
        let mut s = 0;
        for ext in [
            ".jdx", ".dx", ".ft1", ".ft2", ".ft3", ".fid", ".ser", ".ucsf", ".jdf", ".nmrml",
            ".csv", ".tsv",
        ] {
            if lower.ends_with(ext) {
                s = s.max(2);
            }
        }
        if bytes.starts_with(b"PK\x03\x04")
            || (bytes.len() >= 8
                && (&bytes[0..8] == b"JEOL.NMR"
                    || &bytes[0..8] == b"RMN.LOEJ"
                    || &bytes[0..8] == b"UCSF NMR"))
            || pipe::looks_like_nmrpipe(bytes)
        {
            s = s.max(3);
        } else {
            let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]);
            if head.contains("##XYDATA") || head.contains("<nmrML") {
                s = s.max(3);
            }
        }
        s
    }
    let mut best: Option<(&String, &Vec<u8>, i32)> = None;
    for (name, bytes) in tree.files.iter() {
        if is_noise(name) {
            continue;
        }
        let s = score(name, bytes);
        if best.as_ref().is_none_or(|(_, _, bs)| s > *bs) {
            best = Some((name, bytes, s));
        }
    }
    // No non-noise entry: keep legacy first-entry behaviour.
    best.map(|(n, b, _)| (n, b))
        .or_else(|| tree.files.iter().next())
}

fn normalize_rel_path(p: &str) -> String {
    p.replace('\\', "/")
        .trim_start_matches("./")
        .trim_matches('/')
        .to_string()
}

/// Automatically detect format and load from a [`VirtualTree`].
pub fn load_from_virtual_tree(tree: &VirtualTree) -> Result<LoadedDataset> {
    let mut remaining_bytes = MAX_ZIP_TOTAL_BYTES;
    load_from_virtual_tree_with_limits(tree, 0, &mut remaining_bytes)
}

pub(crate) fn load_from_virtual_tree_with_limits(
    tree: &VirtualTree,
    depth: usize,
    remaining_bytes: &mut u64,
) -> Result<LoadedDataset> {
    // 1. Bruker TopSpin directory
    if tree.contains("acqus")
        || tree.contains("pdata/1/procs")
        || tree.contains("1r")
        || tree.contains("2rr")
    {
        return bruker::load_bruker_tree(tree);
    }
    // 2. Varian / Agilent directory
    if tree.contains("procpar") && tree.contains("fid") {
        return varian::load_varian_tree(tree);
    }
    // 3. Magritek Spinsolve directory
    if tree.contains("acqu.par")
        || tree.contains("data.1d")
        || tree.contains("spectrum.1d")
        || tree.contains("spectrum_processed.1d")
    {
        return spinsolve::load_spinsolve_tree(tree);
    }
    // 4. Single-file inside tree fallback. Selection must be deterministic
    // and content-aware: BTreeMap iteration is sorted by path, and known
    // data-file candidates outrank filler entries (README, metadata noise)
    // regardless of insertion or archive entry order.
    if let Some((name, bytes)) = pick_single_file(tree) {
        return load_from_bytes_with_limits(name, bytes, depth, remaining_bytes);
    }
    Err(NmrIoError::UnsupportedFormat(tree.root_name.clone()))
}

/// Automatically detect format from filename + magic bytes and load from an in-memory buffer.
/// Works seamlessly on both Desktop and WebAssembly.
pub fn load_from_bytes(filename: &str, bytes: &[u8]) -> Result<LoadedDataset> {
    let mut remaining_bytes = MAX_ZIP_TOTAL_BYTES;
    load_from_bytes_with_limits(filename, bytes, 0, &mut remaining_bytes)
}

pub(crate) fn load_from_bytes_with_limits(
    filename: &str,
    bytes: &[u8],
    depth: usize,
    remaining_bytes: &mut u64,
) -> Result<LoadedDataset> {
    let lower = filename.to_ascii_lowercase();

    // ZIP bundle containing an experiment directory (Bruker / Varian / Spinsolve)
    if bytes.starts_with(b"PK\x03\x04") || lower.ends_with(".zip") {
        if depth >= MAX_ZIP_DEPTH {
            return Err(NmrIoError::Malformed {
                format: "ZIP archive",
                detail: format!(
                    "Nested ZIP '{filename}' exceeds maximum nesting depth of {MAX_ZIP_DEPTH}"
                ),
            });
        }
        let tree = VirtualTree::from_zip_bytes_with_budget(filename, bytes, remaining_bytes)?;
        return load_from_virtual_tree_with_limits(&tree, depth + 1, remaining_bytes);
    }

    // JEOL Delta (.jdf): "JEOL.NMR" or "RMN.LOEJ"
    if bytes.len() >= 16 && (&bytes[0..8] == b"JEOL.NMR" || &bytes[0..8] == b"RMN.LOEJ") {
        return jeol::load_jdf_bytes(filename, bytes);
    }

    // Sparky UCSF (.ucsf): starts with "UCSF NMR"
    if bytes.len() >= 180 && &bytes[0..8] == b"UCSF NMR" {
        return sparky::load_ucsf_bytes(filename, bytes).map(LoadedDataset::D2);
    }

    // NMRPipe (2048-byte header)
    if (pipe::looks_like_nmrpipe(bytes)
        || lower.ends_with(".ft1")
        || lower.ends_with(".ft2")
        || lower.ends_with(".fid"))
        && let Ok(ds) = pipe::load_nmrpipe_bytes(filename, bytes)
    {
        return Ok(ds);
    }

    // Text-based formats: JCAMP-DX, nmrML, CSV/TSV
    if let Ok(text) = std::str::from_utf8(bytes) {
        // Floor to a char boundary: slicing at byte 4096 panics when a
        // multi-byte character straddles the cut.
        let mut head_end = text.len().min(4096);
        while head_end > 0 && !text.is_char_boundary(head_end) {
            head_end -= 1;
        }
        let head = &text[..head_end];
        if head.contains("<nmrML") || lower.ends_with(".nmrml") {
            return nmrml::load_nmrml_str(filename, text).map(LoadedDataset::D1);
        }
        if head.contains("##JCAMP-DX")
            || head.contains("##XYDATA")
            || lower.ends_with(".dx")
            || lower.ends_with(".jdx")
        {
            return jcamp::load_jcamp_str(filename, text).map(LoadedDataset::D1);
        }
        if lower.ends_with(".csv") || lower.ends_with(".tsv") || lower.ends_with(".txt") {
            return crate::export::load_csv_str(filename, text).map(LoadedDataset::D1);
        }
    }

    Err(NmrIoError::UnsupportedFormat(filename.to_string()))
}

/// Load a file or experiment directory from the native filesystem.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_from_path(path: impl AsRef<std::path::Path>) -> Result<LoadedDataset> {
    let path = path.as_ref();
    if path.is_dir() {
        let mut tree = VirtualTree::new(
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("dataset"),
        );
        collect_dir_files(path, path, &mut tree, 3)?;
        return load_from_virtual_tree(&tree);
    }
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("dataset");
    if name.eq_ignore_ascii_case("2rr") || name.eq_ignore_ascii_case("1r") {
        // A bare processed binary is meaningful only with sibling parameters.
        let folder = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str());
        let mut tree = VirtualTree::new(folder.unwrap_or(name));
        tree.insert(name, std::fs::read(path)?);
        let siblings = if name.eq_ignore_ascii_case("2rr") {
            ["procs", "proc2s", "title"]
        } else {
            ["procs", "1i", "title"]
        };
        for sibling in siblings {
            match std::fs::read(path.with_file_name(sibling)) {
                Ok(bytes) => tree.insert(sibling, bytes),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                Err(e) => return Err(e.into()),
            }
        }
        return bruker::load_bruker_tree(&tree);
    }
    load_from_bytes(name, &std::fs::read(path)?)
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_dir_files(
    root: &std::path::Path,
    dir: &std::path::Path,
    tree: &mut VirtualTree,
    max_depth: usize,
) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() {
            if max_depth > 0 {
                collect_dir_files(root, &p, tree, max_depth - 1)?;
            }
        } else if p.is_file()
            && let Ok(rel) = p.strip_prefix(root)
        {
            let rel_str = rel.to_string_lossy();
            // Skip giant unused sub-files unless relevant
            if let Ok(meta) = entry.metadata()
                && meta.len() <= 256 * 1024 * 1024
                && let Ok(data) = std::fs::read(&p)
            {
                tree.insert(rel_str.as_ref(), data);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_jcamp() -> Vec<u8> {
        b"##TITLE= T\n##DATA TYPE= NMR SPECTRUM\n##XUNITS= PPM\n##FIRSTX= 10.0\n##LASTX= 0.0\n\
          ##XYDATA= (X++(Y..Y))\n10.0 1.0 2.0 3.0\n##END=\n"
            .to_vec()
    }

    #[test]
    fn utf8_multibyte_char_straddling_head_cut_does_not_panic() {
        // 3-byte '€' repeated so byte 4096 falls inside a character:
        // previously `&text[..4096]` panicked on the non-boundary slice.
        let mut text = String::from("##TITLE= ");
        text.push_str(&"€".repeat(2000));
        text.push_str(
            "\n##DATA TYPE= NMR SPECTRUM\n##XUNITS= PPM\n##FIRSTX= 10.0\n##LASTX= 0.0\n\
             ##XYDATA= (X++(Y..Y))\n10.0 1.0 2.0 3.0\n##END=\n",
        );
        assert!(!text.is_char_boundary(4096));
        let ds = load_from_bytes("t.jdx", text.as_bytes()).unwrap();
        assert_eq!(ds.into_1d().unwrap().len(), 3);
    }

    #[test]
    fn archive_single_file_selection_is_deterministic_and_content_aware() {
        for reverse in [false, true] {
            let mut tree = VirtualTree::new("exp");
            let entries: Vec<(&str, Vec<u8>)> = vec![
                ("exp/README", b"not a spectrum".to_vec()),
                ("exp/._spec.jdx", b"AppleDouble noise".to_vec()),
                ("exp/spec.jdx", minimal_jcamp()),
            ];
            let ordered: Vec<_> = if reverse {
                entries.iter().rev().cloned().collect()
            } else {
                entries
            };
            for (name, bytes) in ordered {
                tree.insert(name, bytes);
            }
            let ds = load_from_virtual_tree(&tree).unwrap();
            let sig = ds.into_1d().unwrap();
            assert_eq!(sig.len(), 3, "reverse={reverse}");
            assert!((sig.data[1].re - 2.0).abs() < 1e-9);
        }
    }

    fn build_zip(entries: &[(&str, &[u8])], method: zip::CompressionMethod) -> Vec<u8> {
        use std::io::Write;
        let mut cursor = std::io::Cursor::new(Vec::new());
        {
            let mut writer = zip::ZipWriter::new(&mut cursor);
            let options = zip::write::SimpleFileOptions::default().compression_method(method);
            for (name, data) in entries {
                writer.start_file(*name, options).unwrap();
                writer.write_all(data).unwrap();
            }
            writer.finish().unwrap();
        }
        cursor.into_inner()
    }

    fn build_nested_zip(depth: usize, payload: &[u8]) -> Vec<u8> {
        let mut current = build_zip(&[("spec.jdx", payload)], zip::CompressionMethod::Deflated);
        for level in 1..depth {
            let name = format!("layer_{level}.zip");
            current = build_zip(&[(name.as_str(), &current)], zip::CompressionMethod::Stored);
        }
        current
    }

    fn assert_malformed_zip<T: std::fmt::Debug>(res: Result<T>, context: &str) {
        match res {
            Err(NmrIoError::Malformed { format, .. }) => {
                assert_eq!(format, "ZIP archive", "{context}");
            }
            other => panic!("{context}: expected Malformed ZIP archive error, got {other:?}"),
        }
    }

    #[test]
    fn zip_rejects_excessive_cumulative_uncompressed_size() {
        // 4 x 64 KiB deflated entries = 256 KiB (> 200 KiB budget), while each
        // individual entry fits well under both the budget and MAX_ZIP_ENTRY_BYTES.
        let part = vec![0u8; 64 * 1024];
        let zip_bytes = build_zip(
            &[
                ("part_0.bin", &part),
                ("part_1.bin", &part),
                ("part_2.bin", &part),
                ("part_3.bin", &part),
            ],
            zip::CompressionMethod::Deflated,
        );
        let mut budget = 200 * 1024;
        assert_malformed_zip(
            VirtualTree::from_zip_bytes_with_budget("cumulative_256k.zip", &zip_bytes, &mut budget),
            "4 x 64 KiB cumulative archive over 200 KiB budget",
        );

        // Also verify the default MAX_ZIP_TOTAL_BYTES (512 MiB) cap through the public
        // entry points: entry 1 consumes 1 byte, entry 2 declares MAX_ZIP_ENTRY_BYTES
        // (passes per-entry check, fails cumulative budget check).
        let mut public_zip = build_zip(
            &[("first.bin", b"x"), ("second.bin", b"y")],
            zip::CompressionMethod::Deflated,
        );
        let max_entry_u32 = (MAX_ZIP_ENTRY_BYTES as u32).to_le_bytes();
        let second_lfh = public_zip
            .windows(4)
            .enumerate()
            .filter(|(_, w)| *w == b"PK\x03\x04")
            .nth(1)
            .map(|(idx, _)| idx)
            .expect("second local file header");
        public_zip[second_lfh + 22..second_lfh + 26].copy_from_slice(&max_entry_u32);
        let second_cdh = public_zip
            .windows(4)
            .enumerate()
            .filter(|(_, w)| *w == b"PK\x01\x02")
            .nth(1)
            .map(|(idx, _)| idx)
            .expect("second central directory header");
        public_zip[second_cdh + 24..second_cdh + 28].copy_from_slice(&max_entry_u32);

        assert_malformed_zip(
            VirtualTree::from_zip_bytes("cumulative_over_512mib.zip", &public_zip),
            "public from_zip_bytes cumulative archive over MAX_ZIP_TOTAL_BYTES",
        );
        assert_malformed_zip(
            load_from_bytes("cumulative_over_512mib.zip", &public_zip),
            "public load_from_bytes cumulative archive over MAX_ZIP_TOTAL_BYTES",
        );
    }

    #[test]
    fn zip_rejects_excessive_entry_count_including_metadata_flood() {
        let names: Vec<String> = (0..=MAX_ZIP_ENTRIES)
            .map(|i| format!("f_{i}.txt"))
            .collect();
        let entries: Vec<(&str, &[u8])> = names.iter().map(|n| (n.as_str(), &b""[..])).collect();
        let zip_bytes = build_zip(&entries, zip::CompressionMethod::Stored);
        assert_malformed_zip(
            VirtualTree::from_zip_bytes("too_many.zip", &zip_bytes),
            "entry count over MAX_ZIP_ENTRIES",
        );

        let noise_names: Vec<String> = (0..=MAX_ZIP_ENTRIES)
            .map(|i| format!("__MACOSX/._noise_{i}"))
            .collect();
        let noise_entries: Vec<(&str, &[u8])> =
            noise_names.iter().map(|n| (n.as_str(), &b""[..])).collect();
        let noise_zip = build_zip(&noise_entries, zip::CompressionMethod::Stored);
        assert_malformed_zip(
            VirtualTree::from_zip_bytes("noise_flood.zip", &noise_zip),
            "AppleDouble metadata entry flood",
        );
    }

    #[test]
    fn zip_rejects_forged_small_header_size_with_extra_stream_bytes() {
        let payload = vec![b'A'; 4096];
        let mut zip_bytes = build_zip(
            &[("forged.bin", &payload)],
            zip::CompressionMethod::Deflated,
        );

        // Forge both local header (offset 22..26 from PK\x03\x04) and central directory
        // header (offset 24..28 from PK\x01\x02) to declare only 16 uncompressed bytes.
        let forged_size = 16u32.to_le_bytes();
        let lfh = zip_bytes
            .windows(4)
            .position(|w| w == b"PK\x03\x04")
            .expect("local file header");
        zip_bytes[lfh + 22..lfh + 26].copy_from_slice(&forged_size);
        let cdh = zip_bytes
            .windows(4)
            .position(|w| w == b"PK\x01\x02")
            .expect("central directory header");
        zip_bytes[cdh + 24..cdh + 28].copy_from_slice(&forged_size);

        // With a 1024-byte budget, header check passes (16 <= 1024), so only
        // bounded reading (`file.take(entry_limit + 1)`) catches the 4096-byte stream.
        let mut budget = 1024u64;
        assert_malformed_zip(
            VirtualTree::from_zip_bytes_with_budget("forged.zip", &zip_bytes, &mut budget),
            "forged small uncompressed_size header",
        );
    }

    #[test]
    fn nested_zip_depth_limit_allows_valid_nesting_and_rejects_deep_chains() {
        let jcamp = minimal_jcamp();

        // 2-level nested ZIP (existing supported workflow) must pass.
        let nested_2 = build_nested_zip(2, &jcamp);
        let ds = load_from_bytes("nested_2.zip", &nested_2).unwrap();
        assert_eq!(ds.into_1d().unwrap().len(), 3);
        let ds = crate::archive::load_zip_bytes("nested_2.zip", &nested_2).unwrap();
        assert_eq!(ds.into_1d().unwrap().len(), 3);

        // Exactly MAX_ZIP_DEPTH levels must also pass.
        let nested_max = build_nested_zip(MAX_ZIP_DEPTH, &jcamp);
        let ds = load_from_bytes("nested_max.zip", &nested_max).unwrap();
        assert_eq!(ds.into_1d().unwrap().len(), 3);
        let ds = crate::archive::load_zip_bytes("nested_max.zip", &nested_max).unwrap();
        assert_eq!(ds.into_1d().unwrap().len(), 3);

        // MAX_ZIP_DEPTH + 1 and 64-level chains must be rejected via load_from_bytes & load_zip_bytes.
        for depth in [MAX_ZIP_DEPTH + 1, 64] {
            let deep = build_nested_zip(depth, &jcamp);
            assert_malformed_zip(
                load_from_bytes("deep.zip", &deep),
                &format!("load_from_bytes depth={depth}"),
            );
            assert_malformed_zip(
                crate::archive::load_zip_bytes("deep.zip", &deep),
                &format!("load_zip_bytes depth={depth}"),
            );
        }

        // Direct load_from_virtual_tree also enforces MAX_ZIP_DEPTH on nested ZIPs inside the tree.
        let deep_for_tree = build_nested_zip(MAX_ZIP_DEPTH + 2, &jcamp);
        let outer_tree = VirtualTree::from_zip_bytes("deep.zip", &deep_for_tree).unwrap();
        assert_malformed_zip(
            load_from_virtual_tree(&outer_tree),
            "load_from_virtual_tree with MAX_ZIP_DEPTH + 1 nested ZIPs inside tree",
        );
    }

    #[test]
    fn nested_zip_shares_cumulative_byte_budget() {
        let jcamp = minimal_jcamp();
        let inner = build_zip(&[("spec.jdx", &jcamp)], zip::CompressionMethod::Deflated);
        let outer = build_zip(&[("inner.zip", &inner)], zip::CompressionMethod::Stored);
        let total_needed = inner.len() as u64 + jcamp.len() as u64;

        let mut exact_budget = total_needed;
        let ds = load_from_bytes_with_limits("outer.zip", &outer, 0, &mut exact_budget).unwrap();
        assert_eq!(ds.into_1d().unwrap().len(), 3);
        assert_eq!(exact_budget, 0);

        let mut short_budget = total_needed - 1;
        assert_malformed_zip(
            load_from_bytes_with_limits("outer.zip", &outer, 0, &mut short_budget),
            "nested ZIP exceeding shared byte budget",
        );
    }
}
