//! Validate all destinations before writing the first result. Existing files
//! are compared by identity so hard links and symlinks cannot hide a collision.

use same_file::Handle;
use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Destination {
    path: PathBuf,
    existing: Option<Handle>,
}

impl Destination {
    fn resolve(path: &Path) -> Result<Self> {
        let absolute = std::path::absolute(path)?;
        if absolute.try_exists()? {
            let meta = absolute.metadata()?;
            if !meta.is_file() || meta.permissions().readonly() {
                return Err(format!("Expected a writable output file: {}", path.display()).into());
            }
            return Ok(Self {
                path: absolute.canonicalize()?,
                existing: Some(Handle::from_path(&absolute)?),
            });
        }
        // A dangling symlink would create a different target than we validate.
        if absolute.is_symlink() {
            return Err(format!("Broken output symlink: {}", path.display()).into());
        }
        let parent = absolute
            .parent()
            .ok_or("Missing output directory.")?
            .canonicalize()?;
        if !parent.is_dir() {
            return Err(format!("Invalid output directory: {}", parent.display()).into());
        }
        Ok(Self {
            path: parent.join(absolute.file_name().ok_or("Missing output filename.")?),
            existing: None,
        })
    }

    fn clashes(&self, other: &Self) -> bool {
        if let (Some(a), Some(b)) = (&self.existing, &other.existing) {
            return a == b;
        }
        // New files have no identity yet. Resolve parent links and account
        // for the usual case-insensitive macOS and Windows volumes.
        self.path == other.path
            || (cfg!(any(windows, target_os = "macos"))
                && self.path.parent() == other.path.parent()
                && self
                    .path
                    .file_name()
                    .unwrap()
                    .eq_ignore_ascii_case(other.path.file_name().unwrap()))
    }
}

fn protect(path: &Path, outputs: &[Destination]) -> Result<()> {
    let input = Handle::from_path(path)?;
    if outputs
        .iter()
        .any(|out| out.existing.as_ref() == Some(&input))
    {
        return Err(format!("An output would overwrite input data: {}", path.display()).into());
    }
    Ok(())
}

// Match the native directory reader's depth limit. Inspect file identities,
// never the contents. A destination outside the tree may alias a file inside.
fn collect_files(dir: &Path, depth: usize, files: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_file() {
            files.push(path);
        } else if depth > 0 && path.is_dir() {
            collect_files(&path, depth - 1, files)?;
        }
    }
    Ok(())
}

fn protect_tree(dir: &Path, outputs: &[Destination]) -> Result<()> {
    let mut files = Vec::new();
    collect_files(dir, 3, &mut files)?;
    // A vendor experiment never reads ordinary CSV tables as its signal.
    // Permit rerunning a report there. In a generic input directory a CSV
    // may itself be the selected dataset and must remain protected.
    let has = |names: &[&str]| files.iter().any(|p| named(p, names));
    let vendor = has(&[
        "acqus",
        "1r",
        "2rr",
        "acqu.par",
        "data.1d",
        "spectrum.1d",
        "spectrum_processed.1d",
    ]) || (has(&["fid"]) && has(&["procpar"]));
    for file in files {
        if vendor
            && file
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("csv"))
        {
            continue;
        }
        protect(&file, outputs)?;
    }
    Ok(())
}

const BRUKER: &[&str] = &[
    "1r", "1i", "2rr", "2ri", "2ir", "2ii", "procs", "proc2s", "title",
];
const ACQUISITION: &[&str] = &[
    "acqus",
    "acqu2s",
    "fid",
    "ser",
    "procpar",
    "acqu.par",
    "data.1d",
    "fid.1d",
    "spectrum.1d",
    "spectrum_processed.1d",
    "nmr_fid.dx",
];

fn named(path: &Path, names: &[&str]) -> bool {
    path.file_name()
        .is_some_and(|name| names.iter().any(|s| name.eq_ignore_ascii_case(s)))
}

pub(crate) fn validate<'a>(
    inputs: impl IntoIterator<Item = &'a PathBuf>,
    outputs: impl IntoIterator<Item = &'a PathBuf>,
) -> Result<()> {
    let mut targets = Vec::new();
    for output in outputs {
        let target = Destination::resolve(output)?;
        if targets.iter().any(|other| target.clashes(other)) {
            return Err(format!("Duplicate output paths: {}", output.display()).into());
        }
        targets.push(target);
    }
    if targets.is_empty() {
        return Ok(());
    }
    let existing = targets.iter().any(|t| t.existing.is_some());
    for input in inputs {
        if input.is_dir() {
            let root = input.canonicalize()?;
            for t in &targets {
                if t.path.starts_with(&root)
                    && (named(&t.path, BRUKER) || named(&t.path, ACQUISITION))
                {
                    return Err(format!(
                        "Output conflicts with experiment data: {}",
                        t.path.display()
                    )
                    .into());
                }
            }
            if existing {
                protect_tree(input, &targets)?;
            }
        } else {
            if existing {
                protect(input, &targets)?;
            }
            if named(input, &["1r", "2rr"]) {
                // A bare processed file is loaded together with its siblings.
                // Protect missing optional components too, e.g. writing a CSV
                // named 1i would silently alter how 1r is read next time.
                let dir = std::path::absolute(input)?
                    .parent()
                    .ok_or("Missing Bruker directory.")?
                    .canonicalize()?;
                for t in &targets {
                    if t.path.parent() == Some(&dir) && named(&t.path, BRUKER) {
                        return Err(format!(
                            "Output conflicts with Bruker data: {}",
                            t.path.display()
                        )
                        .into());
                    }
                }
                if existing {
                    for name in BRUKER {
                        let sibling = dir.join(name);
                        if sibling.is_file() {
                            protect(&sibling, &targets)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
