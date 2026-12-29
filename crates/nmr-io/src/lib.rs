//! Multi-vendor NMR format readers and exporters in pure Rust (Desktop + WebAssembly compatible).
//!
//! Supported formats:
//! - **Bruker TopSpin** (`acqus`/`acqu2s`/`procs`, `fid`/`ser`, `pdata/1/1r`+`1i`, `GRPDLY`/`DECIM`+`DSPFVS`)
//! - **JCAMP-DX** (`.dx`/`.jdx`, including AFFN, ASDF SQZ/DIF/DUP decompression, and `NTUPLES`/`PAGE`)
//! - **Varian / Agilent** (`procpar` + big-endian `fid`)
//! - **JEOL Delta** (`.jdf` binary header, parameter block, submatrix reordering)
//! - **NMRPipe** (`.fid`/`.ft1`/`.ft2` 512×4-byte `fdata` header + 1D/2D real/complex arrays)
//! - **Magritek Spinsolve** (`acqu.par`/`proc.par` + `data.1d`/`spectrum.1d`/`nmr_fid.dx`)
//! - **Sparky UCSF** (`.ucsf` 2D tiled spectrum)
//! - **nmrML** (`.nmrML` XML + base64 arrays)
//! - **ZIP experiment archives** (works identically in browser Wasm and desktop)
//! - **Publication SVG** (`1D` spectra with peaks/integrals/multiplets/deconvolution & `2D` dual-polarity contours)
//! - **Self-contained Analytical Reports** (`HTML5`, `Markdown`, `JSON`)
//! - **CSV / TSV / JSON** export

pub mod archive;
pub(crate) mod binread;
pub mod bruker;
pub mod error;
pub mod export;
pub mod jcamp;
pub mod jeol;
pub mod nmrml;
pub mod pipe;
pub mod report;
pub mod sparky;
pub mod spinsolve;
pub mod svg;
pub mod varian;
pub mod virtual_fs;

pub use error::{NmrIoError, Result};
pub use export::{
    export_axis_csv, export_csv, export_deconv_csv, export_multiplets_csv, export_peaks_csv,
    export_qnmr_csv, export_qnmr_json, load_csv_str,
};
pub use pipe::{load_nmrpipe_bytes, looks_like_nmrpipe, write_nmrpipe_1d, write_nmrpipe_2d};
pub use report::export_report;
pub use sparky::{load_ucsf_bytes, write_sparky_2d};
pub use svg::{export_svg_1d, export_svg_2d};
pub use virtual_fs::{LoadedDataset, VirtualTree, load_from_bytes, load_from_virtual_tree};

#[cfg(not(target_arch = "wasm32"))]
pub use virtual_fs::load_from_path;
