//! Pure-Rust NMR signal processing, denoising, peak picking, and synthetic FID generation.
//!
//! Zero C/Fortran dependencies: runs identically on native Desktop (macOS/Linux/Windows)
//! and browser WebAssembly (`wasm32-unknown-unknown`).

pub mod advanced_filters;
pub mod apodization;
pub mod baseline;
pub mod cadzow;
pub mod compare;
pub mod contour;
pub mod deconv;
pub mod digital_filter;
pub mod fft;
pub mod hilbert;
pub mod lp;
pub mod measure;
pub mod multiplet;
pub mod multiscan;
pub mod nus;
pub mod peaks;
pub mod phase;
pub mod plane;
pub mod qnmr;
pub mod quadrature2d;
pub mod relaxation;
pub mod screen;
pub mod solvent_suppression;
pub mod solvents;
pub mod synthetic;
pub mod wavelet;

pub use advanced_filters::{
    airpls_baseline, apodize_traficante, bernstein_baseline, savitzky_golay_derivative,
    topspin_sine_bell, whittaker_smooth,
};
pub use apodization::{ApodizationConfig, WindowType, apply_apodization, savitzky_golay_smooth};
pub use baseline::{BaselineMethod, arpls_baseline, polynomial_baseline, subtract_baseline};
pub use cadzow::{CadzowConfig, cadzow_denoise};
pub use digital_filter::remove_digital_filter;
pub use fft::{dc_offset_correction, fft_1d, fft_2d, ifft_1d, zero_fill};
pub use hilbert::{hilbert_reconstruct, hilbert_reconstruct_2d, hilbert_reconstruct_exact};
pub use lp::{
    LpDirection, LpMethod, LpOptions, RootFixMode, fix_roots, linear_predict_1d,
    linear_predict_burg_backward, linear_predict_burg_forward, linear_predict_mirror,
    linear_predict_svd, linear_predict_tls,
};
pub use multiscan::{add_complex_noise, average_scans, wavelet_denoise_scans};
pub use nus::{NusAlgorithm, NusOptions, reconstruct_nus_1d, reconstruct_nus_2d};
pub use peaks::{integrate_region, integrated_area_ppm, pick_peaks};
pub use phase::{auto_phase_entropy, phase_correct};
pub use quadrature2d::{
    Fft2DPhaseOptions, combine_hypercomplex_2d, fft_2d_phase_sensitive,
    generate_synthetic_2d_quadrature, generate_synthetic_states_tppi_2d, phase_correct_4quad,
    remove_digital_filter_2d,
};
pub use solvent_suppression::{SolventKernel, SolventSuppressMethod, suppress_solvent};
pub use synthetic::{
    MultipletPeak, SyntheticPreset, generate_synthetic_2d_cosy, generate_synthetic_fid,
};
pub use wavelet::{ThresholdMode, WaveletConfig, WaveletFamily, wavelet_denoise};
