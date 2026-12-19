use crate::error::Result;
use crate::virtual_fs::{
    LoadedDataset, MAX_ZIP_TOTAL_BYTES, VirtualTree, load_from_virtual_tree_with_limits,
};

/// Convenience helper for loading a zipped NMR dataset buffer.
pub fn load_zip_bytes(name: &str, bytes: &[u8]) -> Result<LoadedDataset> {
    let mut remaining_bytes = MAX_ZIP_TOTAL_BYTES;
    let tree = VirtualTree::from_zip_bytes_with_budget(name, bytes, &mut remaining_bytes)?;
    load_from_virtual_tree_with_limits(&tree, 1, &mut remaining_bytes)
}
