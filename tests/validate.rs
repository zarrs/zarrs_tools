#![cfg(feature = "validate")]

use std::{path::Path, process::Command, sync::Arc};

use zarrs::{
    array::{data_type, ArrayBuilder},
    filesystem::FilesystemStore,
};

/// Create an array with a shape of 3, so that the last chunk extends past the end of the array.
fn create_array(path: &Path, chunks: &[&[u8]]) -> anyhow::Result<()> {
    let chunk_shape = vec![chunks[0].len() as u64];
    let store = Arc::new(FilesystemStore::new(path)?);
    let array =
        ArrayBuilder::new(vec![3], chunk_shape, data_type::uint8(), 0u8).build(store, "/")?;
    array.store_metadata()?;
    for (i, chunk) in chunks.iter().enumerate() {
        array.store_chunk(&[i as u64], *chunk)?;
    }
    Ok(())
}

#[test]
fn ignore_chunk_elements_outside_the_array() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    create_array(&dir.path().join("zeros"), &[&[1, 2], &[3, 0]])?;
    create_array(&dir.path().join("nonzero"), &[&[1, 2], &[3, 9]])?;
    create_array(&dir.path().join("rechunked"), &[&[1, 2, 3]])?;
    create_array(&dir.path().join("different"), &[&[1, 2], &[4, 9]])?;
    let validate = |first: &str, second: &str| {
        Command::new(env!("CARGO_BIN_EXE_zarrs_validate"))
            .current_dir(dir.path())
            .args([first, second])
            .output()
    };

    for other in ["zeros", "rechunked"] {
        for (first, second) in [("nonzero", other), (other, "nonzero")] {
            let result = validate(first, second)?;
            assert!(
                result.status.success(),
                "{first} {second}: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
    }
    for other in ["zeros", "nonzero", "rechunked"] {
        for (first, second) in [("different", other), (other, "different")] {
            let result = validate(first, second)?;
            assert!(!result.status.success());
            assert!(String::from_utf8_lossy(&result.stderr).contains("Data differs"));
        }
    }
    Ok(())
}
