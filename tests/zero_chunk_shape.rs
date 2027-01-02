use std::{process::Command, sync::Arc};

use zarrs::{
    array::{chunk_shape_to_array_shape, data_type, Array, ArrayBuilder, ArrayShardedExt},
    filesystem::FilesystemStore,
    storage::store::MemoryStore,
};
use zarrs_tools::{get_array_builder_reencode, ZarrReencodingArgs};

/// The shard shape and the inner chunk shape after reencoding an array with a shape of `input`.
fn reencoded_shapes(
    input: u64,
    output: Option<u64>,
    chunk_shape: u64,
    shard_shape: u64,
) -> anyhow::Result<(u64, u64)> {
    let array = ArrayBuilder::new(vec![input], vec![4], data_type::uint8(), 0u8)
        .build(Arc::new(MemoryStore::new()), "/")?;
    let args = ZarrReencodingArgs {
        chunk_shape: Some(vec![chunk_shape]),
        shard_shape: Some(vec![shard_shape]),
        ..Default::default()
    };
    let array = get_array_builder_reencode(&args, &array, output.map(|shape| vec![shape]))
        .build(Arc::new(MemoryStore::new()), "/")?;
    Ok((
        chunk_shape_to_array_shape(&array.chunk_shape(&[0])?)[0],
        array.subchunk_shape().unwrap()[0].get(),
    ))
}

#[test]
fn zero_matches_the_output_shape() -> anyhow::Result<()> {
    assert_eq!(reencoded_shapes(64, None, 4, 0)?, (64, 4));
    assert_eq!(reencoded_shapes(64, None, 0, 0)?, (64, 64));

    // The output is smaller than the input, e.g. `zarrs_filter crop`
    assert_eq!(reencoded_shapes(64, Some(8), 4, 0)?, (8, 4));
    assert_eq!(reencoded_shapes(64, Some(8), 0, 8)?, (8, 8));
    assert_eq!(reencoded_shapes(64, Some(8), 0, 0)?, (8, 8));
    // The shard shape is limited to the output shape
    assert_eq!(reencoded_shapes(64, Some(8), 4, 32)?, (8, 4));
    Ok(())
}

#[test]
fn empty_dimension() -> anyhow::Result<()> {
    assert_eq!(reencoded_shapes(0, None, 4, 0)?, (4, 4));
    assert_eq!(reencoded_shapes(0, None, 4, 8)?, (4, 4));
    assert_eq!(reencoded_shapes(0, None, 0, 0)?, (1, 1));
    Ok(())
}

#[test]
fn reencode_an_empty_array() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let store = Arc::new(FilesystemStore::new(dir.path().join("in"))?);
    ArrayBuilder::new(vec![0, 8], vec![4, 4], data_type::uint8(), 0u8)
        .build(store, "/")?
        .store_metadata()?;
    let result = Command::new(env!("CARGO_BIN_EXE_zarrs_reencode"))
        .current_dir(dir.path())
        .args(["--chunk-shape", "0,2", "--shard-shape", "0,0", "in", "out"])
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let array = Array::open(Arc::new(FilesystemStore::new(dir.path().join("out"))?), "/")?;
    assert_eq!(array.shape(), [0, 8]);
    Ok(())
}
