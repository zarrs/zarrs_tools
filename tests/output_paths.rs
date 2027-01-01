use std::{fs, path::Path, process::Command, sync::Arc};

use zarrs::{
    array::{data_type, Array, ArrayBuilder},
    filesystem::FilesystemStore,
};

const VALUES: [u8; 4] = [1, 2, 3, 4];

fn create_input(path: &Path) -> anyhow::Result<()> {
    let store = Arc::new(FilesystemStore::new(path)?);
    let array = ArrayBuilder::new(vec![4], vec![2], data_type::uint8(), 0u8).build(store, "/")?;
    array.store_metadata()?;
    array.store_array_subset(&array.subset_all(), VALUES.to_vec())?;
    Ok(())
}

#[cfg(feature = "filter")]
fn run_filters(dir: &Path, filters: &str) -> anyhow::Result<std::process::Output> {
    fs::write(dir.join("run.json"), filters)?;
    Ok(Command::new(env!("CARGO_BIN_EXE_zarrs_filter"))
        .current_dir(dir)
        .arg("run.json")
        .output()?)
}

/// Missing chunks are read as zeros, so compare with [`VALUES`] to check that no data was lost.
fn read_values(path: &Path) -> anyhow::Result<Vec<u8>> {
    let array = Array::open(Arc::new(FilesystemStore::new(path)?), "/")?;
    Ok(array.retrieve_array_subset(&array.subset_all())?)
}

#[test]
fn refuse_overlapping_paths_before_erasing_chunks() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("group/array");
    create_input(&input)?;
    let chunk = input.join("c/0");
    let original = fs::read(&chunk)?;
    let reencode = |output: &str| {
        Command::new(env!("CARGO_BIN_EXE_zarrs_reencode"))
            .current_dir(dir.path())
            .args(["group/array", output])
            .output()
    };

    for output in [
        "group/array/../array",
        "group",
        "group/array/c",
        "group/array/new",
        "new/../group/array",
    ] {
        let result = reencode(output)?;
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("overlaps input"));
        assert_eq!(fs::read(&chunk)?, original);
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&input, dir.path().join("alias"))?;
        assert!(!reencode("alias")?.status.success());
        assert_eq!(fs::read(&chunk)?, original);
        // `..` is the parent of the symlink target, not of the symlink
        fs::create_dir(dir.path().join("group/other"))?;
        std::os::unix::fs::symlink("group/other", dir.path().join("other"))?;
        assert!(!reencode("other/../array")?.status.success());
        assert_eq!(fs::read(&chunk)?, original);
        fs::create_dir(dir.path().join("links"))?;
        std::os::unix::fs::symlink(&input, dir.path().join("links/source"))?;
        let result = Command::new(env!("CARGO_BIN_EXE_zarrs_reencode"))
            .current_dir(dir.path())
            .args(["links/source", "links"])
            .output()?;
        assert!(!result.status.success());
        assert!(dir.path().join("links/source").is_symlink());
    }
    assert!(reencode("group/array-2")?.status.success());
    assert_eq!(read_values(&dir.path().join("group/array-2"))?, VALUES);
    Ok(())
}

#[test]
fn resolve_parent_components_in_a_new_output_path() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    create_input(&dir.path().join("group/array"))?;
    fs::write(dir.path().join("file"), "")?;
    let reencode = |output: &str| {
        Command::new(env!("CARGO_BIN_EXE_zarrs_reencode"))
            .current_dir(dir.path())
            .args(["group/array", output])
            .output()
    };

    let result = reencode("new/../out")?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(read_values(&dir.path().join("out"))?, VALUES);

    let result = reencode("file/out")?;
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("file/out"));
    Ok(())
}

#[cfg(feature = "ome")]
#[test]
fn protect_an_existing_pyramid_level() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    create_input(&dir.path().join("group/0"))?;
    for mode in ["erase", "overwrite"] {
        let result = Command::new(env!("CARGO_BIN_EXE_zarrs_ome"))
            .current_dir(dir.path())
            .args(["--exists", mode, "group/0", "group"])
            .output()?;
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stdout).contains("overlaps input"));
        assert!(dir.path().join("group/0/c/0").exists());
    }
    Ok(())
}

#[cfg(feature = "filter")]
#[test]
fn check_later_filter_outputs_before_starting_the_chain() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    create_input(&dir.path().join("source"))?;
    let result = run_filters(
        dir.path(),
        r#"[
            {"filter": "reencode", "input": "source", "output": "intermediate"},
            {"filter": "reencode", "output": "source"}
        ]"#,
    )?;
    assert!(!result.status.success());
    assert!(!dir.path().join("intermediate").exists());
    assert!(dir.path().join("source/c/0").exists());
    Ok(())
}

#[cfg(feature = "filter")]
#[test]
fn reuse_an_intermediate_path_in_a_chain() -> anyhow::Result<()> {
    // With a shape of 3, the last shard is only partly inside the array
    for shard_shape in [3, 4] {
        for intermediate in ["$a", "a"] {
            let dir = tempfile::tempdir()?;
            create_input(&dir.path().join("source"))?;
            let result = run_filters(
                dir.path(),
                &format!(
                    r#"[
                        {{"filter": "reencode", "input": "source", "output": "{intermediate}"}},
                        {{"filter": "reencode", "output": "$b"}},
                        {{"filter": "reencode", "output": "{intermediate}",
                          "shard_shape": [{shard_shape}], "chunk_shape": [1]}},
                        {{"filter": "reencode", "output": "final"}}
                    ]"#
                ),
            )?;
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stdout)
            );
            let output = dir.path().join("final");
            assert_eq!(read_values(&output)?, VALUES);
            // The final output inherits the encoding of the second intermediate
            let array = Array::open(Arc::new(FilesystemStore::new(output)?), "/")?;
            assert_eq!(array.chunk_shape(&[0])?[0].get(), shard_shape);
        }
    }
    Ok(())
}

#[cfg(feature = "filter")]
#[test]
fn refuse_a_filter_that_writes_to_its_own_input() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    create_input(&dir.path().join("source"))?;
    let result = run_filters(
        dir.path(),
        r#"[
            {"filter": "reencode", "input": "source", "output": "$a"},
            {"filter": "reencode", "input": "$a", "output": "$a"},
            {"filter": "reencode", "output": "final"}
        ]"#,
    )?;
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stdout).contains("overlaps input"));
    assert!(!dir.path().join("final").exists());
    Ok(())
}
