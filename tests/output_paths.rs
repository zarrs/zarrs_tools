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
        // The output holds the second symlink of a chain
        std::os::unix::fs::symlink("links/source", dir.path().join("chain"))?;
        let result = Command::new(env!("CARGO_BIN_EXE_zarrs_reencode"))
            .current_dir(dir.path())
            .args(["chain", "links"])
            .output()?;
        assert!(!result.status.success());
        assert!(dir.path().join("links/source").is_symlink());
    }
    assert!(reencode("group/array-2")?.status.success());
    assert_eq!(read_values(&dir.path().join("group/array-2"))?, VALUES);
    Ok(())
}

/// Inputs that pass through the existing directory `out`, but are outside it.
const INPUTS_THROUGH_OUTPUT: [&str; 2] = ["out/../in", "out/sub/../../in"];

#[test]
fn reencode_an_input_path_through_the_output() -> anyhow::Result<()> {
    for input in INPUTS_THROUGH_OUTPUT {
        let dir = tempfile::tempdir()?;
        create_input(&dir.path().join("in"))?;
        fs::create_dir_all(dir.path().join("out/sub"))?;
        let result = Command::new(env!("CARGO_BIN_EXE_zarrs_reencode"))
            .current_dir(dir.path())
            .args([input, "out"])
            .output()?;
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(String::from_utf8_lossy(&result.stdout).contains(input));
        assert_eq!(read_values(&dir.path().join("out"))?, VALUES);
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn reencode_to_an_output_behind_a_symlink() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    create_input(&dir.path().join("in"))?;
    let target = dir.path().join("target");
    create_input(&target.join("old"))?;
    std::os::unix::fs::symlink("target", dir.path().join("out"))?;
    let result = Command::new(env!("CARGO_BIN_EXE_zarrs_reencode"))
        .current_dir(dir.path())
        .args(["in", "out"])
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(dir.path().join("out").is_symlink());
    assert_eq!(sorted_entries(&target)?, ["c", "zarr.json"]);
    assert_eq!(read_values(&target)?, VALUES);
    Ok(())
}

#[cfg(all(unix, feature = "filter"))]
#[test]
fn filter_to_an_output_behind_a_symlink() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    create_input(&dir.path().join("in"))?;
    let target = dir.path().join("target");
    create_input(&target.join("old"))?;
    std::os::unix::fs::symlink("target", dir.path().join("out"))?;
    // The last filter erases `out` again, because the first one also writes to it
    let result = run_filters(
        dir.path(),
        r#"[
            {"filter": "reencode", "input": "in", "output": "out"},
            {"filter": "reencode", "output": "$a"},
            {"filter": "reencode", "output": "out", "shard_shape": [3], "chunk_shape": [1]}
        ]"#,
    )?;
    assert!(
        result.status.success(),
        "{}{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(dir.path().join("out").is_symlink());
    assert_eq!(sorted_entries(&target)?, ["c", "zarr.json"]);
    assert_eq!(read_values(&target)?, VALUES);
    Ok(())
}

#[cfg(feature = "filter")]
#[test]
fn filter_an_input_path_through_the_output() -> anyhow::Result<()> {
    for path in INPUTS_THROUGH_OUTPUT {
        for filters in [
            format!(r#"[{{"filter": "reencode", "input": "{path}", "output": "out"}}]"#),
            // An earlier filter generates the input
            format!(
                r#"[
                    {{"filter": "reencode", "input": "source", "output": "in"}},
                    {{"filter": "reencode", "input": "{path}", "output": "out"}}
                ]"#
            ),
            format!(
                r#"[
                    {{"filter": "reencode", "input": "source", "output": "{path}"}},
                    {{"filter": "reencode", "input": "in", "output": "out"}}
                ]"#
            ),
        ] {
            let dir = tempfile::tempdir()?;
            create_input(&dir.path().join("source"))?;
            create_input(&dir.path().join("in"))?;
            fs::create_dir_all(dir.path().join("out/sub"))?;
            let result = run_filters(dir.path(), &filters)?;
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stdout)
            );
            assert_eq!(read_values(&dir.path().join("in"))?, VALUES);
            assert_eq!(read_values(&dir.path().join("out"))?, VALUES);
        }
    }
    Ok(())
}

#[cfg(feature = "ome")]
#[test]
fn ome_input_path_through_the_output() -> anyhow::Result<()> {
    for input in INPUTS_THROUGH_OUTPUT {
        // The input is copied unless its encoding changes
        for encoding in [&[][..], &["--shard-shape", "4", "--chunk-shape", "2"]] {
            let dir = tempfile::tempdir()?;
            create_input(&dir.path().join("in"))?;
            fs::create_dir_all(dir.path().join("out/sub"))?;
            let result = Command::new(env!("CARGO_BIN_EXE_zarrs_ome"))
                .current_dir(dir.path())
                .args(encoding)
                .args(["--max-levels", "1", input, "out"])
                .output()?;
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(result.status.success(), "{stdout}");
            assert!(stdout.contains(input));
            assert_eq!(read_values(&dir.path().join("out/0"))?, VALUES);
        }
    }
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
fn refuse_an_ome_input_inside_the_output_group() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    for input in ["group/0", "group/9", "group/source"] {
        create_input(&dir.path().join(input))?;
        for mode in ["erase", "overwrite", "exit"] {
            let result = Command::new(env!("CARGO_BIN_EXE_zarrs_ome"))
                .current_dir(dir.path())
                .args(["--exists", mode, "--max-levels", "1", input, "group"])
                .output()?;
            assert!(!result.status.success());
            assert!(String::from_utf8_lossy(&result.stdout).contains("overlaps input"));
            assert_eq!(read_values(&dir.path().join(input))?, VALUES);
        }
    }
    Ok(())
}

#[cfg(any(unix, feature = "ome"))]
fn sorted_entries(path: &Path) -> std::io::Result<Vec<std::ffi::OsString>> {
    let mut entries = fs::read_dir(path)?
        .map(|entry| Ok(entry?.file_name()))
        .collect::<std::io::Result<Vec<_>>>()?;
    entries.sort();
    Ok(entries)
}

#[cfg(feature = "ome")]
#[test]
fn replace_the_whole_ome_output() -> anyhow::Result<()> {
    for mode in ["erase", "overwrite"] {
        let dir = tempfile::tempdir()?;
        create_input(&dir.path().join("input"))?;
        let group = dir.path().join("group");
        let ome = |max_levels: &str| {
            Command::new(env!("CARGO_BIN_EXE_zarrs_ome"))
                .current_dir(dir.path())
                .args(["--exists", mode, "--max-levels", max_levels])
                .args(["input", "group"])
                .output()
        };
        assert!(ome("2")?.status.success());
        assert_eq!(sorted_entries(&group)?, ["0", "1", "2", "zarr.json"]);

        // Add unrelated data, and remove metadata as if a run had failed
        create_input(&group.join("s0"))?;
        fs::create_dir(group.join("labels"))?;
        fs::write(group.join("labels/notes.txt"), "")?;
        fs::write(group.join("notes.txt"), "")?;
        fs::remove_file(group.join("zarr.json"))?;
        fs::remove_file(group.join("2/zarr.json"))?;

        assert!(ome("1")?.status.success());
        assert_eq!(sorted_entries(&group)?, ["0", "1", "zarr.json"]);
        assert_eq!(read_values(&group.join("0"))?, VALUES);
    }
    Ok(())
}

#[cfg(all(unix, feature = "ome"))]
#[test]
fn replace_an_ome_output_behind_a_symlink() -> anyhow::Result<()> {
    use std::os::unix::fs::symlink;

    for mode in ["erase", "overwrite"] {
        let dir = tempfile::tempdir()?;
        create_input(&dir.path().join("input"))?;
        let target = dir.path().join("target");
        fs::create_dir(&target)?;
        fs::write(target.join("notes.txt"), "")?;
        fs::create_dir(dir.path().join("kept"))?;
        fs::write(dir.path().join("kept/notes.txt"), "")?;
        symlink("../kept", target.join("link"))?;
        symlink("target", dir.path().join("group"))?;

        let result = Command::new(env!("CARGO_BIN_EXE_zarrs_ome"))
            .current_dir(dir.path())
            .args(["--exists", mode, "--max-levels", "1", "input", "group"])
            .output()?;
        assert!(result.status.success());
        assert!(dir.path().join("group").is_symlink());
        assert_eq!(sorted_entries(&target)?, ["0", "1", "zarr.json"]);
        assert_eq!(read_values(&target.join("0"))?, VALUES);
        // A symlink in the output is deleted without following it
        assert!(dir.path().join("kept/notes.txt").exists());
    }
    Ok(())
}

#[cfg(feature = "filter")]
#[test]
fn replace_an_existing_filter_output() -> anyhow::Result<()> {
    for mode in ["erase", "overwrite"] {
        let dir = tempfile::tempdir()?;
        create_input(&dir.path().join("in"))?;
        create_input(&dir.path().join("out/old"))?;
        let result = Command::new(env!("CARGO_BIN_EXE_zarrs_filter"))
            .current_dir(dir.path())
            .args(["--exists", mode, "reencode", "in", "out"])
            .output()?;
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(!dir.path().join("out/old").exists());
        assert_eq!(read_values(&dir.path().join("out"))?, VALUES);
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
