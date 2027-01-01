use std::io;
use std::path::{Component, Path, PathBuf};

/// Resolve symlinks and `..` in a path.
/// The output and intermediate filter inputs may not exist yet.
pub(super) fn resolve(path: &Path) -> anyhow::Result<PathBuf> {
    walk(path).map_err(|err| anyhow::anyhow!("cannot resolve path {}: {err}", path.display()))
}

fn walk(path: &Path) -> io::Result<PathBuf> {
    let mut resolved = PathBuf::new();
    for component in std::path::absolute(path)?.components() {
        match component {
            // The existing part of `resolved` is already canonical, and the
            // missing part has no symlinks, so this is the real parent.
            Component::ParentDir => {
                resolved.pop();
            }
            // On Windows, `C:` alone is the current directory of the drive.
            Component::Prefix(_) => resolved.push(component),
            _ => {
                resolved.push(component);
                if resolved.try_exists()? {
                    resolved = resolved.canonicalize()?;
                }
            }
        }
    }
    Ok(resolved)
}

/// Check all paths before clearing any output. Filters can read an earlier
/// output and reuse its path, but must not erase any other input.
pub(super) fn check<'a>(
    pairs: impl IntoIterator<Item = (&'a Path, &'a Path)>,
) -> anyhow::Result<()> {
    let pairs = pairs
        .into_iter()
        .map(|(input, output)| Ok((std::path::absolute(input)?, resolve(output)?)))
        .collect::<anyhow::Result<Vec<_>>>()?;
    for (i, (path, _)) in pairs.iter().enumerate() {
        let input = resolve(path)?;
        // Erasing a parent of a symlink also breaks reads through the link,
        // even if the target itself is outside the output directory.
        let parents = path
            .ancestors()
            .skip(1)
            .map(resolve)
            .collect::<anyhow::Result<Vec<_>>>()?;
        // Filters run one at a time, so if an earlier filter generates this
        // input, others can reuse its path before or after it is read.
        let generated = pairs[..i].iter().any(|(_, output)| output == &input);
        for (j, (_, output)) in pairs.iter().enumerate() {
            if generated && j != i && &input == output {
                continue;
            }
            anyhow::ensure!(
                !input.starts_with(output)
                    && !output.starts_with(&input)
                    && !parents.iter().any(|parent| parent.starts_with(output)),
                "output path {} overlaps input path {}",
                output.display(),
                path.display()
            );
        }
    }
    Ok(())
}

/// Delete everything in a directory, if it exists.
/// The directory itself is kept because `path` may be a symlink to it.
pub(super) fn erase_contents(path: &Path) -> io::Result<()> {
    let entries = match std::fs::read_dir(path) {
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        entries => entries?,
    };
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            std::fs::remove_dir_all(path)?;
        } else {
            // Windows needs `remove_dir` for a symlink to a directory
            std::fs::remove_file(&path)
                .or_else(|err| std::fs::remove_dir(&path).map_err(|_| err))?;
        }
    }
    Ok(())
}
