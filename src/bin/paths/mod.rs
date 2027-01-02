use std::io;
use std::path::{Component, Path, PathBuf};

/// A path with its symlinks and `..` resolved.
pub(super) struct Resolved {
    pub(super) path: PathBuf,
    /// The location of each symlink that was followed.
    links: Vec<PathBuf>,
}

/// Resolve symlinks and `..` in a path.
/// The output and intermediate filter inputs may not exist yet.
pub(super) fn resolve(path: &Path) -> anyhow::Result<Resolved> {
    let mut links = Vec::new();
    match walk(path, &mut links) {
        Ok(path) => Ok(Resolved { path, links }),
        Err(err) => anyhow::bail!("cannot resolve path {}: {err}", path.display()),
    }
}

fn walk(path: &Path, links: &mut Vec<PathBuf>) -> io::Result<PathBuf> {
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
                let parent = resolved.clone();
                resolved.push(component);
                if resolved.try_exists()? {
                    if resolved.is_symlink() {
                        links.push(resolved.clone());
                        // The target can cross more symlinks.
                        walk(&parent.join(resolved.read_link()?), links)?;
                    }
                    resolved = resolved.canonicalize()?;
                }
            }
        }
    }
    Ok(resolved)
}

/// Check all paths before clearing any output.
/// Filters can read an earlier output and reuse its path, but must not erase
/// any other input.
///
/// Returns the path to open for each input.
/// An input path like `out/sub/../../in` no longer works after `out` is erased,
/// so this is the resolved path, or the path that an earlier filter writes to.
pub(super) fn check<'a>(
    pairs: impl IntoIterator<Item = (&'a Path, &'a Path)>,
) -> anyhow::Result<Vec<PathBuf>> {
    let (inputs, outputs): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    let resolved_outputs = outputs
        .iter()
        .map(|output| Ok(resolve(output)?.path))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let mut paths = Vec::with_capacity(inputs.len());
    for (i, path) in inputs.into_iter().enumerate() {
        let input = resolve(path)?;
        // Filters run one at a time, so if an earlier filter generates this
        // input, others can reuse its path before or after it is read.
        let generated_by = resolved_outputs[..i]
            .iter()
            .rposition(|output| output == &input.path);
        for (j, output) in resolved_outputs.iter().enumerate() {
            if generated_by.is_some() && j != i && &input.path == output {
                continue;
            }
            // Erasing a symlink on the input path also breaks the path, even
            // if the target itself is outside the output directory.
            anyhow::ensure!(
                !input.path.starts_with(output)
                    && !output.starts_with(&input.path)
                    && !input.links.iter().any(|link| link.starts_with(output)),
                "output path {} overlaps input path {}",
                output.display(),
                path.display()
            );
        }
        paths.push(generated_by.map_or(input.path, |j| outputs[j].to_path_buf()));
    }
    Ok(paths)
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
