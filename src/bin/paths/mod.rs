use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};

// The output and intermediate filter inputs may not exist yet. Resolve symlinks
// in the existing part of the path before comparing whole path components.
fn resolve(path: &Path) -> io::Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    let mut existing = absolute.as_path();
    let mut tail = Vec::new();
    while !existing.try_exists()? {
        tail.push(existing.file_name().ok_or(ErrorKind::NotFound)?);
        existing = existing.parent().ok_or(ErrorKind::NotFound)?;
    }
    let mut resolved = existing.canonicalize()?;
    resolved.extend(tail.into_iter().rev());
    Ok(resolved)
}

/// Check all paths before clearing any output. Filters can read an earlier
/// output, but a later filter must not erase data an earlier one still needs.
pub(super) fn check<'a>(
    pairs: impl IntoIterator<Item = (&'a Path, &'a Path)>,
) -> anyhow::Result<()> {
    let pairs = pairs
        .into_iter()
        .map(|(input, output)| Ok((std::path::absolute(input)?, resolve(output)?)))
        .collect::<io::Result<Vec<_>>>()?;
    for (i, (path, _)) in pairs.iter().enumerate() {
        let input = resolve(path)?;
        // Erasing a parent of a symlink also breaks reads through the link,
        // even if the target itself is outside the output directory.
        let parents = path
            .ancestors()
            .skip(1)
            .map(resolve)
            .collect::<io::Result<Vec<_>>>()?;
        for (j, (_, output)) in pairs.iter().enumerate() {
            if j < i && &input == output {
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
