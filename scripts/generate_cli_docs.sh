#!/usr/bin/env bash
# Generate the CLI reference pages in docs/cli/ from each binary's usage spec.
# A binary with subcommands gets a directory with an index page and a page per subcommand;
# the others get a single page.
# The index is renamed from index.md (hardcoded by usage) to README.md, so GitHub renders it in
# the directory listing.
#
# Requires the `usage` CLI (https://usage.jdx.dev), e.g. `cargo binstall usage-cli@7.6.1`.
# CI checks that the committed pages match the output of this script.
set -euo pipefail

cd "$(dirname "$0")/.."

single_page_bins=(
    zarrs_reencode
    zarrs_ome
    zarrs_validate
    zarrs_binary2zarr
)
multi_page_bins=(
    zarrs_filter
    zarrs_info
)
bins=("${single_page_bins[@]}" "${multi_page_bins[@]}")

cargo build --all-features $(printf -- '--bin %s ' "${bins[@]}")

# Start from scratch so pages for removed binaries or subcommands do not linger.
rm -rf docs/cli
mkdir -p docs/cli
for bin in "${single_page_bins[@]}"; do
    spec="$("target/debug/${bin}" __usage_spec__)"
    usage lint - <<<"${spec}"
    usage generate markdown -f - --out-file "docs/cli/${bin}.md" <<<"${spec}"
done
for bin in "${multi_page_bins[@]}"; do
    spec="$("target/debug/${bin}" __usage_spec__)"
    usage lint - <<<"${spec}"
    usage generate markdown -f - --multi --out-dir "docs/cli/${bin}" --url-prefix . \
        --template index=scripts/usage_index.md.tera <<<"${spec}"
    mv "docs/cli/${bin}/index.md" "docs/cli/${bin}/README.md"
done
