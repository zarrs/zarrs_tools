#!/usr/bin/env bash
# Generate the CLI reference pages in docs/cli/ from each binary's usage spec.
#
# Requires the `usage` CLI (https://usage.jdx.dev), e.g. `cargo binstall usage-cli@7.6.1`.
# CI checks that the committed pages match the output of this script.
set -euo pipefail

cd "$(dirname "$0")/.."

bins=(
    zarrs_reencode
    zarrs_filter
    zarrs_ome
    zarrs_info
    zarrs_validate
    zarrs_binary2zarr
)

cargo build --all-features $(printf -- '--bin %s ' "${bins[@]}")

mkdir -p docs/cli
for bin in "${bins[@]}"; do
    spec="$("target/debug/${bin}" __usage_spec__)"
    usage lint - <<<"${spec}"
    usage generate markdown -f - --out-file "docs/cli/${bin}.md" <<<"${spec}"
done
