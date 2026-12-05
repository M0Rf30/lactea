# Releases

Versions, `CHANGELOG.md` and crates.io publishing are driven by [release-plz](https://release-plz.dev)
from conventional commits. Merging its release PR tags `vX.Y.Z`; the tag builds the app and the C
library for Linux, Windows and macOS (`.github/workflows/release.yml`) and attaches the archives,
`SHA256SUMS` and the version's `CHANGELOG.md` section to the GitHub release.

To dry-run the Linux packaging step on an existing `cargo build --release -p lactea-app -p lactea-capi`, use
`scripts/release_package.sh linux`. See also [`CONTRIBUTING.md`](../../CONTRIBUTING.md).
