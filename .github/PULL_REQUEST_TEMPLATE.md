## What this changes and why

<!-- One change per pull request. Say what was wrong or missing, and how this fixes it. -->

## Checklist

- [ ] `cargo fmt --all -- --check` passes.
- [ ] `cargo clippy --workspace --all-targets --locked -- -D warnings` passes.
- [ ] `cargo test --workspace --locked` passes.
- [ ] Every new or changed item has Rustdoc, and no dependency or `unsafe` code was added.
- [ ] The `bench` signature is unchanged, or: it changed from `<old>` to `<new>` because …
- [ ] For a change that can alter what the search visits: each such commit message ends with `Bench: N`, the `Nodes searched` total that `target/release/janus bench` prints for that commit's release build (docs/COMMANDS.md specifies the output). If it differs from the `depth` row of `oracle/golden/v1/bench-signature.txt`, that file is updated in the same commit.
- [ ] For a change to search or evaluation: the strength evidence (a paired-opening match with its result and interval) is linked below, as docs/STRENGTH_TESTING.md describes.

## Evidence

<!-- Test output, match results, measurements. "All tests pass" is not evidence; the log is. -->
