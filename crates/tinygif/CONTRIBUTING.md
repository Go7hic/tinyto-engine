# Contributing

Start with the [development guide](docs/development.md), the single entry point
for development workflows. Use it to select checks for your change instead of
treating one command as complete repository validation.

## Report a problem

Open an issue with a minimal reproducer for decoding, playback or compression
problems. Include the effort, quality target, enabled features and platform.
Share only inputs you have permission to redistribute; a generated fixture is
preferred. Keep individual-input timing separate from aggregate benchmark results.

## Validate your change

The repository contains the root `tinygif` core crate and a separate workspace
at `wasm/Cargo.toml`. Root commands using `--all` or `--all-features` do not cover
that WASM workspace.

Follow the development guide's checks for the affected scope. Core changes need
the relevant core checks. Changes affecting the WASM SDK or its core behavior
also need the [WASM checks](wasm/README.md#verification), including browser Worker tests
and native verification of the generated outputs. For documentation-only
changes, run `python3 scripts/check-docs.py`.

For encoder changes, preserve timing, transparency and continuous-loop playback,
and verify quality independently. Follow the [benchmark protocol](docs/benchmarking.md)
when reporting an optimization. Report quality, output bytes, CPU time and wall
time separately. Smaller files or lower CPU time do not prove lower wall time.
Retain failed cases and unsuccessful runs in the reported evidence.

State which checks ran locally, which passed in CI, and which ran on actual
devices. Name the revision, platform and browser where relevant, and list checks
you did not run. A configured CI job is not evidence of a passing run.

## Submit a change

Write documentation and commit subjects in English. Maintain existing translated
READMEs. Rewriting Git history requires separate
authorization. Tinyto consumes an explicitly pinned revision. Its maintainers
must explicitly update that downstream pin, including after an authorized history
rewrite. An upstream change alone does not update Tinyto.

## License and attribution

Contributions are submitted under the repository CLA (../../CLA.md) and AGPL-3.0-only / Commercial dual license
1.0.0. Preserve existing [third-party notices](THIRD_PARTY_NOTICES.md) and identify
any added external code or assets.
