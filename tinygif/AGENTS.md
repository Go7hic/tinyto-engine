# tinygif collaboration guidelines

Read the [development guide](docs/development.md) and
[contribution guide](CONTRIBUTING.md) first. The development guide is the source
of truth for commands, validation scope, and delivery steps.

- `src/` contains the standalone Rust engine. `wasm/` is a separate Cargo
  workspace. Root commands using `--all` do not cover the WASM SDK.
- This repository owns the engine, WASM library, and tests. Tinyto owns the web
  UI, application integration, and downstream dependency pin.
- When using ystack, start with `explore`, assign bounded `implement` work,
  cross-review with `review`, then let the lead `verify` and converge the docs.
  Handle small changes directly and avoid overlapping writes. ystack is optional;
  contributors do not need it to build or validate the project.
- Check the branch, working tree, and worktrees before editing. Preserve user
  changes and other sessions' work. Isolate concurrent work in separate branches
  or worktrees.
- Match validation to the change. Check links for documentation changes. Verify
  playback, quality, bytes, and timing for algorithm changes. Run real browser
  Workers and verify their outputs for changes affecting WASM.
- Report quality, file size, CPU time, and wall time separately. Retain failures
  and record the toolchain, inputs, settings, and revision. Compilation, CI
  configuration, and passing runtime checks are distinct evidence.
- The current WASM SDK is single-threaded per instance. Multiple instances can
  process different files; this does not make one file's compression multithreaded.
  Confirm new capabilities in both source and runtime behavior.
- Update the relevant README or SDK guide when current behavior changes. Put
  measurements in dated delivery records. Preserve historical measurements and
  their original context. Keep raw logs in `.validation/`.
- Write project documentation and commit subjects in English. Maintain existing
  translated READMEs and match the user's language in chat. Historical records
  retain their original language unless a task explicitly requests translation.
- Preserve the project license and existing third-party notices. Identify the license
  of added external code or assets. Do not copy or mirror reference compressors'
  implementations.
- Commit, merge, or push within the current task's existing authorization.
  History rewrites, force-pushes, and releases require separate explicit approval.
