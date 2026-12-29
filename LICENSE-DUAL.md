# tinyto-engine Dual Licensing

All crates in `tinyto-engine` (`crates/*`, `tinygif`, `tinyimg`, `tinymedia/hevc`, `tinyto`, `tinyto-ffi`, `tinyto-wasm`) are dual-licensed under **AGPL-3.0-only** and a **Commercial License**.

## 1. Open Source License: GNU AGPL v3.0 (`AGPL-3.0-only`)

You may use, modify, and distribute these engines free of charge under the terms of the **GNU Affero General Public License, version 3.0 only (`AGPL-3.0-only`)**, whose full text is in [LICENSE](./LICENSE).

Under `AGPL-3.0-only`:

- Applications that link or embed these engines must make their complete corresponding source code available under `AGPL-3.0-only`.
- Network services, SaaS products, and APIs that allow users to interact with these engines over a network must also make the complete corresponding source code of the service available under `AGPL-3.0-only`.

## 2. Commercial License

If you wish to embed `tinyto-engine` in proprietary software, closed-source apps, SDKs, or commercial cloud/SaaS services without the copyleft obligations of `AGPL-3.0-only`, a **Commercial License** is available from the copyright holder.

- Commercial licensing inquiries: `<licensing-contact-to-be-configured>`
- Every third-party production dependency used by `tinyto-engine` is audited by `scripts/check-licenses.py` under permissive licenses (`MIT`, `Apache-2.0`, `BSD`, `ISC`, `Zlib`, `0BSD`, `Unlicense`, `MPL-2.0`) with zero third-party GPL/LGPL/AGPL dependencies, enabling clean commercial sublicensing.

## Scope

This dual-license applies exclusively to the open-source compression engine crates in this repository. Proprietary desktop applications, CLI hosts, and hosted services built on top of `tinyto-engine` are licensed separately and are not covered by `AGPL-3.0-only`.
