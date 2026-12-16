# Release checklist

1. Verify the pinned V version (`.v-version`, `tools/v-commit`), `radoxv/base` and `radoxv/memory` tags (CI `v_deps`), and DRIFT revision (`tools/drift/revision`). Run `make check` and confirm native CI passes on Linux and Windows.
2. Verify all 11 DRIFT contracts are owner-approved, current, and green (`make drift-check`, `make drift-gate`) and bridge checksums pass (`make bridge-provenance`).
3. Review API compatibility, `v.mod` / `kernels.version` parity, the semantic lint policy in `vlint.toml`, and `CHANGELOG.md`. Never claim cryptographic security for `kernels.random`, certified functional safety, or hardware side-channel guarantees from test results.
4. Run `make package` and verify both inner and outer `SHA256SUMS` manifests from `.build/dist` (confirming `cpu/cpu_probe.h`, `bits/bits_simd.h`, `bytes/bytes_simd.h`, `edit/edit_simd.h`, `kernels_f64_simd.h`, and `arith/arith_simd.h` are packaged alongside all `.v` sources, and verifying an isolated unpacked-tarball consumer build under GCC) before creating the annotated tag and publishing release artifacts.
