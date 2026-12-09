# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| Latest release | Yes |

## Reporting a Vulnerability

Do not disclose vulnerabilities in public issues, discussions, or pull requests.
Use one of these private channels:

1. [GitHub Private Vulnerability Reporting](https://github.com/radoxv/kernels/security/advisories/new).
2. Email `rad-ox@users.noreply.github.com` with `[SECURITY] kernels` in the subject.

Include the affected version, OS and architecture, V version (`v version`),
a minimal reproduction, and the impact and conditions needed to trigger it.

## Security Model and Verification

- **Minimal acyclic dependencies.** All 10 modules depend exclusively on
  `radoxv/base`, `radoxv/memory`, pinned V `vlib` (`.v-version`), and platform
  C ABI, enforced by `python3 tools/check_imports.py`.
- **Non-cryptographic PRNG boundary.** `kernels.random` provides reproducible
  simulation PRNGs (`pcg32_v1`, `xoshiro256ss_v1`) only and must never be used
  for cryptographic keys, nonces, tokens, or authentication secrets.
- **Fail-closed defaults and policy separation.** Zero values (`Struct{}`,
  `.unset`), NaN/Inf policy violations, integer/decimal overflow, currency and
  dimension mismatches, invalid UTF-8 sequences, and out-of-bounds ranges fail
  closed rather than falling back to hidden defaults.
- **ISA & manual-memory safety.** CPU dispatch verifies both CPUID/HWCAP and OS
  register-save state (XCR0/XSAVE) without translation-unit-wide ISA flags.
  `make lsan` verifies 0 leaks/ASan/UBSan findings under `-gc none`, and
  `vlint` enforces `VL001`–`VL046` including `VL007`, `VL012`, `VL045`, and
  `VL046`.
- **Offline verification.** The Makefile exports
  `V_C_ERROR_BUG_REPORT_DISABLED=1` so V compiler checks do not send compile
  snippets externally. `make bridge-provenance` checks the vendored MIT DRIFT V
  bridge against `tools/drift/bridges/drift_v/PROVENANCE.sha256`.
