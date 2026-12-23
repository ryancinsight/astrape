# Astrape

Electromagnetic field-balance kernel for Atlas (Phase 0 vertical slice under ADR 0055 / ADR 0056).

## Architecture

- **Primal/dual Yee discretization:** `leto-ops` (`YeeCurl`) with PEC tangential-edge projection `P`.
- **Constitutive closure:** `proteus` (`OhmicMedium`, field-free per ADR 0055 R1).
- **Time integration:** `horae-time` (`PartitionedSystem`, `ReversiblePartitionedSystem`).
- **Typed quantities & scalars:** `aequitas` and `eunomia`.

No GPU backend or third-party array/parallel crate duplicates are permitted in Phase 0.

## Verification

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo doc --locked --no-deps
```
