# Review plan for #44: native wheel builds and release policy

Status: proposed plan for human approval before implementation.

Source: [Issue #44](https://github.com/GRID4EARTH/healpix-compress/issues/44). Assessment base: `5c15b9e76b3b9fa71cd174eee3afec62c4b233ed`.

Recommended review order: 3 of 4. Wheel packaging can be reviewed independently. Scope triage for #15 can be quick, while its implementation follows an approved compatibility decision.

## Current relevance

Optional native kernels and Python/native tests already exist. The current PyPI workflow builds the main Python distribution, while rust/Cargo.toml still declares native version 0.1.0. This issue concerns distribution and release engineering, not rewriting native kernels. The supported bitwise-agreement contract depends on platform and BLAS implementation.

## Proposed scope

Prepare native wheel builds and installation validation under an approved platform/version policy. Preserve the Python fallback. Keep actual PyPI publication and trusted-publisher configuration outside the implementation validation step until explicitly approved.

## Decisions requiring human approval

- Choose synchronized main/native versions or independent versions, and define how release tags map to native build metadata.
- Approve target operating systems, CPU architectures, minimum Python version and ABI coverage; start with Linux x86_64 if that is the accepted support boundary.
- Define numerical acceptance per platform: byte/bit equality only where guaranteed, and justified numerical tolerances elsewhere.
- Approve package ownership, release gating and trusted-publishing setup separately before an actual publication.

## Proposed changes

- Add a wheel-build workflow using maturin and the approved matrix, with artifact checks and clean-environment install tests.
- Verify native import and actual codec dispatch so native tests cannot pass solely by silently falling back to Python.
- Align README, installation guidance and caveats with the approved support matrix and numerical guarantees.
- Preserve installation without the optional native package and HCC_NATIVE=0 behavior. Reuse the current kernel implementation.

## Proposed tests and acceptance criteria

- Install each built wheel in a clean environment without a Rust compiler and verify its supported Python/ABI tags.
- Exercise native dispatch, Python-only installation and HCC_NATIVE=0, including real codec round-trips.
- Compare native and reference encode/decode paths for approved dtypes, shapes, masks and predictor sizes, under the stated platform-specific contract.
- Check package versions against the approved tag policy and ensure release artifacts contain the expected module and metadata.
- Validate workflows through build artifacts rather than a live PyPI publication. Do not weaken existing equality assertions to cover unsupported platforms without an explicit numerical decision.

## Likely affected files

.github/workflows/; rust/pyproject.toml and rust/Cargo.toml; README.md; docs/installation.rst and docs/caveats.rst; existing native tests and clean-install checks.

## Implementation prompt after approval

> Implement the wheel-build and validation plan for #44 only after the version, platform and numerical contracts are approved. Reuse native kernels and current tests. Build wheel artifacts, install them without Rust in clean environments, verify native dispatch and Python fallback, and enforce the approved platform-specific comparison contract. Align English documentation with the actual guarantees. Prepare publication configuration for review, but do not publish packages, grant new access or change release policy without explicit approval.

## Common execution instructions

> Work in GRID4EARTH/healpix-compress. Read repository instructions and refresh the issue and related PRs. Start from the approved base. Implement only decisions approved by humans. Preserve public API, defaults and existing readable streams unless an explicit change is approved. Present unresolved choices before implementing dependent changes. Use small deterministic tests and independent numerical or format references. Report actual checks and limitations; do not replace failing assertions with skips or loosen tolerances to hide defects. Prepare a draft implementation PR. Do not close issues, merge PRs, publish packages or change production stores.

## Review decision

- [ ] Remaining scope and expected behavior approved
- [ ] Proposed changes approved
- [ ] Tests and acceptance criteria approved
- [ ] Compatibility and dependencies approved
- [ ] Outstanding decisions resolved

Owner: to be assigned. Decision: approve, amend or defer.

This planning PR adds documentation only. Proposed tests are not claimed as implemented or executed. No issue closure or merge is requested.

## Implementation update

Implemented the non-publishing Linux x86_64 wheel build and clean-install checks.
Preserved the existing independent native version (0.1.0); synchronized release
versions and PyPI trusted publishing remain unresolved and are not enabled.
The user subsequently authorized implementation, review and merge.
