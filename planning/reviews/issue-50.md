# Review plan for #50: float32 radiance quantization with hcc-uint16-jxl

Status: proposed plan for human approval before implementation.

Source: [Issue #50](https://github.com/GRID4EARTH/healpix-compress/issues/50). Assessment base: `5c15b9e76b3b9fa71cd174eee3afec62c4b233ed`.

Recommended review order: 1 of 4. Wheel packaging can be reviewed independently. Scope triage for #15 can be quick, while its implementation follows an approved compatibility decision.

## Current relevance

The issue's measurements predate v0.5.0. Generic codec naming and explicit out-of-range handling have since shipped in PR #46. Quantization guidance, treatment of negative resampled values, and the scope of possible float32 support remain open. The benchmark covers a limited dataset and does not establish universal settings.

## Proposed scope

Reframe the issue around the remaining scientific and API choices. Use hcc-uint16-jxl and hcc-uint16-jxl-pyramid consistently. Reuse from_cf, value_range and out_of_range where their existing contracts apply. Do not reimplement delivered functionality or silently change codec defaults.

## Decisions requiring human approval

- Define an absolute or uncertainty-relative error budget for each physical variable and specify whether it concerns maximum error, RMS error, bias, or a combination.
- Choose a fixed quantization step, an uncertainty-derived step or an adaptive policy. Approve any policy per variable rather than copying reflectance settings to radiance or temperature.
- Choose how to handle negative values and representable-range overflow: a suitable signed mapping/offset, explicit rejection, or explicitly accepted clipping. A warning is not a scientific justification for clipping.
- Clarify whether a requested float32 path means bitwise-lossless storage or controlled lossy compression. Do not promise lossless float32 from a 16-bit quantization grid.

## Proposed changes

- Refresh the examples for v0.5.0 and express Q/O consistently with x=(DN+O)/Q and the CF conversion helper.
- Provide a reproducible benchmark/report using the approved variables, masks and error budgets, with compression size, encode/decode time and peak memory.
- Document the selected settings and limits. Propose a new codec or API only if approved requirements cannot be met by the current implementation.

## Proposed tests and acceptance criteria

- Test the chosen mappings at the finite range endpoints and just outside them; exercise warn, raise and clip modes and negative values with a suitable mapping.
- Verify NaN masks for full, sparse and all-NaN chunks, and leading axes with different masks per row.
- For non-clipped finite values, verify the approved fixed-step error bound, separately accounting for floating-point rounding and resampling error.
- Compare single-layer and pyramid codecs at equal reconstruction error, including small and larger power-of-four chunks. Assess maximum error, RMS error and bias against independent input/reference data.
- Retain existing no-regression checks for stored metadata and streams. Clearly separate measured results from expectations and theoretical bounds.

## Likely affected files

README.md; hcc/compression/uint16_jxl.py; hcc/compression/uint16_jxl_pyramid.py; their codec wrappers and tests; benchmark scripts only where required.

## Implementation prompt after approval

> Refresh #50 against v0.5.0 and implement only the quantization and data-handling decisions explicitly approved in this plan. Reuse the current mapping and range APIs. Add the approved deterministic range, NaN, batch and error-bound tests, then benchmark representative data at equal error. Report actual measurements and remaining limits. If new float32 support requires a distinct codec or format, propose that separately before implementing it. Keep all names, comments, documentation and PR text in English.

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

The user authorized implementation, review and merge, and selected Sentinel-2
10 m data. Added a reproducible evaluation CLI and deterministic mask, range,
fixed-step and signed-grid tests. Fixed premature float32 rounding during
quantization; some near-boundary samples change by one DN with no format change.
Updated executable examples to the current codec names, retaining registered
legacy aliases for existing stores. Real pre-codec data and scientific budgets
must be extracted from the supplied Overleaf document before adoption decisions.
