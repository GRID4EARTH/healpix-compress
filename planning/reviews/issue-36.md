# Review plan for #36: recursive hcc-uint16-jxl-pyramid evaluation

Status: proposed plan for human approval before implementation.

Source: [Issue #36](https://github.com/GRID4EARTH/healpix-compress/issues/36). Assessment base: `5c15b9e76b3b9fa71cd174eee3afec62c4b233ed`.

Recommended review order: 2 of 4. Wheel packaging can be reviewed independently. Scope triage for #15 can be quick, while its implementation follows an approved compatibility decision.

## Current relevance

The current documented hcc-uint16-jxl-pyramid serializer has two layers. Deeper recursion was discussed as an extension; this issue must not assume a production recursive format already exists. Stand-in-data estimates need confirmation on real pre-codec PSF-resampled chunks.

## Proposed scope

First define and measure a recursive candidate against the existing two-layer codec plus separately stored derived levels. Keep any prototype isolated. Production format changes and reader integration require a separate explicit approval after evaluating the evidence.

## Decisions requiring human approval

- Approve representative products, variables, chunks and the finest/coarsest levels; select how missing samples contribute to parent means.
- Choose whether the coarse base is lossless on the chosen DN lattice or quantized under an approved error budget.
- Define error limits at every returned level and whether parent values mean pre-compression averages or averages of decoded children.
- Set the size, latency and access-cost criteria for adopting recursion. If adopted, approve stream versioning, compatibility and coarse-level access semantics with downstream readers.

## Proposed changes

- Build a reproducible evaluation harness comparing the complete stored multiresolution product at matched per-level error, not only its finest stream.
- Evaluate a versioned recursive prototype without modifying default encoding or replacing existing stores.
- Produce a decision report covering size, errors, encode/decode cost, partial access, NaN behavior and downstream reader requirements.

## Proposed tests and acceptance criteria

- Use deterministic constant, smooth, noisy and edge fields plus real PSF-resampled chunks; cover NaN holes, swath edges, all-NaN and one-valid-cell cases.
- Check level shapes, parent aggregation, masks and reconstruction error at each level against independently computed references.
- Test coarse-level access, truncated/corrupt input handling and rejection of unsupported versions if a prototype stream is introduced.
- Include all levels and framing/metadata overhead in size comparisons; measure actual bytes read and latency for coarse requests.
- Preserve reading of existing two-layer streams; validate any new downstream reader support separately before adoption.

## Likely affected files

An isolated evaluation/prototype module and benchmark scripts; hcc/compression/uint16_jxl_pyramid.py and codec tests only after the corresponding format decisions are approved.

## Implementation prompt after approval

> Reframe #36 as a decision on a recursive extension to hcc-uint16-jxl-pyramid. Build the approved benchmark and isolated prototype, use real pre-codec chunks, and compare complete multilevel storage at matched per-level errors. Validate aggregation, NaNs, level access and stream robustness against independent references. Present measured adoption criteria and compatibility requirements. Do not change the production format, defaults, stored products or downstream readers until humans approve the resulting proposal. Keep all material in English.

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

The user authorized implementation, review and merge and selected Sentinel-2
10 m products. Added a private recursive prototype, using finite-child original
means, reconstructed-parent least-squares predictions, a DN-grid base and explicit
per-level masks. Added complete-product comparisons and prefix-read accounting.
Deterministic tests cover aggregation, errors at each level, missing samples,
version rejection, checksums and truncation. Fixed the existing one-cell
single-layer decode shape regression exposed by a depth-zero coarse base.
No production format or codec registration changes. Actual PSF chunks and
approved scientific budgets remain necessary before adoption. Overleaf access
was authorized but the anonymous project link returned restricted access.
