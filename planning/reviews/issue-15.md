# Review plan for #15: narrow scope to remaining DCT subcodec composition

Status: proposed plan for human approval before implementation.

Source: [Issue #15](https://github.com/GRID4EARTH/healpix-compress/issues/15). Assessment base: `5c15b9e76b3b9fa71cd174eee3afec62c4b233ed`.

Recommended review order: 4 of 4. Wheel packaging can be reviewed independently. Scope triage for #15 can be quick, while its implementation follows an approved compatibility decision.

## Current relevance

The original broad request is substantially implemented: HccDecomposeCodec already accepts separate downsampled/residual pipelines, HccGradDctCodec composes with those pipelines, and tests cover configuration and Zarr-array round-trips. PR #17 delivered this architecture and PR #31 fixed array-configuration evolution. HccDctCodec still directly packs its extracted components and retains a codec-pipeline TODO.

## Proposed scope

Propose narrowing the existing issue to the remaining HccDctCodec component-pipeline integration and any specifically demonstrated composition gaps. Do not restart the implemented decomposition framework. This PR only proposes the revised scope; it does not edit or close the issue.

## Decisions requiring human approval

- Approve a revised scope/title such as 'Support configurable subcodec pipelines for remaining DCT components'. Record delivered functionality as background rather than outstanding work.
- Identify the exact remaining components to expose and their array shapes/dtypes, including coefficients/parameters and positions where applicable.
- Choose a compatible metadata and configuration representation, supported pipeline ordering and default component pipelines.
- Define backward-reading requirements and whether new writes need a format version or opt-in configuration. Approve any general typed-subarray features separately if still required.

## Proposed changes

- Add a focused scope note identifying delivered and remaining work, with links to existing implementation and tests.
- After approval, extend only the remaining DCT component handling using existing pipeline/scalar/packing helpers where their contracts fit.
- Preserve reading of existing DCT streams and existing metadata/default behavior unless a migration is explicitly approved.
- Document component shapes, dtypes, ordering, configuration serialization and failure behavior in English.

## Proposed tests and acceptance criteria

- Retain HccDecomposeCodec and HccGradDctCodec coverage; add focused tests only for demonstrated remaining gaps.
- Test configurable DCT component pipelines, to_dict/from_dict round-trips and a real Zarr-array path that evolves the codec.
- Compare reconstructed results under explicitly lossless component pipelines against a suitable reference; isolate any intentional lossy-pipeline error budget.
- Read pinned existing-format fixtures and test mixed/default/custom configurations, dtype/endianness, component lengths and invalid pipelines.
- Reject malformed or truncated framing clearly. Do not require byte-identical new streams unless the approved compatibility contract requires it.

## Likely affected files

hcc/codecs/dct.py; hcc/codecs/packing.py and hcc/codecs/decompose.py helpers only if needed; hcc/tests/test_codec_dct.py; packing tests; English configuration documentation.

## Implementation prompt after approval

> First present the narrowed scope of #15 for human approval, explicitly recognizing the implemented decomposition and residual subcodec support. Once approved, implement only the remaining DCT component-pipeline integration and demonstrated gaps using existing helpers where appropriate. Preserve the approved metadata/default/backward-reading contract. Add focused configuration, component, real-Zarr and existing-stream regression tests. Do not rewrite the implemented framework, edit the issue's scope automatically, or close the issue. Keep all comments and review material in English.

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

The user authorized implementation, review and merge after this plan.
Added opt-in pipelines for mean, scale, quantization and positions. None
preserves the original configuration and format. New metadata is explicit;
older readers require an upgrade only for arrays opting in. Added legacy
fixture, configuration, real-Zarr, endianness and malformed-framing tests.
No issue title or scope has been edited; the decomposition framework is reused.
