# Release Notes - v2.1.1

**Release Date:** 2026-12-15
**Tag:** v2.1.1
**Status:** Stable

## Overview

This patch release integrates `cookbook` v3.0.0 with lease-owned WIP locking,
retires the legacy standalone S3 lock helper scripts, adds an offline `make test`
suite (38 passing tests), fixes provider-specific LID system overrides (notably
empty `LANGIDENT_SYSTEMS_LIDS_EXTRA_KBR`), and includes the image-caption
language identification support merged since `v2.1.0`.

## Language Identification

- Added opt-in image caption language identification behind `--image-captions`,
  preserving trusted original caption language weighted by reliability, plus
  error handling in language identification and newspaper statistics aggregation.
- Fixed provider-specific extra LID system resolution in
  `configs/config-langidentocrqa_canonical-lid-ensemble_multilingual_v2-0-3.mk`:
  an explicitly empty provider variable (such as `LANGIDENT_SYSTEMS_LIDS_EXTRA_KBR`)
  now selects base classifiers only instead of falling back to
  `LANGIDENT_SYSTEMS_LIDS_EXTRA_DEFAULT`; `BL` and `BNF` explicitly use the
  default extra system.
- `RUN_VERSION_LANGIDENT` is unchanged (`v2-0-3`).

## Orchestration

- Updated the `cookbook` submodule to `v3.0.0`, adopting `IMPRESSO_WIP_ID`
  lease ownership verification on upload, conditional release, and read-only
  readiness checks.
- Removed the retired standalone lock scripts:
  `scripts/check_ensemble_year_ready.py`,
  `scripts/check_stage1_newspaper_ready.py`,
  `scripts/manage_s3_wip.py`, and
  `scripts/s3_pipeline_support.py`.
- Added the `make test` phony target and offline regression test suite under
  `tests/` (`test_canonical_inputs.py`, `test_lid_recipes.py`,
  `test_provider_config.py`).
- Updated `README.md` and `RELEASE_PROCESS.md` for cookbook v3.0.0 and the
  offline test workflow.

## Dependencies and Models

- Updated `boto3` and `botocore` to `1.43.117` in `Pipfile`, `Pipfile.lock`,
  and `requirements.txt`.
- Updated `cryptography` (`51.0.1`), `setuptools` (`84.2.1`), and `s3transfer`
  (`0.19.4`).
- Pinned `impresso-pipelines` to commit `20945d80cd3867f08fa14c42e229d8c726dc40ba`.
- Added `pytest` (`>=8,<10`) as a dev dependency in `Pipfile`.

## Compatibility and Migration

- No S3 output schema or `RUN_ID_LANGIDENT` changes; existing processed outputs
  remain compatible.
- Before deploying to distributed workers, drain old workers and upgrade all
  writers together to `cookbook` v3.0.0 (see `cookbook/RELEASE_NOTES_v3.0.0.md`).

## Validation

- Ran offline test suite (`make test`): 38 passed.

## Known Issues

- None.

## Links

- Repository: https://github.com/impresso/impresso-language-identification-cookbook
