# Test run for language identification and OCRQA on KBR staging canonical data.
# Based on v2-0-3, scoped to KBR/* in 111-canonical-staging, writing to
# 114-canonical-processed-staging, and excluding Luxembourgish (lb) for KBR/.
#
# Usage:
#   make collection \
#     CFG=configs/config-langidentocrqa_canonical-lid-ensemble_multilingual_v2-0-3-kbr-staging.mk

NEWSPAPER_FNMATCH ?= KBR/*

S3_BUCKET_CANONICAL ?= 111-canonical-staging
S3_BUCKET_LANGIDENT_STAGE1 ?= 114-canonical-processed-staging
S3_BUCKET_LANGIDENT ?= 114-canonical-processed-staging

RUN_VERSION_LANGIDENT ?= v2-0-3

# Exclude Luxembourgish (lb) predictions for KBR/ in addition to v2-0-3 defaults.
LANGIDENT_ENSEMBLE_EXCLUDE_LB_OPTION ?= BCUL/ BL/ BNF/ FedGaz/ KBR/ LeTemps/ NZZ/ RTS/ SNL/ SWA/ SWISSINFO/ SUB/

include configs/config-langidentocrqa_canonical-lid-ensemble_multilingual_v2-0-3.mk
