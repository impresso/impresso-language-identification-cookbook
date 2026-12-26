# Same options as v2-0-3, but rare languages that were not verified become "und".
#
# The languages in LANGIDENT_REGULAR_LANGUAGES_OPTION are always kept. Other languages
# are kept only for the newspapers and years in verified_rare_languages.json.
RUN_VERSION_LANGIDENT ?= v2-0-5

LANGIDENT_REGULAR_LANGUAGES_OPTION ?= de fr lb en it nl la es pt cy
LANGIDENT_VERIFIED_RARE_LANGUAGES_OPTION ?= configs/verified_rare_languages.json

include configs/config-langidentocrqa_canonical-lid-ensemble_multilingual_v2-0-3.mk
