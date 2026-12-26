"""Tests for replacing unverified rare languages by "und"."""

import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter, defaultdict

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))

from impresso_ensemble_lid import (
    ImpressoLanguageIdentifierEnsemble,
    project,
    read_verified_rare_languages,
)

VERIFIED = [{"lg": "hu", "newspaper": "LLE", "first_year": 1957, "last_year": 1957}]
CONFIG = "configs/config-langidentocrqa_canonical-lid-ensemble_multilingual_v2-0-5.mk"


def ensemble(regular=("de", "fr")):
    result = object.__new__(ImpressoLanguageIdentifierEnsemble)
    result.regular_languages = set(regular)
    result.verified_rare_languages = VERIFIED
    result.stats = defaultdict(Counter)
    return result


def item(lg, newspaper="LLE", year="1957"):
    return {
        "id": f"{newspaper}-{year}-01-15-a-i0001",
        "newspaper": newspaper,
        "year": year,
        "lg": lg,
        "lg_decision": "voting",
        "langid": [{"lang": lg, "prob": 1.0}],
    }


@pytest.mark.parametrize(
    "content_item,expected",
    [
        (item("fr"), "fr"),
        (item("hu"), "hu"),
        (item("hu", year="1956"), "und"),
        (item("hu", year="1958"), "und"),
        (item("hu", newspaper="GDL"), "und"),
        (item("fi"), "und"),
        (item(None), None),
    ],
)
def test_only_verified_rare_languages_are_kept(content_item, expected):
    assert ensemble().replace_unverified_language(content_item)["lg"] == expected


def test_images_without_language_are_unchanged():
    image = {"id": "x-1900-01-01-a-i0001", "tp": "img"}
    assert ensemble().replace_unverified_language(dict(image)) == image


def test_nothing_changes_without_regular_languages():
    assert ensemble(()).replace_unverified_language(item("fi")) == item("fi")


def test_replaced_language_stays_traceable():
    lid = ensemble()
    result = project.input(lid.replace_unverified_language(item("fi"))).first()
    assert (result["lg"], result["lg_decision"]) == ("und", "voting")
    assert result["systems"]["langid"][0]["lang"] == "fi"
    assert lid.stats["lg_replaced"] == {"fi": 1}


@pytest.mark.parametrize(
    "change", [{"last_year": 1900}, {"first_year": "1957"}, {"extra": 1}]
)
def test_malformed_entries_are_refused(tmp_path, change):
    path = tmp_path / "verified.json"
    path.write_text(json.dumps([{**VERIFIED[0], **change}]))
    with pytest.raises(ValueError):
        read_verified_rare_languages(str(path))


def test_config_and_verified_list():
    script = (
        "show:;@echo $(RUN_VERSION_LANGIDENT)"
        " $(LANGIDENT_VERIFIED_RARE_LANGUAGES_OPTION)"
        " $(LANGIDENT_REGULAR_LANGUAGES_OPTION)"
    )
    output = subprocess.run(
        [os.getenv("TEST_MAKE", "make"), "-sf", CONFIG, f"--eval={script}", "show"],
        cwd=ROOT,
        env={"PATH": os.environ["PATH"]},
        text=True,
        capture_output=True,
        check=True,
    ).stdout.split()
    version, path, *regular = output
    assert version == "v2-0-5"
    assert {"de", "fr", "lb", "en", "it", "nl"} <= set(regular)
    entries = read_verified_rare_languages(str(ROOT / path))
    assert entries and not {e["lg"] for e in entries} & set(regular)


def test_recipe_passes_the_options():
    recipe = (ROOT / "cookbook/processing_langident.mk").read_text()
    recipe = recipe[recipe.index("lib/impresso_ensemble_lid.py \\") :]
    assert "--regular-languages $(LANGIDENT_REGULAR_LANGUAGES_OPTION)" in recipe
    assert (
        "--verified-rare-languages $(LANGIDENT_VERIFIED_RARE_LANGUAGES_OPTION)"
        in recipe
    )
