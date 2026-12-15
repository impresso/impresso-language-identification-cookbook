"""Check the classifier selection used by all three canonical LID stages."""

import os
from pathlib import Path
import subprocess

import pytest


CONFIG = "configs/config-langidentocrqa_canonical-lid-ensemble_multilingual_v2-0-3.mk"
BASE = ["langid", "wp_ft", "lingua"]
DEFAULT = BASE + ["impresso_langident_pipeline"]


@pytest.mark.parametrize(
    "args,expected",
    [
        (["NEWSPAPER=KBR/nieuwegids"], BASE),
        (["PROVIDER=KBR", "NEWSPAPER=soir"], BASE),
        (["NEWSPAPER=RTS/ana_media"], DEFAULT),
        (
            ["NEWSPAPER=BNL/luxwort"],
            BASE + ["impresso_ft", "impresso_langident_pipeline"],
        ),
        (["NEWSPAPER=OTHER/title"], DEFAULT),
    ],
)
def test_canonical_classifiers(args, expected):
    result = subprocess.run(
        [
            os.getenv("TEST_MAKE", "make"),
            "-sf",
            CONFIG,
            "--eval=show:;@echo $(LANGIDENT_SYSTEMS_LIDS_OPTION)",
            "show",
            *args,
        ],
        cwd=Path(__file__).resolve().parents[1],
        env={"PATH": os.environ["PATH"]},
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.split() == expected
