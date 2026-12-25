"""Trusted original language for content items without LID predictions."""

import json
import sys

import pytest

from lib import impresso_ensemble_lid as ensemble_lid


@pytest.fixture
def decide(tmp_path, monkeypatch):
    """Run the CLI on a single item and return its decision."""
    monkeypatch.setattr(ensemble_lid, "get_s3_client", lambda: None)
    monkeypatch.setattr(ensemble_lid, "setup_logging", lambda *args, **kwargs: None)

    def run(*args, overall=0.94, support=0.95, orig_lg="lb", predictions=None):
        stats = {
            "newspaper": "x",
            "dominant_language": "de",
            "overall_orig_lg_support": overall,
            "lg_support": {"orig_lg": {"lb": support}, "langid": {"de": 0.9}},
            "lid_distributions": {"ensemble": {"de": 0.6, "lb": 0.4}},
        }
        item = {"id": "x-1900-01-01-a-i0001", "tp": "ar", "len": 21}
        item |= {"orig_lg": orig_lg, "alphabetical_ratio": 0.8}
        if predictions:
            item |= {"langid": predictions, "len": 500}
        infile = tmp_path / "BNL" / "x-1900.jsonl"
        infile.parent.mkdir()
        infile.write_text(json.dumps(item))
        (tmp_path / "stats.json").write_text(json.dumps(stats))
        outfile = tmp_path / "out.jsonl"
        argv = ["ensemble", "-i", str(infile), "-o", str(outfile), "--lids", "langid"]
        argv += ["-C", str(tmp_path / "stats.json"), *args]
        monkeypatch.setattr(sys, "argv", argv)
        ensemble_lid.main()
        result = json.loads(outfile.read_text())
        return result["lg"], result["lg_decision"]

    return run


DOMINANT = ("de", "dominant-by-lowvote")
FALLBACK = "--orig-lg-fallback"


def test_off_by_default(decide):
    assert decide() == DOMINANT


def test_trusted_original_language_is_used(decide):
    assert decide(FALLBACK) == ("lb", "voting")


@pytest.mark.parametrize(
    "case", [{"overall": 0.7}, {"overall": None}, {"support": 0.7}, {"orig_lg": None}]
)
def test_untrusted_or_missing_original_language_is_not_used(decide, case):
    assert decide(FALLBACK, **case) == DOMINANT


@pytest.mark.parametrize(
    "restriction", [("--exclude-lb", "BNL/"), ("--admissible-languages", "de", "fr")]
)
def test_language_restrictions_apply(decide, restriction):
    assert decide(FALLBACK, *restriction) == DOMINANT


def test_predictions_take_precedence(decide):
    predictions = [{"lang": "de", "prob": 0.9}]
    assert decide(FALLBACK, predictions=predictions) == ("de", "all")
