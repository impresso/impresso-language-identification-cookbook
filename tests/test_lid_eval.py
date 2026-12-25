"""Check the evaluation of a run against labeled items."""

import bz2
import json
import sys

import pytest

from lib import impresso_lid_eval as lid_eval


def item(newspaper, number):
    return f"{newspaper}-1900-01-01-a-i{number:04d}"


@pytest.fixture
def evaluate_run(tmp_path, monkeypatch):
    def run(gold, predictions):
        truth = tmp_path / "gold.jsonl"
        truth.write_text(
            "".join(json.dumps({"id": i, "gold_lg": lg}) + "\n" for i, lg in gold)
        )
        root = tmp_path / "run"
        root.mkdir()
        for name, rows in predictions.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with bz2.open(path, "wt") as f:
                f.writelines(json.dumps({"id": i, "lg": lg}) + "\n" for i, lg in rows)
        out, errors = tmp_path / "scores.json", tmp_path / "errors.tsv"
        argv = ["eval", "--ground-truth", str(truth), "--run", str(root)]
        argv += ["--json", str(out), "--errors", str(errors)]
        monkeypatch.setattr(sys, "argv", argv)
        lid_eval.main()
        return json.loads(out.read_text()), errors.read_text()

    return run


def test_scores_and_coverage(evaluate_run, capsys):
    a, b = (lambda n: item("a", n)), (lambda n: item("b", n))
    gold = [(a(1), "de"), (a(2), "de"), (a(3), "lb"), (a(4), "fr"), (b(1), "fr")]
    gold += [(a(1), "de"), (a(9), "de"), (item("absent", 1), "de")]
    result, errors = evaluate_run(
        gold,
        {
            # Works with and without a provider directory; unlabeled items are ignored
            "BNL/a/a-1900.jsonl.bz2": [
                (a(1), "de"),
                (a(2), "lb"),
                (a(3), "lb"),
                (a(4), None),
                (a(5), "it"),
            ],
            "b/b-1900.jsonl.bz2": [(b(1), "fr")],
        },
    )
    assert (result["labeled"], result["evaluated"], result["missing"]) == (7, 5, 2)
    assert (result["without_language"], result["accuracy"]) == (1, 0.6)
    scores = {
        lang: (s["precision"], s["recall"]) for lang, s in result["languages"].items()
    }
    assert scores == {"de": (1.0, 0.5), "fr": (1.0, 0.5), "lb": (0.5, 1.0)}
    assert errors == f"{a(2)}\tde\tlb\n{a(4)}\tfr\tnone\n"
    assert "Evaluated 5 of 7 labeled items" in capsys.readouterr().out


def test_run_without_labeled_items_fails(evaluate_run):
    with pytest.raises(SystemExit, match="no labeled items"):
        evaluate_run([(item("a", 1), "de")], {})


def test_conflicting_labels_fail(evaluate_run):
    with pytest.raises(ValueError, match="Conflicting"):
        evaluate_run([(item("a", 1), "de"), (item("a", 1), "fr")], {})


def test_s3_listing_is_limited_to_the_run(monkeypatch):
    keys = ["l/v1/BNL/a/a-1900.jsonl.bz2", "l/v1/BNL/a/a-1900.jsonl.bz2.log.gz"]
    keys += ["l/v1/BNL/a/a-1901.jsonl.bz2", "l/v10/BNL/a/a-1900.jsonl.bz2"]
    monkeypatch.setattr(
        lid_eval,
        "yield_s3_objects",
        lambda bucket, prefix: (k for k in keys if k.startswith(prefix)),
    )
    assert lid_eval.find_prediction_files("s3://x/l/v1", {"a-1900"}) == [
        "s3://x/l/v1/BNL/a/a-1900.jsonl.bz2"
    ]
