#!/usr/bin/env python3
"""
Evaluate the final language decisions of a run against manually labeled items.

The ground truth is a JSONL file with the properties ``id`` and ``gold_lg``. The
predictions are the ``NEWSPAPER-YEAR.jsonl.bz2`` files of the ensemble stage, found
anywhere below an S3 prefix or a local directory. Only files for newspaper-years with
labeled items are read, and nothing is written to the run.

Labeled items that are absent from the run are reported but do not enter the scores.
Items that are present without a language count as errors.

Example:
    $ python impresso_lid_eval.py --ground-truth test/ground-truth/all.jsonl \\
        --run s3://BUCKET/langident/RUN_ID
"""

import argparse
import json
import logging
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import smart_open
from impresso_cookbook import (
    get_s3_client,
    parse_s3_path,
    setup_logging,
    yield_s3_objects,
)

log = logging.getLogger(__name__)

SUFFIX = ".jsonl.bz2"
NO_LANGUAGE = "none"


def newspaper_year(content_item_id: str) -> str:
    """Return NEWSPAPER-YEAR of an id such as luxwort-1859-01-01-a-i0001."""
    return content_item_id[:-14]


def read_ground_truth(path: str) -> Dict[str, str]:
    """Return the gold language per content item id."""
    gold: Dict[str, str] = {}
    with smart_open.open(path, encoding="utf-8") as reader:
        for line in reader:
            if not line.strip():
                continue
            item = json.loads(line)
            if gold.setdefault(item["id"], item["gold_lg"]) != item["gold_lg"]:
                raise ValueError(f"Conflicting gold labels for {item['id']}")
    return gold


def find_prediction_files(run: str, newspaper_years: Set[str]) -> List[str]:
    """Return the prediction files of the run for the given newspaper-years."""
    paths: Iterable[str]
    if run.startswith("s3://"):
        # The slash prevents that v2-0-1 also matches v2-0-10
        bucket, prefix = parse_s3_path(run.rstrip("/") + "/")
        paths = (f"s3://{bucket}/{key}" for key in yield_s3_objects(bucket, prefix))
    else:
        paths = map(str, Path(run).rglob("*" + SUFFIX))
    names = {year + SUFFIX for year in newspaper_years}
    return sorted(path for path in paths if path.rsplit("/", 1)[-1] in names)


def read_predictions(
    path: str, ids: Iterable[str], s3_client: Any
) -> Dict[str, Optional[str]]:
    """Return the predicted language of the requested items in a file."""
    params = {"client": s3_client} if path.startswith("s3://") else {}
    predictions = {}
    with smart_open.open(path, encoding="utf-8", transport_params=params) as reader:
        for line in reader:
            if line.strip():
                item = json.loads(line)
                if item["id"] in ids:
                    predictions[item["id"]] = item.get("lg")
    return predictions


def ratio(part: int, total: int) -> Optional[float]:
    return round(part / total, 4) if total else None


def evaluate(gold: Dict[str, str], predicted: Dict[str, Optional[str]]) -> dict:
    """Compare predictions with the gold labels."""
    pairs = Counter(
        (lang, predicted[ci_id] or NO_LANGUAGE)
        for ci_id, lang in gold.items()
        if ci_id in predicted
    )
    gold_counts: Counter = Counter()
    predicted_counts: Counter = Counter()
    for (gold_lg, lg), count in pairs.items():
        gold_counts[gold_lg] += count
        predicted_counts[lg] += count

    languages = {}
    for lang in sorted(
        (gold_counts | predicted_counts).keys() - {NO_LANGUAGE},
        key=lambda lg: (-gold_counts[lg], lg),
    ):
        correct = pairs[lang, lang]
        languages[lang] = {
            "gold": gold_counts[lang],
            "predicted": predicted_counts[lang],
            "correct": correct,
            "precision": ratio(correct, predicted_counts[lang]),
            "recall": ratio(correct, gold_counts[lang]),
            "f1": ratio(2 * correct, gold_counts[lang] + predicted_counts[lang]),
        }
    evaluated = sum(pairs.values())
    return {
        "labeled": len(gold),
        "evaluated": evaluated,
        "missing": len(gold) - evaluated,
        "without_language": predicted_counts[NO_LANGUAGE],
        "accuracy": ratio(sum(n for (g, p), n in pairs.items() if g == p), evaluated),
        "languages": languages,
        "confusions": [
            {"gold": g, "predicted": p, "count": n}
            for (g, p), n in sorted(pairs.items(), key=lambda x: (-x[1], x[0]))
            if g != p
        ],
    }


def format_report(result: dict) -> str:
    """Return the evaluation as a readable table."""

    def number(value: Optional[float]) -> str:
        return "-" if value is None else f"{value:.3f}"

    lines = [
        f"Run: {result['run']}",
        f"Evaluated {result['evaluated']} of {result['labeled']} labeled items"
        f" ({result['missing']} not in the run,"
        f" {result['without_language']} without a language)",
        f"Accuracy: {number(result['accuracy'])}",
        "",
        f"{'lang':<6}{'gold':>7}{'pred':>7}{'prec':>8}{'recall':>8}{'f1':>8}",
    ]
    for lang, s in result["languages"].items():
        lines.append(
            f"{lang:<6}{s['gold']:>7}{s['predicted']:>7}{number(s['precision']):>8}"
            f"{number(s['recall']):>8}{number(s['f1']):>8}"
        )
    if result["confusions"]:
        lines += ["", "Most frequent errors (gold -> predicted):"]
        lines += [
            f"  {c['gold']} -> {c['predicted']}: {c['count']}"
            for c in result["confusions"][:10]
        ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate final language decisions against labeled items."
    )
    parser.add_argument("--ground-truth", required=True, metavar="FILE")
    parser.add_argument(
        "--run",
        required=True,
        metavar="PATH",
        help="S3 prefix or local directory of the ensemble output of a run",
    )
    parser.add_argument("--json", metavar="FILE", help="also write the scores as JSON")
    parser.add_argument(
        "--errors", metavar="FILE", help="write wrong items as TSV (id, gold, predicted)"
    )
    parser.add_argument("--workers", type=int, default=8, help="files read in parallel")
    parser.add_argument("--log-file", metavar="FILE")
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    args = parser.parse_args()
    setup_logging(args.log_level, args.log_file, logger=log)

    gold = read_ground_truth(args.ground_truth)
    files = find_prediction_files(args.run, {newspaper_year(i) for i in gold})
    client = get_s3_client() if args.run.startswith("s3://") else None
    predicted: Dict[str, Optional[str]] = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for part in pool.map(
            partial(read_predictions, ids=gold.keys(), s3_client=client), files
        ):
            predicted.update(part)
    if not predicted:
        sys.exit(f"ERROR: no labeled items found in {args.run}")

    result = {"run": args.run, **evaluate(gold, predicted)}
    print(format_report(result))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    if args.errors:
        with open(args.errors, "w", encoding="utf-8") as f:
            for ci_id, lang in sorted(gold.items()):
                if ci_id in predicted and predicted[ci_id] != lang:
                    print(ci_id, lang, predicted[ci_id] or NO_LANGUAGE, sep="\t", file=f)


if __name__ == "__main__":
    main()
