"""Rebuilt items of all schema versions must give the same stage 1 fields."""

import bz2
import json

import pytest

from lib import impresso_langident_systems as systems

ID = "paper-1900-01-01-a-i0001"


def read(tmp_path, record):
    path = tmp_path / "paper-1900.jsonl.bz2"
    with bz2.open(path, "wt", encoding="utf-8") as stream:
        print(json.dumps(record), file=stream)
    processor = object.__new__(systems.ImpressoLanguageIdentifierSystems)
    processor.format = "rebuilt"
    processor.infile = str(path)
    return list(processor.next_contentitem())


@pytest.mark.parametrize("ids", [{"id": ID}, {"ci_id": ID}, {"ci_id": ID, "id": ID}])
def test_both_names_of_the_id_are_read(tmp_path, ids):
    [item] = read(tmp_path, {**ids, "tp": "ar", "ft": "Bonjour"})
    assert item["id"] == ID


def test_missing_id_is_reported(tmp_path):
    with pytest.raises(ValueError, match="without ci_id or id"):
        read(tmp_path, {"tp": "ar", "ft": "Bonjour"})


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"lg": "fr"}, "fr"),
        ({"lg": "fr", "lg_original": "de"}, "de"),
        ({"lg": "fr", "lg_original": None}, None),
        ({}, None),
    ],
)
def test_original_language_is_not_the_computed_one(tmp_path, fields, expected):
    [item] = read(tmp_path, {"ci_id": ID, "tp": "ar", "ft": "Bonjour", **fields})
    assert item["lg"] == expected


def test_issue_metadata_accepts_both_names(tmp_path):
    path = tmp_path / "issues.jsonl"
    other = ID.replace("i0001", "i0002")
    items = [{"m": {"id": ID, "lg": "fr"}}, {"m": {"ci_id": other, "lg": "de"}}]
    path.write_text(json.dumps({"i": items}))
    processor = object.__new__(systems.ImpressoLanguageIdentifierSystems)
    processor.issue_file = str(path)
    metadata = processor._load_content_item_metadata()
    assert {key: value["orig_lg"] for key, value in metadata.items()} == {
        ID: "fr",
        other: "de",
    }
