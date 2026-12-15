"""Exercise the canonical readers with a mixed-media provider and fixed LID."""

import bz2
import json
from unittest.mock import Mock

import pytest

from lib import impresso_langident_systems as systems


def write_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with bz2.open(path, "wt", encoding="utf-8") as stream:
        for record in records:
            print(json.dumps(record), file=stream)


@pytest.fixture
def mixed_provider(tmp_path):
    provider = tmp_path / "MIX"
    for title, kind, item_type in (
        ("paper", "pages", "article"),
        ("radio", "audios", "radio_broadcast_episode"),
    ):
        item = f"{title}-1900-01-01-a-i0001"
        metadata = {"id": item, "tp": item_type, "lg": "fr"}
        root = provider / title
        write_records(
            root / "issues" / f"{title}-1900-issues.jsonl.bz2",
            [{"i": [{"m": metadata}]}],
        )
        records = []
        for word in ("Bonjour", "Monde"):
            tokens = [{"tx": word}]
            if kind == "pages":
                records.append({"r": [{"pOf": item, "p": [{"l": [{"t": tokens}]}]}]})
            else:
                records.append({"s": [{"pOf": item, "u": [{"ss": [{"t": tokens}]}]}]})
        write_records(
            root / kind / f"{title}-1900" / f"{title}-1900-01-01-a-{kind}.jsonl.bz2",
            records,
        )
    return provider


@pytest.mark.parametrize(
    "title,kind,item_type",
    [
        ("paper", "pages", "article"),
        ("radio", "audios", "radio_broadcast_episode"),
    ],
)
def test_canonical_records_and_issue_metadata(
    mixed_provider, monkeypatch, title, kind, item_type
):
    root = mixed_provider / title
    infile = next((root / kind).glob("*/*.jsonl.bz2"))
    monkeypatch.setattr(systems, "get_s3_client", lambda: None)
    reader = systems.ImpressoLanguageIdentifierSystems(
        infile=str(infile),
        outfile=str(root / "result.jsonl"),
        impresso_ft="",
        wp_ft="",
        minimal_text_length=1,
        lids=["langid"],
        round_ndigits=3,
        git_describe="fixture",
        alphabetical_ratio_threshold=0.5,
        format="canonical",
        issue_file=str(next((root / "issues").glob("*.bz2"))),
        canonical_input_kind=kind,
    )
    model = Mock()
    model.classify.return_value = ("fr", 0.95)
    monkeypatch.setattr(reader, "_initialize_lid_models", lambda: {"langid": model})
    reader.language_identification()
    model.classify.assert_called_once_with("bonjour monde")
    (result,) = reader.results
    assert result["id"] == f"{title}-1900-01-01-a-i0001"
    assert result["tp"] == item_type
    assert result["orig_lg"] == "fr"
    assert result["langid"] == [{"lang": "fr", "prob": 0.95}]
