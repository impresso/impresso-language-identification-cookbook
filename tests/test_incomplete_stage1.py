"""Stage 1 must fail instead of writing incomplete predictions."""

import bz2
import json
import sys
from unittest.mock import Mock

import pytest

from lib import impresso_langident_systems as systems

LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n"
ITEM = "x-1900-01-01-a-i0001"


def record(kind, word="Bonjour"):
    tokens = [{"tx": word}]
    if kind == "pages":
        return json.dumps({"r": [{"pOf": ITEM, "p": [{"l": [{"t": tokens}]}]}]})
    return json.dumps({"s": [{"pOf": ITEM, "u": [{"ss": [{"t": tokens}]}]}]})


def compress(*lines):
    return bz2.compress("".join(line + "\n" for line in lines).encode())


@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """Run the CLI on canonical files and return its exit code and output path."""
    issues = tmp_path / "issues.jsonl.bz2"
    issues.write_bytes(compress(json.dumps({"i": [{"m": {"id": ITEM, "lg": "fr"}}]})))
    outfile = tmp_path / "out.jsonl"
    model = Mock()
    model.classify.return_value = ("fr", 0.95)
    monkeypatch.setattr(systems, "get_s3_client", lambda: None)
    monkeypatch.setattr(systems, "setup_logging", lambda *args, **kwargs: None)

    def run(kind, contents, *args, lids=("langid",), stub_models=True):
        paths = []
        for n, content in enumerate(contents):
            path = tmp_path / f"{n}-{kind}.jsonl.bz2"
            path.write_bytes(content)
            paths.append(str(path))
        # List local files in place of the S3 objects of a year
        monkeypatch.setattr(systems, "yield_s3_objects", lambda *_: iter(paths))
        real_open = systems.smart_open.open
        monkeypatch.setattr(
            systems.smart_open,
            "open",
            lambda uri, *a, transport_params=None, **k: real_open(
                uri.replace("s3://bucket/", ""), *a, **k
            ),
        )
        if stub_models:
            monkeypatch.setattr(
                systems.ImpressoLanguageIdentifierSystems,
                "_initialize_lid_models",
                lambda self: {"langid": model},
            )
        argv = ["systems", "--format=canonical", "--canonical-input-kind", kind]
        argv += ["--infile", "s3://bucket/x-1900", "--issue-file", str(issues)]
        argv += ["--outfile", str(outfile), "-m", "1", "--lids", *lids, *args]
        monkeypatch.setattr(sys, "argv", argv)
        try:
            systems.main()
        except SystemExit as e:
            return e.code, outfile
        return 0, outfile

    return run


@pytest.mark.parametrize("kind", ["pages", "audios"])
def test_complete_input_is_written(run_main, kind):
    files = [compress(record(kind)), compress(record(kind, "Monde"))]
    code, outfile = run_main(kind, files)
    assert code == 0
    (result,) = map(json.loads, outfile.read_text().splitlines())
    assert (result["len"], result["orig_lg"]) == (len("Bonjour Monde"), "fr")


@pytest.mark.parametrize("kind", ["pages", "audios"])
@pytest.mark.parametrize("case", ["malformed", "truncated", "second file", "empty"])
def test_incomplete_input_fails_without_output(run_main, caplog, kind, case):
    good = compress(record(kind))
    files = {
        "malformed": [compress(record(kind), "{broken", record(kind))],
        "truncated": [good[:-10]],
        "second file": [good, b"not bzip2"],
        "empty": [],
    }[case]
    code, outfile = run_main(kind, files)
    assert code == 1
    assert not outfile.exists()
    if case == "malformed":
        assert "last line read: 2" in caplog.text
    if case == "second file":
        assert f"1-{kind}.jsonl.bz2" in caplog.text


@pytest.mark.parametrize("lid", ["wp_ft", "impresso_ft"])
@pytest.mark.parametrize("model", ["pointer", "missing", "unset"])
def test_unusable_fasttext_model_aborts(run_main, tmp_path, lid, model):
    path = tmp_path / "model.bin"
    if model == "pointer":
        path.write_text(LFS_POINTER)
    option = "--" + lid.replace("_", "-")
    args = [] if model == "unset" else [option, str(path)]
    code, outfile = run_main(
        "pages", [compress(record("pages"))], *args, lids=[lid], stub_models=False
    )
    assert code == 7
    assert not outfile.exists()


@pytest.mark.parametrize("lid", ["langid", "lingua"])
def test_failing_classifier_library_aborts(run_main, monkeypatch, lid):
    broken = Mock(side_effect=OSError("broken"))
    if lid == "langid":
        monkeypatch.setattr(
            systems.langid.LanguageIdentifier, "from_modelstring", broken
        )
    else:
        monkeypatch.setattr(
            systems.LanguageDetectorBuilder, "from_all_languages", broken
        )
    code, outfile = run_main(
        "pages", [compress(record("pages"))], lids=[lid], stub_models=False
    )
    assert code == 7
    assert not outfile.exists()


def test_missing_lingua_package_aborts(run_main, monkeypatch):
    monkeypatch.setattr(systems, "LINGUA_AVAILABLE", False)
    code, outfile = run_main(
        "pages", [compress(record("pages"))], lids=["lingua"], stub_models=False
    )
    assert code == 7
    assert not outfile.exists()
