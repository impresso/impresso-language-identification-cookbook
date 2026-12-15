"""Run the five LID file recipes against disposable stamps and offline CLIs."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
YEAR = "paper-1900.jsonl.bz2"
STAGE1 = "build/stage1/" + YEAR
STATS = "build/stage1/stats.json"
FINAL = "build/final/" + YEAR
TARGETS = dict(pages=STAGE1, audios=STAGE1, rebuilt=STAGE1, stats=STATS, ensemble=FINAL)

# Capture the real shell's environment. For a failed transfer, exercise the
# cookbook uploader and recovery logic with the network boundary mocked.
CLI = """
import json, os, sys
from pathlib import Path
from unittest.mock import Mock

args = sys.argv[1:]
if args[:2] == ["-m", "impresso_cookbook.manage_s3_wip"]:
    action = args[2]
elif args[:2] == ["-m", "impresso_cookbook.local_to_s3"]:
    action = "upload"
else:
    action = "process"
with open("calls", "a") as f:
    print(json.dumps([action, args, os.getenv("IMPRESSO_WIP_ID")]), file=f)
if action == os.getenv("FAIL_AT"):
    if action != "upload":
        sys.exit(int(os.environ["STATUS"]))
    from impresso_cookbook import local_to_s3 as uploader
    uploader.get_s3_client = Mock()
    uploader.begin_publication = Mock()
    uploader.s3_file_exists = Mock(return_value=False)
    uploader.upload_with_retries = Mock(return_value=False)
    sys.argv = args[1:]
    uploader.main()
elif action == "acquire":
    print("fixture-owner")
elif action == "process":
    for flag in ("--outfile", "--log-file", "--diagnostics-json"):
        if flag in args:
            Path(args[args.index(flag) + 1]).write_bytes(b"payload")
"""


def run_recipe(tmp_path, recipe, fail_at="", status=0):
    target = TARGETS[recipe]
    source = {
        "pages": "build/input/MIX/paper/pages/paper-1900.stamp",
        "audios": "build/input/MIX/paper/audios/paper-1900.stamp",
        "rebuilt": "build/rebuilt/" + YEAR,
    }.get(recipe, STAGE1)
    Path(tmp_path / source).parent.mkdir(parents=True)
    (tmp_path / source).touch()
    (tmp_path / "cli.py").write_text(CLI)
    (tmp_path / "Makefile").write_text(
        f"""
BUILD_DIR := build
LOGGING_LEVEL := INFO
GIT_VERSION := fixture
NEWSPAPER := MIX/paper
USE_CANONICAL := {int(recipe != "rebuilt")}
LOCAL_PATH_CANONICAL_PAGES := build/input/MIX/paper/pages
LOCAL_PATH_CANONICAL_AUDIOS := build/input/MIX/paper/audios
LOCAL_PATH_REBUILT := build/rebuilt
LOCAL_PATH_LANGIDENT_STAGE1 := build/stage1
LOCAL_PATH_LANGIDENT := build/final
LOCAL_CANONICAL_INPUT_STAMP_FILE_LIST := {source}
LOCAL_REBUILT_STAMP_FILES := {source}
PYTHON := "{sys.executable}" cli.py
include {ROOT}/cookbook/make_settings.mk
include {ROOT}/cookbook/local_to_s3.mk
include {ROOT}/cookbook/processing_langident.mk
"""
    )
    command = [os.getenv("TEST_MAKE", "make"), "-s", target]
    if recipe == "ensemble":
        # Test the ensemble recipe in isolation despite the phony stats prerequisite.
        (tmp_path / STATS).touch()
        command.extend(["-o", STATS])
    result = subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        env={"PATH": os.environ["PATH"], "FAIL_AT": fail_at, "STATUS": str(status)},
    )
    assert (result.returncode != 0) == (status == 1), result.stderr
    return [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]


@pytest.mark.parametrize("recipe", TARGETS)
def test_owner_and_primary_upload(tmp_path, recipe):
    calls = run_recipe(tmp_path, recipe)
    if recipe in ("stats", "ensemble"):
        action, args, _ = calls.pop(0)
        assert action == "ready"
        expected = ["s3://stage1/" + YEAR]
        if recipe == "ensemble":
            expected.append("s3://stage1/stats.json")
        assert [
            args[i + 1] for i, arg in enumerate(args) if arg == "--s3-target"
        ] == expected
    assert [row[0] for row in calls] == ["acquire", "process", "upload", "release"]
    assert all(row[2] == "fixture-owner" for row in calls[1:])
    acquire, process, upload, release = (row[1] for row in calls)
    assert int(acquire[acquire.index("--watch-pid") + 1]) > 1
    target = TARGETS[recipe]
    remote = target.replace("build/", "s3://")
    for args in (acquire, release):
        assert args[args.index("--s3-target") + 1] == remote
    assert upload[upload.index(target) :][:2] == [target, remote]
    assert next(arg for arg in upload if arg.startswith("s3://")) == remote
    assert (
        ("--force" in acquire) == ("--force-overwrite" in upload) == (recipe == "stats")
    )
    if recipe in ("pages", "audios"):
        assert process[process.index("--canonical-input-kind") + 1] == recipe
        assert "s3://input/MIX/paper/issues/paper-1900-issues.jsonl.bz2" in process


@pytest.mark.parametrize("recipe", ["stats", "ensemble"])
@pytest.mark.parametrize("status", [1, 3])
def test_unready_or_failed_check_stops_before_acquisition(tmp_path, recipe, status):
    calls = run_recipe(tmp_path, recipe, "ready", status)
    assert [row[0] for row in calls] == ["ready"]


@pytest.mark.parametrize("status", [1, 2, 3])
def test_acquire_failure_or_skip(tmp_path, status):
    calls = run_recipe(tmp_path, "pages", "acquire", status)
    assert [row[0] for row in calls] == ["acquire"]


@pytest.mark.parametrize("recipe", TARGETS)
def test_upload_failure_survives_recipe_cleanup(tmp_path, recipe):
    calls = run_recipe(tmp_path, recipe, "upload", 1)
    assert calls[-1][0::2] == ["release", "fixture-owner"]
    target = tmp_path / TARGETS[recipe]
    assert not target.exists()
    copies = (tmp_path / "build/recovery").glob("upload-*/" + target.name)
    assert [p.read_bytes() for p in copies] == [b"payload"]
