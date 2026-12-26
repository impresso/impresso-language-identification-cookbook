"""The model revision must reach LangIdentPipeline, not only the cache warm-up."""

import inspect
import re

from lib.impresso_langident_systems import (
    LANGIDENT_REVISION,
    ImpressoLanguageIdentifierSystems,
)


def kwargs(**attributes):
    processor = object.__new__(ImpressoLanguageIdentifierSystems)
    defaults = {
        "langident_repo": None,
        "langident_revision": None,
        "local_files_only": False,
    }
    vars(processor).update({**defaults, **attributes})
    return processor._langident_pipeline_kwargs()


def test_revision_is_passed_to_the_pipeline():
    assert kwargs(langident_repo="org/repo", langident_revision="abc") == {
        "repo_id": "org/repo",
        "revision": "abc",
    }


def test_nothing_is_passed_without_values():
    assert kwargs() == {}


def test_model_is_pinned_by_default():
    parameters = inspect.signature(ImpressoLanguageIdentifierSystems).parameters
    assert parameters["langident_revision"].default == LANGIDENT_REVISION
    assert re.fullmatch(r"[0-9a-f]{40}", LANGIDENT_REVISION)
