"""The model revision must reach LangIdentPipeline, not only the cache warm-up."""

from lib.impresso_langident_systems import ImpressoLanguageIdentifierSystems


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


def test_defaults_of_the_pipeline_are_kept():
    assert kwargs() == {}
