#!/usr/bin/env python3

"""
Language identification module for newspaper content items.

This module provides a flexible framework for running multiple language identification
(LID) tools in parallel on the same content items. It allows comparison and analysis
of results from different LID systems including:

- langdetect: Statistical language detection using character n-grams
- langid: Language identification using n-gram features
- FastText models: Including custom impresso and Wikipedia-trained models
- impresso_langident_pipeline: Advanced language identification using the impresso pipeline
- lingua: High-accuracy language detection library

The module supports multiple input formats:
- **Rebuilt format**: Traditional impresso content item format (JSONL with content items)
- **Canonical format**: Impresso canonical page or audio record schema format
  (requires issue metadata file)

Additional capabilities:
- **OCR Quality Assessment**: Optional evaluation of OCR quality for all supported languages
  using the impresso_pipelines.ocrqa module

The module uses a dynamic registry pattern to easily configure which LID systems to run
and handles text validation, model initialization, and result aggregation in a modular way.
All configured LID systems are applied to each content item, and their results are stored
side-by-side in the output for comparison.

Key features:
- Parallel execution of multiple LID systems on the same content items
- Support for rebuilt and canonical page/audio formats
- Configurable text length and alphabetical ratio thresholds
- Support for variable number of LID models (from 1 to all available)
- Robust error handling for individual models
- Detection and logging of disagreements between LID systems
- Optional OCR quality assessment across multiple languages
- S3 and local file support for input/output
- Comprehensive logging with structured output and statistics

Example usage:
    # Compare results from multiple LID systems on rebuilt format:
    processor = LanguageIdentifier(
        infile="input.jsonl",
        outfile="output.jsonl",
        lids=["langdetect", "langid", "impresso_ft", "wp_ft"],
        minimal_text_length=20,
        alphabetical_ratio_threshold=0.0  # Default: no alphabetical ratio filtering
    )
    processor.run()

    # Use canonical format with OCR quality assessment:
    processor = LanguageIdentifier(
        infile="s3://bucket/NEWSPAPER/pages/NEWSPAPER-YEAR/NEWSPAPER-",
        outfile="output.jsonl",
        lids=["impresso_langident_pipeline", "lingua"],
        format="canonical",
        issue_file="s3://bucket/NEWSPAPER/issues/NEWSPAPER-YEAR.issue.jsonl.bz2",
        ocrqa=True,
        minimal_text_length=20
    )
    processor.run()
"""

__version__ = "2025.06.21"

import json
import inspect
import logging
import re
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Iterable, Set, Union, Tuple


import fasttext
import langdetect
from langdetect.lang_detect_exception import LangDetectException
from langid import langid
import smart_open

try:
    from impresso_pipelines.langident import LangIdentPipeline

    IMPRESSO_LANGIDENT_PIPELINE_AVAILABLE = True
except ImportError:
    IMPRESSO_LANGIDENT_PIPELINE_AVAILABLE = False

try:
    from impresso_pipelines.ocrqa import OCRQAPipeline

    IMPRESSO_OCRQA_AVAILABLE = True
except ImportError:
    IMPRESSO_OCRQA_AVAILABLE = False

try:
    from lingua import LanguageDetectorBuilder, Language, IsoCode639_1

    LINGUA_AVAILABLE = True
except ImportError:
    LINGUA_AVAILABLE = False


from impresso_cookbook import (
    get_s3_client,
    get_timestamp,
    yield_s3_objects,
    setup_logging,
)

log = logging.getLogger(__name__)

# Log warning if impresso_pipelines is not available
if not IMPRESSO_LANGIDENT_PIPELINE_AVAILABLE:
    log.warning(
        "impresso_pipelines package not available - impresso_langident_pipeline will"
        " not be functional"
    )
    log.warning(
        "Please install it with 'pip install impresso_pipelines' to use this feature."
    )

# Log warning if impresso_ocrqa is not available
if not IMPRESSO_OCRQA_AVAILABLE:
    log.warning(
        "impresso_pipelines.ocrqa package not available - ocrqa will not be functional"
    )
    log.warning(
        "Please install it with 'pip install impresso_pipelines' to use this feature."
    )


def alphabetical_ratio(text: str) -> float:
    """Return the percentage of alphabetic characters of a text."""
    if not text:
        return 0.0
    filtered_length = len(re.sub(r"[\W_\d]+", "", text))
    return filtered_length / len(text) if filtered_length else 0.0


def average_distribution(
    listoflist: List[List], round_ndigits: int = 9
) -> List[Dict[str, Union[str, float]]]:
    """Return dictionary of averaged probabilities per language.

    :param int round_ndigits: Number of decimal places for probabilities
    :param List[List] listoflist: Results of multiple language identification.
    :return: Dictionary with the averaged probabilities per language
    :rtype: List[Dict[str, float]]

    """

    total = len(listoflist)
    counter = Counter()
    for row in listoflist:
        for r in row:
            counter[r.lang] += r.prob
    for lang in counter:
        counter[lang] = counter[lang] / total

    result = [
        {"lang": lang, "prob": round(prob, round_ndigits)}
        for lang, prob in counter.most_common()
    ]

    log.debug(
        "DEBUG-LANGDETECT-DIVERSITY Length: %s Predictions: %s",
        len(listoflist),
        listoflist,
    )

    return result


def avg_langdetect_lid(
    text: str,
    n: int,
    threshold: float = 0.95,
    seed: int = 42,
    default_languages: Tuple[str] = ("de", "fr"),
    round_ndigits: int = 9,
) -> List[Dict[str, Union[str, float]]]:
    """Compute averaged lid score from n samples using Langdetect.

    For efficiency, drawing stops if the top-most language has a higher probability than
    threshold

    :param int round_ndigits: Number of decimal places for probabilities.
    :param str text: Text to classify.
    :param int n: Number of samples.
    :param int seed: Initial random seed for langdetect
    :param Set[str] default_languages: Set of language where early stopping is allowed
        for highly probably languages
    :param float threshold: Threshold for early-stopping of sampling.
    :return: Dictionary with the averaged probabilities per language
    :rtype: List[Dict[str, float]]

    """
    langdetect.DetectorFactory.seed = seed

    results = []
    text = text.lower()  # add lower case text to increase detection probability
    for i in range(n):
        langdetect.DetectorFactory.seed += i
        result = langdetect.detect_langs(text)
        results.append(result)
        if result[0].prob > threshold and result[0].lang in default_languages:
            break

    return average_distribution(results, round_ndigits)


def fasttext_lid(
    text: str, ft_model, round_ndigits: int = 3
) -> List[Dict[str, Union[str, float]]]:
    """
    Return results of a fasttext model.

    The only normalization is mapping digits to 0. The internal function predict of
    fasttext returns a pair of tuples

    In [16]: m.predict(''' l'eût cru, le rêve de M. Mitterand, c'est d'e''',k=3)
    Out[16]: (('__label__fr', '__label__lb', '__label__de'),
             array([9.99996185e-01, 2.38023513e-05, 1.00000034e-05]))
    """

    # ignore digits
    text = re.sub(r"\d+", "", text)

    labels, probs = ft_model.predict(text, k=5, threshold=0.05)
    result = [
        {
            "lang": lang.replace("__label__", ""),
            "prob": float(min(1, round(probs[i], round_ndigits))),
        }
        for (i, lang) in enumerate(labels)
    ]

    return result


# Commit tagged v1.0.0 in impresso-project/language-identifier. A commit hash, unlike
# a tag, is also found in caches that were filled from another revision name.
LANGIDENT_REVISION = "48df7e6221b225a5e1bafbfc0a555119c9cce866"


def get_content_item_id(item: dict) -> Optional[str]:
    """Return the content item ID: ``ci_id`` (Impresso 2 schemas) or ``id``.

    :param dict item: Rebuilt content item or metadata from an issue file
    :return: The ID, or None if the item has none
    """
    return item.get("ci_id") or item.get("id")


def original_language(item: dict) -> Optional[str]:
    """Return the language given by the data provider.

    Consolidated items keep it in ``lg_original``, also if it is unknown (None).
    Their ``lg`` is the result of an earlier language identification.

    :param dict item: Rebuilt content item or metadata from an issue file
    :return: Language code, or None if unknown
    """
    return item["lg_original"] if "lg_original" in item else item.get("lg")


def normalize_rebuilt_item(item: dict) -> dict:
    """Set ``id`` and ``lg`` of a rebuilt item of any schema version.

    :param dict item: Content item as read from a rebuilt file
    :return: The item with its ID in ``id`` and the original language in ``lg``
    :raises ValueError: If the item has no ID
    """
    item_id = get_content_item_id(item)
    if not item_id:
        raise ValueError(f"Rebuilt item without ci_id or id. Fields: {sorted(item)}")
    return {**item, "id": item_id, "lg": original_language(item)}


class ImpressoLanguageIdentifierSystems(object):
    """Apply multiple language identification systems to content items.

    This class runs multiple LID systems in parallel on the same content items
    for comparison and analysis.
    """

    def __init__(
        self,
        infile: str,
        outfile: str,
        impresso_ft: str,
        wp_ft: str,
        minimal_text_length: int,
        lids: list,
        round_ndigits: int,
        git_describe: str,
        alphabetical_ratio_threshold: float,
        format: str = "rebuilt",
        debug: bool = False,
        issue_file: str = None,
        ocrqa: bool = False,
        ocrqa_repo: str = None,
        ocrqa_version: str = "main",
        langident_repo: str = None,
        langident_revision: str = LANGIDENT_REVISION,
        local_files_only: bool = False,
        canonical_input_kind: str = "pages",
        image_captions: bool = False,
    ):

        self.infile: str = infile
        self.outfile: str = outfile
        self.impresso_ft: str = impresso_ft
        self.wp_ft: str = wp_ft
        self.minimal_text_length: int = minimal_text_length
        self.format: str = format
        self.debug: bool = debug
        self.issue_file: str = issue_file
        self.ocrqa: bool = ocrqa
        self.ocrqa_repo: str = ocrqa_repo
        self.ocrqa_version: str = ocrqa_version
        self.langident_repo: str = langident_repo
        self.langident_revision: str = langident_revision
        self.local_files_only: bool = local_files_only
        self.canonical_input_kind: str = canonical_input_kind
        self.image_captions: bool = image_captions

        # Validate that issue_file is provided for canonical format
        if self.format == "canonical" and not self.issue_file:
            raise ValueError("issue_file must be provided when using canonical format")

        if self.canonical_input_kind not in {"pages", "audios"}:
            raise ValueError("canonical_input_kind must be one of: pages, audios")

        # Validate that impresso_pipelines.ocrqa is available if ocrqa is requested
        if self.ocrqa and not IMPRESSO_OCRQA_AVAILABLE:
            raise ValueError(
                "impresso_pipelines.ocrqa is not available but --ocrqa was requested"
            )

        self.lids: Set[str] = set(lids)
        log.info(
            "Predicting with the following off-the-shelve LID systems: %s.",
            ", ".join(lids),
        )
        self.round_ndigits = round_ndigits
        self.git_describe = git_describe
        self.s3_client = get_s3_client()
        self.results = []
        self.alphabetical_ratio_threshold = alphabetical_ratio_threshold
        self.start_time = None
        self.ts = get_timestamp()
        self.stats = {
            "processed_items": 0,
            "skipped_no_text": 0,
            "skipped_short_text": 0,
            "skipped_low_alpha": 0,
            "language_identified": 0,
            "language_disagreements": 0,
        }

        # Initialize language prediction counters for each LID system
        for lid_system in self.lids:
            self.stats[f"{lid_system}_predictions"] = {}

        # OCR QA statistics if enabled
        if self.ocrqa:
            self.stats["ocrqa_processed"] = 0
            self.stats["ocrqa_failed"] = 0
            self.stats["ocrqa_max_languages"] = (
                {}
            )  # Counter for languages with max OCR QA scores

    def run(self):
        """Run the language identification process."""
        self.start_time = time.time()

        log.info(
            "Starting language identification process for input file: %s", self.infile
        )
        log.info("Output will be written to: %s", self.outfile)
        log.info("Using LID systems: %s", ", ".join(self.lids))

        self.language_identification()
        self.write_output()

        # Log statistics
        self._log_statistics()

        # Log compute time
        total_time = time.time() - self.start_time
        log.info(
            "Language identification finished for %s in %.2f seconds.",
            self.infile,
            total_time,
        )

    def _can_initialize_impresso_langident_pipeline(self) -> bool:
        """Return whether the impresso langident pipeline is available."""
        return IMPRESSO_LANGIDENT_PIPELINE_AVAILABLE

    def _can_initialize_ocrqa(self) -> bool:
        """Return whether OCR QA is requested and available."""
        return self.ocrqa and IMPRESSO_OCRQA_AVAILABLE

    def _abort_for_required_pipeline(self, pipeline_name: str, reason: str) -> None:
        """Abort processing when a requested pipeline is unavailable or unusable."""
        log.critical(
            "Required pipeline %s failed for %s: %s",
            pipeline_name,
            self.infile,
            reason,
        )
        sys.exit(7)

    def _ensure_local_files_only_supported(
        self, pipeline_name: str, pipeline_class
    ) -> None:
        """Abort if local-files-only was requested but the pipeline cannot honor it."""
        if not self.local_files_only:
            return

        try:
            parameters = inspect.signature(pipeline_class.__init__).parameters
        except (TypeError, ValueError) as exc:
            self._abort_for_required_pipeline(
                pipeline_name,
                f"could not inspect constructor for local_files_only support: {exc}",
            )

        if "local_files_only" not in parameters:
            self._abort_for_required_pipeline(
                pipeline_name,
                "local_files_only was requested but the installed pipeline does not"
                " support it",
            )

    def _langident_pipeline_kwargs(self) -> dict:
        """Build constructor kwargs for the impresso langident pipeline.

        Without a revision, the pipeline would load the newest model on main.
        """
        kwargs = {}
        if self.langident_repo is not None:
            kwargs["repo_id"] = self.langident_repo
        if self.langident_revision is not None:
            kwargs["revision"] = self.langident_revision
        if self.local_files_only:
            kwargs["local_files_only"] = True
        return kwargs

    def _ocrqa_pipeline_kwargs(self) -> dict:
        """Build constructor kwargs for the OCR QA pipeline."""
        kwargs = {}
        if self.ocrqa_repo is not None:
            kwargs["repo_id"] = self.ocrqa_repo
        if self.ocrqa_version is not None:
            kwargs["revision"] = self.ocrqa_version
        if self.local_files_only:
            kwargs["local_files_only"] = True
        return kwargs

    def _log_local_files_only_mode(self) -> None:
        """Log whether Hugging Face local-files-only mode is active."""
        if self.local_files_only:
            log.info("Hugging Face local-files-only mode is enabled")
        else:
            log.info(
                "Hugging Face local-files-only mode is disabled; pipeline"
                " initialization may fetch remote assets"
            )

    def _initialize_lid_models(self) -> dict:
        """Initialize the requested language identification models."""
        models = {}

        log.info("Initializing LID models for input file: %s", self.infile)

        if "langid" in self.lids:
            try:
                models["langid"] = langid.LanguageIdentifier.from_modelstring(
                    langid.model, norm_probs=True
                )
                log.info("Successfully loaded langid model for %s", self.infile)
            except Exception as e:
                log.error("Failed to load langid model for %s: %s", self.infile, e)

        if "impresso_ft" in self.lids:
            if self.impresso_ft:
                try:
                    models["impresso_ft"] = fasttext.load_model(self.impresso_ft)
                    log.info(
                        "Successfully loaded impresso_ft model for %s", self.infile
                    )
                except Exception as e:
                    log.error(
                        "Failed to load impresso_ft model for %s: %s",
                        self.infile,
                        e,
                    )
            else:
                log.warning(
                    "Model path not provided for impresso_ft when processing %s",
                    self.infile,
                )

        if "wp_ft" in self.lids:
            if self.wp_ft:
                try:
                    models["wp_ft"] = fasttext.load_model(self.wp_ft)
                    log.info("Successfully loaded wp_ft model for %s", self.infile)
                except Exception as e:
                    log.error("Failed to load wp_ft model for %s: %s", self.infile, e)
            else:
                log.warning(
                    "Model path not provided for wp_ft when processing %s",
                    self.infile,
                )

        if "impresso_langident_pipeline" in self.lids:
            if not self._can_initialize_impresso_langident_pipeline():
                self._abort_for_required_pipeline(
                    "impresso_langident_pipeline",
                    "missing optional dependency impresso_pipelines.langident",
                )
            else:
                try:
                    self._ensure_local_files_only_supported(
                        "impresso_langident_pipeline",
                        LangIdentPipeline,
                    )
                    kwargs = self._langident_pipeline_kwargs()
                    log.info(
                        "Initializing impresso_langident_pipeline for %s with"
                        " kwargs=%s local_files_only=%s",
                        self.infile,
                        kwargs,
                        self.local_files_only,
                    )
                    models["impresso_langident_pipeline"] = LangIdentPipeline(**kwargs)
                    log.info(
                        "Successfully loaded impresso_langident_pipeline model for %s",
                        self.infile,
                    )
                except Exception as e:
                    self._abort_for_required_pipeline(
                        "impresso_langident_pipeline",
                        f"initialization failed: {e}",
                    )

        if "lingua" in self.lids:
            if not LINGUA_AVAILABLE:
                log.warning("lingua package not available for %s", self.infile)
            else:
                try:
                    models["lingua"] = (
                        LanguageDetectorBuilder.from_all_languages().build()
                    )
                    log.info("Successfully loaded lingua model for %s", self.infile)
                except Exception as e:
                    log.error("Failed to load lingua model for %s: %s", self.infile, e)

        for lid_system in self.lids:
            if lid_system not in {
                "langdetect",
                "langid",
                "impresso_ft",
                "wp_ft",
                "impresso_langident_pipeline",
                "lingua",
            }:
                log.warning(
                    "Unknown LID system %s when processing %s",
                    lid_system,
                    self.infile,
                )

        return models

    def _initialize_ocrqa_model(self):
        """Initialize the OCR QA pipeline if requested."""
        if not self.ocrqa:
            return None

        if not self._can_initialize_ocrqa():
            self._abort_for_required_pipeline(
                "ocrqa",
                "missing optional dependency impresso_pipelines.ocrqa",
            )

        self._ensure_local_files_only_supported("ocrqa", OCRQAPipeline)
        kwargs = self._ocrqa_pipeline_kwargs()
        log.info(
            "Initializing OCR QA for %s with repo_id=%s revision=%s"
            " local_files_only=%s kwargs=%s",
            self.infile,
            self.ocrqa_repo,
            self.ocrqa_version,
            self.local_files_only,
            kwargs,
        )

        try:
            model = OCRQAPipeline(**kwargs)
            log.info(
                "Successfully loaded OCR QA pipeline for %s (repo: %s, version: %s)",
                self.infile,
                self.ocrqa_repo,
                self.ocrqa_version,
            )
            return model
        except Exception as e:
            self._abort_for_required_pipeline(
                "ocrqa",
                f"initialization failed: {e}",
            )

    def _apply_langdetect(
        self, text: str
    ) -> Optional[List[Dict[str, Union[str, float]]]]:
        """Apply langdetect language identification."""
        try:
            return avg_langdetect_lid(text, 3, round_ndigits=self.round_ndigits)
        except LangDetectException:
            log.error(
                "LANGDETECT-ERROR for %s with text: %s %s",
                self.infile,
                text,
                sys.exc_info()[0],
            )
            return None

    def _apply_langid(
        self, text: str, model
    ) -> Optional[List[Dict[str, Union[str, float]]]]:
        """Apply langid language identification."""
        try:
            lang_orig, lang_prob_orig = model.classify(text.lower())
            return [
                {
                    "lang": lang_orig,
                    "prob": round(lang_prob_orig, self.round_ndigits),
                }
            ]
        except Exception:
            log.error("LANGID-ERROR for %s: %s", self.infile, sys.exc_info()[0])
            return None

    def _apply_fasttext(
        self, text: str, model, model_name: str
    ) -> Optional[List[Dict[str, Union[str, float]]]]:
        """Apply FastText language identification."""
        try:
            return fasttext_lid(text, model, round_ndigits=self.round_ndigits)
        except Exception:
            log.error(
                "%s-ERROR for %s: %s | Input: %s",
                model_name.upper(),
                self.infile,
                sys.exc_info()[0],
                text,
                exc_info=True,
            )
            return None

    def _apply_impresso_langident_pipeline(
        self, text: str, model
    ) -> Optional[List[Dict[str, Union[str, float]]]]:
        """Apply impresso_pipelines language identification."""
        try:
            predictions = model(text, diagnostics=True)["diagnostics"]["languages"]
            result = [
                {"lang": r["language"], "prob": prob}
                for r in predictions
                if (prob := r["score"]) > 0.05
            ]
            # probabilites are already rounded in the pipeline
            return result
        except Exception as e:
            self._abort_for_required_pipeline(
                "impresso_langident_pipeline",
                f"runtime failure: {e}",
            )

    def _apply_lingua(
        self, text: str, model
    ) -> Optional[List[Dict[str, Union[str, float]]]]:
        """Apply lingua language identification."""
        try:
            confidence_values = model.compute_language_confidence_values(text.lower())
            result = [
                {
                    "lang": confidence.language.iso_code_639_1.name.lower(),
                    "prob": round(confidence.value, self.round_ndigits),
                }
                for confidence in confidence_values
                if confidence.value > 0.05  # Filter out very low confidence predictions
            ]
            return result
        except Exception:
            log.error("LINGUA-ERROR for %s: %s", self.infile, sys.exc_info()[0])
            return None

    def _apply_ocrqa_all_languages(
        self, text: str, model, item_id: str
    ) -> Optional[dict]:
        """Apply OCR quality assessment for all supported languages.

        :param str text: Text to assess
        :param model: OCR QA pipeline model
        :return: OCR QA results dictionary with language scores or None if failed
        :rtype: Optional[dict]
        """
        try:
            # Get the list of supported languages from the model
            supported_languages = model.SUPPORTED_LANGUAGES

            # Initialize results dictionary - just the scores
            ocrqa_results = {}

            # Run OCR QA for each supported language
            for language in supported_languages:
                try:
                    result = model(text, language=language, model_id=True)
                    # Store the result for this language
                    ocrqa_results[language] = result
                    log.debug(
                        "OCR QA completed for language %s on content item %s",
                        language,
                        item_id,
                    )
                except Exception as e:
                    self._abort_for_required_pipeline(
                        "ocrqa",
                        f"runtime failure for language {language} on {item_id}: {e}",
                    )

            return ocrqa_results

        except Exception as e:
            self._abort_for_required_pipeline(
                "ocrqa",
                f"runtime failure: {e}",
            )

    def _create_base_info(self, content_item: dict) -> dict:
        """Create base information dictionary for a content item."""
        base_info = {
            "tp": content_item["tp"],
            "id": content_item["id"],
            "len": len(content_item.get("ft", "")),
            "orig_lg": content_item.get("lg"),
            "ts": self.ts,
            "langident_systems_version": self.git_describe or __version__,
        }

        # Include text content if debug mode is enabled
        if self.debug:
            base_info["ft"] = content_item.get("ft", "")

        return base_info

    def _is_text_valid_for_lid(self, content_item: dict) -> tuple[bool, str, float]:
        """
        Check if text is valid for language identification.

        Returns:
            Tuple of (is_valid, text, alphabetical_ratio_value)
        """
        if "ft" not in content_item or not isinstance(content_item["ft"], str):
            return False, "", 0.0

        text = content_item["ft"].strip()
        if len(text) < self.minimal_text_length:
            return False, text, 0.0

        alpha_ratio = round(alphabetical_ratio(text), 2)
        if alpha_ratio < self.alphabetical_ratio_threshold:
            return False, text, alpha_ratio

        return True, text, alpha_ratio

    def _get_ocrqa_max_languages(self, ocrqa_result: dict) -> Optional[str]:
        """Get the language(s) with the highest OCR QA score from results.

        :param dict ocrqa_result: OCR QA results dictionary
        :return: String of max language(s), joined by "_" if tied, or None if no valid scores
        :rtype: Optional[str]
        """
        if not ocrqa_result:
            return None

        # Extract valid scores (non-None values that have numeric scores)
        valid_scores = {}
        for lang, result in ocrqa_result.items():
            if result is not None:
                # Try to extract score from result - this depends on OCR QA pipeline output format
                # Assuming the result has a 'score' field, adjust as needed based on actual format
                try:
                    if isinstance(result, dict) and "score" in result:
                        score = result["score"]
                    elif isinstance(result, (int, float)):
                        score = result
                    else:
                        # Try to find a numeric value in the result
                        score = None
                        if isinstance(result, dict):
                            for key in ["score", "quality", "confidence", "value"]:
                                if key in result and isinstance(
                                    result[key], (int, float)
                                ):
                                    score = result[key]
                                    break

                    if score is not None and isinstance(score, (int, float)):
                        valid_scores[lang] = score
                except Exception as e:
                    log.debug(
                        "Could not extract score from OCR QA result for %s: %s", lang, e
                    )
                    continue

        if not valid_scores:
            return None

        # Find maximum score
        max_score = max(valid_scores.values())

        # Get all languages with maximum score
        max_languages = [
            lang for lang, score in valid_scores.items() if score == max_score
        ]

        # Return sorted and joined languages
        return "_".join(sorted(max_languages))

    def _perform_language_identification(
        self, text: str, lid_models: dict, jinfo: dict, ocrqa_model=None
    ) -> None:
        """Perform language identification with all configured models."""

        # Define model handlers
        model_handlers = {
            "langdetect": lambda: self._apply_langdetect(text),
            "langid": lambda: (
                self._apply_langid(text, lid_models["langid"])
                if "langid" in lid_models
                else None
            ),
            "impresso_ft": lambda: (
                self._apply_fasttext(text, lid_models["impresso_ft"], "impresso_ft")
                if "impresso_ft" in lid_models
                else None
            ),
            "wp_ft": lambda: (
                self._apply_fasttext(text, lid_models["wp_ft"], "wp_ft")
                if "wp_ft" in lid_models
                else None
            ),
            "impresso_langident_pipeline": lambda: (
                self._apply_impresso_langident_pipeline(
                    text, lid_models["impresso_langident_pipeline"]
                )
                if "impresso_langident_pipeline" in lid_models
                else None
            ),
            "lingua": lambda: (
                self._apply_lingua(text, lid_models["lingua"])
                if "lingua" in lid_models
                else None
            ),
        }

        # Apply each requested LID system
        for lid_system in self.lids:
            if lid_system in model_handlers:
                result = model_handlers[lid_system]()
                jinfo[lid_system] = result
                if result is None:
                    log.debug(
                        "No result from %s language identifier for %s",
                        lid_system,
                        self.infile,
                    )
                else:
                    # Track the most probable language prediction
                    if isinstance(result, list) and len(result) > 0:
                        best_lang = result[0]["lang"]
                        stats_key = f"{lid_system}_predictions"
                        if best_lang not in self.stats[stats_key]:
                            self.stats[stats_key][best_lang] = 0
                        self.stats[stats_key][best_lang] += 1
            else:
                log.warning(
                    "No handler defined for LID system %s when processing %s",
                    lid_system,
                    self.infile,
                )
                jinfo[lid_system] = None

        # Apply OCR QA if enabled
        if ocrqa_model is not None:
            ocrqa_result = self._apply_ocrqa_all_languages(
                text, ocrqa_model, jinfo["id"]
            )
            if ocrqa_result:
                jinfo["ocrqa"] = ocrqa_result
                num_languages = len(ocrqa_result)
                num_successful = len(
                    [score for score in ocrqa_result.values() if score is not None]
                )
                log.debug(
                    "OCR QA completed for %s: %d/%d languages successful",
                    jinfo["id"],
                    num_successful,
                    num_languages,
                )

                # Update OCR QA statistics
                self.stats["ocrqa_processed"] += 1

                # Track languages with maximum OCR QA scores
                max_langs = self._get_ocrqa_max_languages(ocrqa_result)
                if max_langs:
                    if max_langs not in self.stats["ocrqa_max_languages"]:
                        self.stats["ocrqa_max_languages"][max_langs] = 0
                    self.stats["ocrqa_max_languages"][max_langs] += 1

            else:
                jinfo["ocrqa"] = None
                log.debug("No OCR QA result for %s", jinfo["id"])
                self.stats["ocrqa_failed"] += 1

    def _check_language_disagreements(self, jinfo: dict) -> None:
        """Check for disagreements between language identifiers and log them."""
        # Extract best predictions from each model that returned results
        best_predictions = {}

        for lid_system in self.lids:
            if lid_system in jinfo and jinfo[lid_system] is not None:
                results = jinfo[lid_system]
                if isinstance(results, list) and len(results) > 0:
                    # Get the top prediction (highest probability)
                    best_lang = results[0]["lang"]
                    best_predictions[lid_system] = best_lang

        # Check if we have at least 2 predictions to compare
        if len(best_predictions) < 2:
            return

        # Check if all predictions agree
        unique_predictions = set(best_predictions.values())
        if len(unique_predictions) > 1:
            # Log disagreement with document ID and all predictions
            predictions_str = ", ".join(
                [f"{lid}:{lang}" for lid, lang in best_predictions.items()]
            )
            log.info("LANGUAGE-DISAGREEMENT %s: %s", jinfo["id"], predictions_str)
            self.stats["language_disagreements"] += 1

            # Create confusion counter key from sorted unique predicted languages
            sorted_languages = sorted(unique_predictions)
            confusion_key = f"LID_DISAGREEMENT_{'_'.join(sorted_languages)}"
            if confusion_key not in self.stats:
                self.stats[confusion_key] = 0
            self.stats[confusion_key] += 1

    def _log_statistics(self):
        """Log processing statistics."""
        total = self.stats["processed_items"]
        if total > 0:
            log.info("STATS-PROCESSED-ITEMS\t%d (100.0%%)", total)
            log.info(
                "STATS-SKIPPED-NO-TEXT\t%d (%.1f%%)",
                self.stats["skipped_no_text"],
                (self.stats["skipped_no_text"] / total) * 100,
            )
            log.info(
                "STATS-SKIPPED-SHORT-TEXT\t%d (%.1f%%)",
                self.stats["skipped_short_text"],
                (self.stats["skipped_short_text"] / total) * 100,
            )
            log.info(
                "STATS-SKIPPED-LOW-ALPHA\t%d (%.1f%%)",
                self.stats["skipped_low_alpha"],
                (self.stats["skipped_low_alpha"] / total) * 100,
            )
            log.info(
                "STATS-LANGUAGE-IDENTIFIED\t%d (%.1f%%)",
                self.stats["language_identified"],
                (self.stats["language_identified"] / total) * 100,
            )
            log.info(
                "STATS-LANGUAGE-DISAGREEMENTS\t%d (%.1f%%)",
                self.stats["language_disagreements"],
                (self.stats["language_disagreements"] / total) * 100,
            )

            # Log confusion counters
            confusion_stats = {
                k: v for k, v in self.stats.items() if k.startswith("LID_DISAGREEMENT_")
            }
            for confusion_key in sorted(confusion_stats.keys()):
                count = confusion_stats[confusion_key]
                log.info(
                    "STATS-%s\t%d (%.1f%%)", confusion_key, count, (count / total) * 100
                )

            # Log language prediction statistics for each LID system
            for lid_system in self.lids:
                stats_key = f"{lid_system}_predictions"
                if stats_key in self.stats and self.stats[stats_key]:
                    log.info(
                        "STATS-PER_LID_SYSTEM_%s-TOP10:",
                        stats_key.replace("_", "-"),
                    )
                    sorted_langs = sorted(
                        self.stats[stats_key].items(), key=lambda x: x[1], reverse=True
                    )[:10]
                    for lang, count in sorted_langs:
                        log.info(
                            "STATS-PER_LID_SYSTEM_%s-%s\t%d",
                            lid_system.replace("_", "-"),
                            lang,
                            count,
                        )

            # Log OCR QA statistics if enabled
            if self.ocrqa:
                ocrqa_total = self.stats.get("ocrqa_processed", 0) + self.stats.get(
                    "ocrqa_failed", 0
                )
                if ocrqa_total > 0:
                    log.info(
                        "STATS-OCRQA-PROCESSED\t%d (%.1f%%)",
                        self.stats.get("ocrqa_processed", 0),
                        (self.stats.get("ocrqa_processed", 0) / ocrqa_total) * 100,
                    )
                    log.info(
                        "STATS-OCRQA-FAILED\t%d (%.1f%%)",
                        self.stats.get("ocrqa_failed", 0),
                        (self.stats.get("ocrqa_failed", 0) / ocrqa_total) * 100,
                    )

                    # Log top languages with maximum OCR QA scores
                    max_lang_stats = self.stats.get("ocrqa_max_languages", {})
                    if max_lang_stats:
                        log.info("STATS-OCRQA-MAX-LANGUAGES-TOP10:")
                        # Sort by count and show top 10
                        sorted_max_langs = sorted(
                            max_lang_stats.items(), key=lambda x: x[1], reverse=True
                        )[:10]
                        for max_langs, count in sorted_max_langs:
                            percentage = (
                                count / self.stats.get("ocrqa_processed", 1)
                            ) * 100
                            log.info(
                                "STATS-OCRQA-MAX-LANG-%s\t%d (%.1f%%)",
                                max_langs,
                                count,
                                percentage,
                            )
                else:
                    log.info(
                        "STATS-OCRQA-PROCESSED\t%d",
                        self.stats.get("ocrqa_processed", 0),
                    )
                    log.info(
                        "STATS-OCRQA-FAILED\t%d", self.stats.get("ocrqa_failed", 0)
                    )
        else:
            log.info("STATS-PROCESSED-ITEMS\t%d", total)
            log.info("STATS-SKIPPED-NO-TEXT\t%d", self.stats["skipped_no_text"])
            log.info("STATS-SKIPPED-SHORT-TEXT\t%d", self.stats["skipped_short_text"])
            log.info("STATS-SKIPPED-LOW-ALPHA\t%d", self.stats["skipped_low_alpha"])
            log.info("STATS-LANGUAGE-IDENTIFIED\t%d", self.stats["language_identified"])
            log.info(
                "STATS-LANGUAGE-DISAGREEMENTS\t%d", self.stats["language_disagreements"]
            )

            # Log confusion counters
            confusion_stats = {
                k: v for k, v in self.stats.items() if k.startswith("LID_DISAGREEMENT_")
            }
            for confusion_key in sorted(confusion_stats.keys()):
                count = confusion_stats[confusion_key]
                log.info("STATS-%s\t%d", confusion_key, count)

            # Log OCR QA statistics if enabled
            if self.ocrqa:
                log.info(
                    "STATS-OCRQA-PROCESSED\t%d", self.stats.get("ocrqa_processed", 0)
                )
                log.info("STATS-OCRQA-FAILED\t%d", self.stats.get("ocrqa_failed", 0))

                # Log languages with maximum OCR QA scores
                max_lang_stats = self.stats.get("ocrqa_max_languages", {})
                if max_lang_stats:
                    log.info("STATS-OCRQA-MAX-LANGUAGES-TOP10:")
                    sorted_max_langs = sorted(
                        max_lang_stats.items(), key=lambda x: x[1], reverse=True
                    )[:10]
                    for max_langs, count in sorted_max_langs:
                        log.info("STATS-OCRQA-MAX-LANG-%s\t%d", max_langs, count)

    def language_identification(self) -> None:
        """Run multiple language identifications with the models provided and update results."""
        self._log_local_files_only_mode()
        lid_models = self._initialize_lid_models()
        ocrqa_model = self._initialize_ocrqa_model()
        log.info(
            "Initialization summary for %s: LID models=%s OCRQA=%s",
            self.infile,
            sorted(lid_models.keys()),
            "enabled" if ocrqa_model is not None else "disabled",
        )
        jinfo = {}
        for content_item in self.next_contentitem():
            log.debug("WORKING ON %s", content_item["id"])

            try:
                self.stats["processed_items"] += 1
                jinfo = self._create_base_info(content_item)
                is_valid, text, alpha_ratio = self._is_text_valid_for_lid(content_item)

                # Always include alphabetical_ratio in output
                jinfo["alphabetical_ratio"] = round(alpha_ratio, self.round_ndigits)

                if not is_valid:
                    if "ft" not in content_item or not isinstance(
                        content_item["ft"], str
                    ):
                        log.info(
                            "Skipping %s from %s - no valid text field",
                            content_item["id"],
                            self.infile,
                        )
                        self.stats["skipped_no_text"] += 1
                    elif len(text) < self.minimal_text_length:
                        log.info(
                            "Skipping %s from %s - insufficient text length: %d < %d",
                            content_item["id"],
                            self.infile,
                            len(text),
                            self.minimal_text_length,
                        )
                        self.stats["skipped_short_text"] += 1
                    else:
                        log.info(
                            "Skipping %s from %s - low alphabetical ratio: %.2f < %.2f",
                            content_item["id"],
                            self.infile,
                            alpha_ratio,
                            self.alphabetical_ratio_threshold,
                        )
                        self.stats["skipped_low_alpha"] += 1

                    self.results.append(jinfo)
                    continue

                # Text is valid for language identification
                self._perform_language_identification(
                    text, lid_models, jinfo, ocrqa_model=ocrqa_model
                )

                # Check for disagreements between language identifiers
                self._check_language_disagreements(jinfo)

                self.stats["language_identified"] += 1
                self.results.append(jinfo)

            except Exception:
                log.error(
                    "PROBLEM processing %s from %s: %s %s %s",
                    content_item.get("id", "unknown"),
                    self.infile,
                    sys.exc_info(),
                    jinfo,
                    content_item,
                )
                exit(1)

    def write_output(self) -> None:
        """Write results to JSON Lines output file."""
        log.info(
            "Writing %d results from %s to %s",
            len(self.results),
            self.infile,
            self.outfile,
        )
        with smart_open.open(self.outfile, mode="w", encoding="utf-8") as f_out:
            for r in self.results:
                f_out.write(
                    json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
        log.info("Successfully wrote output for %s to %s", self.infile, self.outfile)

    def _should_ignore_gn_spacing(self, page_data: dict) -> bool:
        """Detect malformed canonical pages where gn is systematically true.

        Some newspaper exports set ``gn`` to true for nearly all tokens. In that case,
        trusting ``gn`` removes nearly all spaces and degrades language identification.
        """
        gn_present = 0
        gn_true = 0

        for region in page_data.get("r", []):
            for paragraph in region.get("p", []):
                for line in paragraph.get("l", []):
                    for token in line.get("t", []):
                        if "tx" not in token:
                            continue
                        if token.get("hy"):
                            continue
                        if "gn" in token:
                            gn_present += 1
                            if token.get("gn"):
                                gn_true += 1

        # If no tokens have gn, don't ignore it
        if gn_present == 0:
            return False

        gn_true_ratio = gn_true / gn_present
        if gn_true_ratio > 0.95:
            page_id = page_data.get("id", "unknown")
            log.info(
                "Ignoring gn spacing for page %s from %s (gn true ratio %.1f%%, %d/%d)",
                page_id,
                self.infile,
                gn_true_ratio * 100,
                gn_true,
                gn_present,
            )
            return True

        return False

    def _extract_text_from_page(self, page_data: dict) -> Dict[str, str]:
        """Extract text from a canonical page format, grouped by content item ID.

        Handles dehyphenation by using 'nf' (normalized form) for hyphenated tokens
        and skipping the first part of hyphenated words marked with 'hy'.

        :param dict page_data: Page data in canonical format
        :return: Dictionary mapping content item IDs to their text content
        :rtype: Dict[str, str]
        """
        content_items = {}
        ignore_gn_spacing = self._should_ignore_gn_spacing(page_data)

        if "r" not in page_data:
            return content_items

        for region in page_data["r"]:
            content_item_id = region.get("pOf")
            if not content_item_id:
                continue

            region_text = []

            if "p" in region:
                for paragraph in region["p"]:
                    paragraph_text = []

                    if "l" in paragraph:
                        for line in paragraph["l"]:
                            line_text = []

                            if "t" in line:
                                for n, token in enumerate(line["t"]):
                                    if "tx" not in token:
                                        continue

                                    token_text = None
                                    add_token = True

                                    # Handle hyphenation
                                    if "hy" in token and token.get("hy"):
                                        # This is the first part of a hyphenated word, skip it
                                        add_token = False
                                    elif "nf" in token:
                                        # This is the second part with normalized form
                                        token_text = (
                                            token["nf"]
                                            if token["nf"] is not None
                                            else ""
                                        )
                                    else:
                                        # Regular token
                                        token_text = (
                                            token["tx"]
                                            if token["tx"] is not None
                                            else ""
                                        )

                                    # Add the token if it should be included
                                    if add_token and token_text is not None:
                                        line_text.append(token_text)

                                        # Handle spacing: if gn (glue next) is not True, add space
                                        if ignore_gn_spacing or not token.get(
                                            "gn", False
                                        ):
                                            line_text.append(" ")

                            paragraph_text.append("".join(line_text).rstrip())

                    if paragraph_text:
                        region_text.append(" ".join(paragraph_text))

            if region_text:
                region_full_text = " ".join(region_text)
                if content_item_id in content_items:
                    content_items[content_item_id] += " " + region_full_text
                else:
                    content_items[content_item_id] = region_full_text

        return content_items

    def _extract_text_from_audio_record(self, audio_data: dict) -> Dict[str, str]:
        """Extract text from a canonical audio record, grouped by content item ID.

        :param dict audio_data: Audio record data in canonical format
        :return: Dictionary mapping content item IDs to their text content
        :rtype: Dict[str, str]
        """
        content_items = {}

        for section in audio_data.get("s", []):
            content_item_id = section.get("pOf")
            if not content_item_id:
                continue

            section_tokens = []
            for utterance in section.get("u", []):
                for speech_segment in utterance.get("ss", []):
                    for token in speech_segment.get("t", []):
                        token_text = token.get("tx")
                        if token_text:
                            section_tokens.append(token_text)

            if section_tokens:
                section_text = " ".join(section_tokens)
                if content_item_id in content_items:
                    content_items[content_item_id] += " " + section_text
                else:
                    content_items[content_item_id] = section_text

        return content_items

    def _load_content_item_metadata(self) -> Dict[str, dict]:
        """Load content item metadata from issue file.

        :return: Dictionary mapping content item IDs to their metadata
        :rtype: Dict[str, dict]
        """
        content_item_metadata = {}

        if not self.issue_file:
            return content_item_metadata

        if self.issue_file.startswith("s3://"):
            transport_params = {"client": self.s3_client}
        else:
            transport_params = {}

        log.info("Loading content item metadata from issue file: %s", self.issue_file)

        with smart_open.open(
            self.issue_file, transport_params=transport_params, encoding="utf-8"
        ) as reader:
            for line in reader:
                if not line.strip():
                    continue

                issue_data = json.loads(line)

                # Extract content items from issue
                if "i" in issue_data:
                    for content_item in issue_data["i"]:
                        if "m" in content_item:
                            metadata = content_item["m"]
                            item_id = get_content_item_id(metadata)
                            if item_id:
                                orig_lg = original_language(metadata)
                                log.debug(
                                    "Read orig_lg from issue metadata: "
                                    "content_item_id=%s orig_lg=%s",
                                    item_id,
                                    orig_lg,
                                )
                                content_item_metadata[item_id] = {
                                    "orig_lg": orig_lg,
                                    "tp": metadata.get("tp", "article"),
                                    "title": metadata.get("t"),
                                    "pages": metadata.get("pp", []),
                                    "records": metadata.get("rr", []),
                                    "speakers": metadata.get("speakers", []),
                                }

        log.info(
            "Loaded metadata for %d content items from %s",
            len(content_item_metadata),
            self.issue_file,
        )

        return content_item_metadata

    def _build_content_items_from_canonical(self) -> Dict[str, dict]:
        """Build content items dictionary from canonical page or audio records.

        :return: Dictionary mapping content item IDs to content item objects
        :rtype: Dict[str, dict]
        """
        # First load content item metadata from issue file
        content_item_metadata = self._load_content_item_metadata()

        content_items = {}

        # Handle S3 prefix patterns
        if self.infile.startswith("s3://") and not self.infile.endswith(".jsonl.bz2"):
            # This is a prefix pattern, list all matching files
            # Parse S3 path
            s3_path = self.infile[5:]  # Remove 's3://'
            bucket_name, prefix = s3_path.split("/", 1)

            # Use yield_s3_objects to get all matching files
            input_files = []
            for key in yield_s3_objects(bucket_name, prefix):
                if key.endswith(".jsonl.bz2"):
                    input_files.append(f"s3://{bucket_name}/{key}")

            log.info(
                "Found %d files matching prefix %s",
                len(input_files),
                self.infile,
            )

            if not input_files:
                log.warning("No files found matching S3 prefix: %s", self.infile)
                return content_items
        else:
            # Single file or local file
            input_files = [self.infile]

        # Process each canonical input file
        for input_file in input_files:
            log.info(
                "Processing canonical %s file: %s",
                self.canonical_input_kind,
                input_file,
            )

            if input_file.startswith("s3://"):
                transport_params = {"client": self.s3_client}
            else:
                transport_params = {}

            try:
                with smart_open.open(
                    input_file, transport_params=transport_params, encoding="utf-8"
                ) as reader:
                    for line in reader:
                        if not line.strip():
                            continue

                        input_data = json.loads(line)
                        if self.canonical_input_kind == "audios":
                            extracted_content_items = (
                                self._extract_text_from_audio_record(input_data)
                            )
                        else:
                            extracted_content_items = self._extract_text_from_page(
                                input_data
                            )

                        for content_item_id, text in extracted_content_items.items():
                            if content_item_id in content_items:
                                # Append text from this record to existing content item
                                content_items[content_item_id]["ft"] += " " + text
                            else:
                                # Create new content item with metadata from issue file
                                metadata = content_item_metadata.get(
                                    content_item_id, {}
                                )
                                default_type = (
                                    "radio_broadcast_episode"
                                    if self.canonical_input_kind == "audios"
                                    else "article"
                                )
                                content_items[content_item_id] = {
                                    "id": content_item_id,
                                    "ft": text,
                                    "tp": metadata.get("tp", default_type),
                                    "lg": metadata.get("orig_lg"),
                                }

            except Exception as e:
                log.error("Error processing canonical file %s: %s", input_file, e)
                continue

        if self.image_captions:
            self._add_image_captions(content_items, content_item_metadata)

        # Clean up text for all content items
        for content_item in content_items.values():
            content_item["ft"] = " ".join(content_item["ft"].split())

        log.info(
            "Extracted %d content items from %d canonical %s files with prefix %s",
            len(content_items),
            len(input_files),
            self.canonical_input_kind,
            self.infile,
        )

        return content_items

    @staticmethod
    def _add_image_captions(
        content_items: Dict[str, dict], content_item_metadata: Dict[str, dict]
    ) -> None:
        """Use the caption (``m.t``) as the text of image content items.

        The language of an image item is the language of its caption. Images
        without a caption are not added.

        :param Dict[str, dict] content_items: Content items, updated in place
        :param Dict[str, dict] content_item_metadata: Metadata from the issue file
        """
        for content_item_id, metadata in content_item_metadata.items():
            if metadata["tp"] != "image":
                continue
            caption = metadata["title"]
            if not isinstance(caption, str) or not caption.strip():
                continue
            content_items[content_item_id] = {
                "id": content_item_id,
                "ft": caption,
                "tp": metadata["tp"],
                "lg": metadata["orig_lg"],
            }

    def next_contentitem(self) -> Iterable[dict]:
        """Yield each content item from the input file."""
        if self.format == "canonical":
            # For canonical format, first build all content items from records.
            content_items = self._build_content_items_from_canonical()
            for content_item in content_items.values():
                yield content_item
        else:
            # Original rebuilt format processing
            if self.infile.startswith("s3://"):
                transport_params = {"client": self.s3_client}
            else:
                transport_params = {}
            with smart_open.open(
                self.infile, transport_params=transport_params, encoding="utf-8"
            ) as reader:
                for line in reader:
                    if line.strip():
                        yield normalize_rebuilt_item(json.loads(line))


def main():
    import argparse

    DESCRIPTION = (
        "Identify languages and their probabilities with different LID systems."
    )

    EPILOG = (
        "All tools use two-letter ISO 639-1 codes, except wp_ft which "
        "recognizes additional languages identifiable only by 3 letter codes."
    )
    parser = argparse.ArgumentParser(description=DESCRIPTION, epilog=EPILOG)

    # Input and Output Files
    parser.add_argument(
        "-i",
        "--infile",
        default="/dev/stdin",
        help=(
            "Path to input file. For rebuilt format: single file path. For canonical"
            " format: S3 prefix (e.g.,"
            " s3://bucket/NEWSPAPER/pages/NEWSPAPER-YEAR/NEWSPAPER-) or single file"
            " path (default %(default)s)"
        ),
    )
    parser.add_argument(
        "-o",
        "--outfile",
        default="/dev/stdout",
        help="path to output file for impresso lid json format (default %(default)s)",
    )

    # Format Selection
    parser.add_argument(
        "--format",
        choices=["rebuilt", "canonical"],
        default="rebuilt",
        help=(
            "input format type: 'rebuilt' for traditional format or 'canonical' for"
            " page schema format (default %(default)s)"
        ),
    )
    parser.add_argument(
        "--canonical-input-kind",
        choices=["pages", "audios"],
        default="pages",
        help=(
            "canonical record kind to read when --format=canonical: pages or audios "
            "(default %(default)s)"
        ),
    )

    # Issue file for canonical format
    parser.add_argument(
        "--issue-file",
        help=(
            "Path to issue metadata file (required for canonical format). "
            "Example: s3://bucket/NEWSPAPER/issues/NEWSPAPER-YEAR.issue.jsonl.bz2"
        ),
        metavar="FILE",
    )

    # Language Identification Systems
    parser.add_argument(
        "--lids",
        nargs="+",
        default=[
            "langdetect",
            "langid",
            "impresso_ft",
            "wp_ft",
            "impresso_langident_pipeline",
            "lingua",
        ],
        choices=[
            "langdetect",
            "langid",
            "impresso_ft",
            "wp_ft",
            "impresso_langident_pipeline",
            "lingua",
        ],
        metavar="LID",
        help=(
            "names of all LID systems (e.g. langdetect, langid) to use. Do not add"
            " orig_lg here! %(default)s"
        ),
    )

    # Models
    parser.add_argument(
        "--impresso-ft",
        default=None,
        help="binary fasttext LID impresso model labeled impresso_ft in the output)",
        metavar="FILE",
    )
    parser.add_argument(
        "--wp-ft",
        default=None,
        help="binary fasttext wikipedia LID model labeled wp_ft in the output ",
        metavar="FT2",
    )

    # Text Length and Precision
    parser.add_argument(
        "-m",
        "--minimal-text-length",
        default=20,
        type=int,
        help=(
            "minimal text length of content items to apply automatic language"
            " identification (default %(default)s)"
        ),
    )
    parser.add_argument(
        "--round-ndigits",
        default=3,
        type=int,
        help="round floats in the output to n digits (default %(default)s)",
    )

    # Logging and Verbosity
    parser.add_argument(
        "--log-file", dest="log_file", help="Write log to FILE", metavar="FILE"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level (default: %(default)s)",
    )

    # Version Information
    parser.add_argument(
        "--git-describe",
        type=str,
        default="",
        help=(
            "output of git describe command for ingesting git version into JSON as"
            " version string"
        ),
    )

    # Add alphabetical_ratio_threshold to command-line arguments
    parser.add_argument(
        "--alphabetical-ratio-threshold",
        default=0.0,
        type=float,
        help=(
            "Threshold for alphabetical ratio below which language identification is"
            " skipped (default %(default)s)"
        ),
    )

    # Debug option
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Include full text content in output for debugging purposes",
    )

    # Add OCR QA option
    parser.add_argument(
        "--ocrqa",
        action="store_true",
        help=(
            "Enable OCR quality assessment using impresso_pipelines.ocrqa for all"
            " supported languages"
        ),
    )
    parser.add_argument(
        "--ocrqa-repo",
        type=str,
        default=None,
        help=(
            "Hugging Face repository ID for OCR QA models. If not specified, uses"
            " the default repository from OCRQAPipeline"
        ),
    )
    parser.add_argument(
        "--ocrqa-version",
        type=str,
        default="main",
        help=(
            "Repository revision (branch, tag, or commit hash) for OCR QA models"
            " (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--langident-repo",
        type=str,
        default=None,
        help=(
            "Hugging Face repository ID of the impresso_langident_pipeline model. If"
            " not specified, uses the default repository from LangIdentPipeline"
        ),
    )
    parser.add_argument(
        "--langident-revision",
        type=str,
        default=LANGIDENT_REVISION,
        help=(
            "Repository revision (branch, tag, or commit hash) of the"
            " impresso_langident_pipeline model. With 'main', the newest published"
            " model is used (default: %(default)s, i.e. v1.0.0)"
        ),
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help=(
            "Load Hugging Face-backed pipeline assets from local files only when"
            " supported by the downstream impresso_pipelines models."
        ),
    )

    parser.add_argument(
        "--image-captions",
        action="store_true",
        help=(
            "Identify the language of image captions (m.t in the issue file) and"
            " output captioned images as content items. Off by default to keep the"
            " behavior of older configurations."
        ),
    )

    arguments = parser.parse_args()

    # Validate format-specific requirements
    if arguments.format == "canonical" and not arguments.issue_file:
        parser.error("--issue-file is required when using --format=canonical")

    setup_logging(arguments.log_level, arguments.log_file, logger=log)

    log.info("%s", arguments)

    try:
        # Directly call LanguageIdentifier with relevant arguments
        processor = ImpressoLanguageIdentifierSystems(
            infile=arguments.infile,
            outfile=arguments.outfile,
            impresso_ft=arguments.impresso_ft,
            wp_ft=arguments.wp_ft,
            minimal_text_length=arguments.minimal_text_length,
            lids=arguments.lids,
            round_ndigits=arguments.round_ndigits,
            git_describe=arguments.git_describe,
            alphabetical_ratio_threshold=arguments.alphabetical_ratio_threshold,
            format=arguments.format,
            debug=arguments.debug,
            issue_file=arguments.issue_file,
            ocrqa=arguments.ocrqa,
            ocrqa_repo=arguments.ocrqa_repo,
            ocrqa_version=arguments.ocrqa_version,
            langident_repo=arguments.langident_repo,
            langident_revision=arguments.langident_revision,
            local_files_only=arguments.local_files_only,
            canonical_input_kind=arguments.canonical_input_kind,
            image_captions=arguments.image_captions,
        )
        processor.run()
    except Exception as e:
        log.error("Language identification systems failed: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
