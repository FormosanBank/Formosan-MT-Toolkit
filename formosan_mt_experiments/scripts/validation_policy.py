"""Independent provenance, quality, ratio, and leakage validation."""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from experiment_config import (
    load_corpus_pipeline_config,
)
from mt_common import (
    add_normalized_columns,
    bool_series,
    evaluation_candidate_mask,
    mt_standard_contract,
    source_corpus,
    train_only_rows,
    variant_row_mask,
    weighted_apportioned_counts,
)
from validation_similarity import (
    ValidationNgramIndex,
    add_validation_keys,
    pairwise_leakage,
)

PIPELINE_DEFAULTS = load_corpus_pipeline_config()
SPLIT_DEFAULTS = PIPELINE_DEFAULTS["splits"]
MAX_TRAINING_UNITS_PER_SIDE = PIPELINE_DEFAULTS["cleaning"][
    "max_training_units_per_side"
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "local"))
from corpus_quality import (  # noqa: E402
    english_language_quality,
    has_malformed_escaping,
    has_unbalanced_target_delimiters,
    lexical_quality_reason,
    target_gloss_reason,
    target_metadata_reason,
)

EVAL_SPLITS = {"validate", "valid", "val", "test"}
# Validation and test are drawn the same way, so their lengths should match.
# A language fails only when the gap is both large and far outside chance.
LENGTH_BALANCE_MAX_EFFECT = 0.2
LENGTH_BALANCE_MIN_Z = 4.0
REQUIRED_PROVENANCE = {
    "row_id",
    "source_record_id",
    "repository",
    "repository_commit",
    "xml_path",
    "xml_id",
    "xml_element_index",
    "kindOf",
    "standard_namespace",
    "standard_origin",
    "standard_after_qc_sha256",
    "qc_transform_id",
    "qc_revision",
    "row_type",
    "xml_unit_context",
    "formosan_original_raw",
    "formosan_source_standard",
    "formosan_mt_standard",
    "mt_standard_sha256",
    "mt_normalization_status",
    "mt_normalization_confidence",
    "mt_eval_eligible",
    "mt_standard_profile",
    "mt_standard_profile_sha256",
    "source",
    "dialect",
}


def validate_provenance(frame: pd.DataFrame) -> dict[str, object]:
    missing_columns = sorted(REQUIRED_PROVENANCE - set(frame.columns))
    empty_counts = {
        column: int(frame[column].astype(str).str.strip().eq("").sum())
        for column in sorted(REQUIRED_PROVENANCE & set(frame.columns))
        if column not in {"xml_id", "dialect", "formosan_original_raw"}
    }
    empty_counts = {
        column: count
        for column, count in empty_counts.items()
        if count
    }
    duplicate_row_ids = (
        int(frame["row_id"].astype(str).duplicated().sum())
        if "row_id" in frame
        else len(frame)
    )
    non_standard = (
        int(
            (
                ~frame["kindOf"]
                .astype(str)
                .str.strip()
                .str.lower()
                .eq("standard")
            ).sum()
        )
        if "kindOf" in frame
        else len(frame)
    )
    try:
        mt_profile = mt_standard_contract(frame, context="corpus validation input")
        mt_contract_error = ""
    except SystemExit as exc:
        mt_profile = {}
        mt_contract_error = str(exc)
    return {
        "missing_columns": missing_columns,
        "empty_required_values": empty_counts,
        "duplicate_row_ids": duplicate_row_ids,
        "non_standard_rows": non_standard,
        "mt_standardization": mt_profile,
        "mt_standard_contract_error": mt_contract_error,
        "ok": (
            not missing_columns
            and not empty_counts
            and duplicate_row_ids == 0
            and non_standard == 0
            and not mt_contract_error
        ),
    }


def validate_test_length_balance(
    keyed: pd.DataFrame,
    split: pd.Series,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Compare validation and test pair lengths within each language.

    The effect is the difference in mean pair length in pooled standard
    deviations. Checkpoints are selected on validation and reported on test,
    so a validation set that is systematically longer or shorter than test
    makes both numbers misleading.
    """
    units = (keyed["_formosan_tokens"] + keyed["_target_tokens"]).astype(float)
    report: dict[str, dict[str, float]] = {}
    failures: dict[str, dict[str, float]] = {}
    for language, indexes in keyed.groupby("lang_code", sort=True).groups.items():
        language_split = split.loc[indexes]
        validate = units.loc[indexes][language_split.eq("validate")]
        test = units.loc[indexes][language_split.eq("test")]
        if len(validate) < 2 or len(test) < 2:
            continue
        pooled = math.sqrt((validate.var(ddof=1) + test.var(ddof=1)) / 2)
        effect = float((validate.mean() - test.mean()) / pooled) if pooled else 0.0
        values = {
            "validate_mean_units": round(float(validate.mean()), 3),
            "test_mean_units": round(float(test.mean()), 3),
            "standardized_difference": round(effect, 4),
            "z": round(effect / math.sqrt(1 / len(validate) + 1 / len(test)), 2),
        }
        report[str(language)] = values
        if abs(effect) > LENGTH_BALANCE_MAX_EFFECT and abs(values["z"]) > LENGTH_BALANCE_MIN_Z:
            failures[str(language)] = values
    return report, failures


def validate_splits(
    frame: pd.DataFrame,
    *,
    target_col: str,
    min_test_ratio: float,
    min_validate_ratio: float,
    min_test_rows: int,
    min_validate_rows: int,
    ngram_threshold: float,
    min_formosan_tokens: int = SPLIT_DEFAULTS["min_formosan_tokens"],
    min_target_tokens: int = SPLIT_DEFAULTS["min_target_tokens"],
    min_combined_tokens: int = SPLIT_DEFAULTS["min_combined_tokens"],
    min_punctuated_combined_tokens: int = SPLIT_DEFAULTS[
        "min_punctuated_combined_tokens"
    ],
    max_eval_units_per_side: int = SPLIT_DEFAULTS["max_eval_units_per_side"],
    source_ratio_tolerance: float = SPLIT_DEFAULTS["source_ratio_tolerance"],
    require_human_eval: bool = True,
    require_document_holdout: bool = False,
    split_report: dict[str, object] | None = None,
) -> dict[str, object]:
    target_language = (
        "chinese" if target_col == "chinese_sentence" else "english"
    )
    normalized = add_normalized_columns(
        frame,
        target_col=target_col,
        target_lang=target_language,
    )
    keyed = add_validation_keys(normalized, target_col=target_col)
    if "source_corpus" in keyed.columns:
        keyed["_source_corpus"] = keyed["source_corpus"].astype(str)
    else:
        keyed["_source_corpus"] = keyed["source"].map(source_corpus)
    split = keyed["split"].astype(str).str.strip().str.lower()
    unknown_splits = sorted(set(split) - {"train", "validate", "test"})
    train = keyed[split.eq("train")]
    test = keyed[split.eq("test")]
    validate = keyed[split.eq("validate")]
    evaluation = keyed[split.isin(EVAL_SPLITS)]
    formosan_ngram_index = ValidationNgramIndex(
        keyed,
        "_formosan_key",
        by_language=True,
        threshold=ngram_threshold,
    )
    target_ngram_index = ValidationNgramIndex(
        keyed,
        "_target_key",
        by_language=False,
        threshold=ngram_threshold,
    )

    pivot_origin = keyed.get(
        "pivot_origin",
        pd.Series("original", index=keyed.index),
    ).astype(str)
    variant_mask = variant_row_mask(keyed)
    train_only = train_only_rows(keyed)
    synthetic_eval_rows = int(
        (pivot_origin.eq("synthetic") & split.isin(EVAL_SPLITS)).sum()
    )
    variant_eval_rows = int((variant_mask & split.isin(EVAL_SPLITS)).sum())
    row_split = pd.Series(split.to_numpy(), index=keyed["row_id"].astype(str))
    variant_indexes = keyed.index[variant_mask]
    if "variant_of" in keyed.columns:
        variant_base = (
            keyed.loc[variant_indexes, "variant_of"].astype(str).str.strip()
        )
    else:
        variant_base = pd.Series(dtype="object")
    mapped_base_split = variant_base.map(row_split)
    variant_base_eval_rows = int(
        (
            split.loc[variant_indexes].eq("train")
            & mapped_base_split.isin(EVAL_SPLITS)
        ).sum()
    )
    variant_unknown_base_rows = int(
        (
            split.loc[variant_indexes].eq("train")
            & mapped_base_split.isna()
        ).sum()
    )
    mt_eval_eligible = bool_series(
        keyed["mt_eval_eligible"],
        context="corpus validation input:mt_eval_eligible",
    )
    mt_ineligible_eval_rows = int((~mt_eval_eligible & split.isin(EVAL_SPLITS)).sum())
    ambiguous_normalization_eval_rows = int(
        (
            keyed["mt_normalization_confidence"].astype(str).eq("ambiguous")
            & split.isin(EVAL_SPLITS)
        ).sum()
    )
    lexical_eval_rows = int(
        (
            keyed["row_type"]
            .astype(str)
            .str.lower()
            .isin({"lexeme", "morpheme"})
            & split.isin(EVAL_SPLITS)
        ).sum()
    )
    non_sentence_eval_rows = int(
        (
            ~keyed["row_type"].astype(str).str.lower().eq("sentence")
            & split.isin(EVAL_SPLITS)
        ).sum()
    )
    translation_kind = keyed.get(
        "translation_kind",
        pd.Series("", index=keyed.index),
    ).astype(str).str.strip().str.casefold().str.replace(
        r"[\s_]+", "-", regex=True
    )
    gloss_translation_rows = int(
        translation_kind.isin({"gloss", "interlinear-gloss"}).sum()
    )
    annotation_gloss_rows = int(
        keyed[target_col]
        .astype(str)
        .map(
            lambda target: bool(
                target_gloss_reason(
                    target,
                    translation_kind="",
                    target_language=target_language,
                )
            )
        )
        .sum()
    )
    target_metadata_rows = sum(
        bool(target_metadata_reason(target, source=source))
        for source, target in zip(
            keyed["formosan_sentence"].astype(str),
            keyed[target_col].astype(str),
            strict=True,
        )
    )
    malformed_escaping_rows = int(
        keyed["formosan_sentence"].astype(str).map(has_malformed_escaping).sum()
        + keyed[target_col].astype(str).map(has_malformed_escaping).sum()
    )
    target_language_mismatch_rows = 0
    uncertain_target_language_eval_rows = 0
    if target_language == "english":
        english_quality = keyed[target_col].astype(str).map(
            english_language_quality
        )
        target_language_mismatch_rows = int(
            english_quality.map(lambda result: bool(result[0])).sum()
        )
        uncertain_target_language_eval_rows = int(
            (
                split.isin(EVAL_SPLITS)
                & english_quality.map(
                    lambda result: "english_language_uncertain" in result[1]
                )
            ).sum()
        )
    unbalanced_target_eval_rows = int(
        (
            split.isin(EVAL_SPLITS)
            & keyed[target_col].astype(str).map(has_unbalanced_target_delimiters)
        ).sum()
    )
    unit_context = keyed.get(
        "xml_unit_context",
        pd.Series("", index=keyed.index),
    )
    lexical_mask = keyed["row_type"].astype(str).str.casefold().isin(
        {"lexeme", "morpheme"}
    )
    lexical_rows = keyed[lexical_mask]
    lexical_quality_rows = sum(
        bool(
            lexical_quality_reason(
                target,
                row_type=row_type,
                xml_unit_context=context,
                target_language=target_language,
            )
        )
        for target, row_type, context in zip(
            lexical_rows[target_col].astype(str),
            lexical_rows["row_type"],
            unit_context.loc[lexical_rows.index],
            strict=True,
        )
    )
    candidate = evaluation_candidate_mask(
        keyed,
        min_formosan_tokens=min_formosan_tokens,
        min_target_tokens=min_target_tokens,
        min_combined_tokens=min_combined_tokens,
        min_punctuated_combined_tokens=min_punctuated_combined_tokens,
        max_eval_units_per_side=max_eval_units_per_side,
    )
    lexical_like_eval_rows = int(
        (split.isin(EVAL_SPLITS) & ~candidate).sum()
    )
    model_length_overflow_rows = int(
        (
            keyed["_formosan_tokens"].gt(MAX_TRAINING_UNITS_PER_SIDE)
            | keyed["_target_tokens"].gt(MAX_TRAINING_UNITS_PER_SIDE)
        ).sum()
    )

    ratios: dict[str, dict[str, object]] = {}
    ratio_failures: dict[str, dict[str, object]] = {}
    split_report_errors: list[str] = []
    report_languages = (
        split_report.get("languages", {})
        if isinstance(split_report, dict)
        else {}
    )
    if split_report is not None:
        if split_report.get("complete") is not True:
            split_report_errors.append("split report is incomplete")
        if split_report.get("ratio_basis") != SPLIT_DEFAULTS["ratio_basis"]:
            split_report_errors.append("split report ratio basis does not match policy")
        if split_report.get("target_language") != target_language:
            split_report_errors.append("split report target language does not match corpus")
        if (
            split_report.get("synthetic_eval_policy")
            != SPLIT_DEFAULTS["synthetic_eval_policy"]
        ):
            split_report_errors.append(
                "split report synthetic evaluation policy does not match policy"
            )
        expected_human_ratios = {
            "train": round(1.0 - min_test_ratio - min_validate_ratio, 12),
            "test": min_test_ratio,
            "validate": min_validate_ratio,
        }
        if split_report.get("required_human_ratios") != expected_human_ratios:
            split_report_errors.append(
                "split report human ratios do not match validation policy"
            )
        expected_capacity_policy = {
            name: SPLIT_DEFAULTS[name]
            for name in ("max_eval_share_of_eligible", "min_capped_share_of_target")
        }
        if split_report.get("evaluation_capacity_policy") != expected_capacity_policy:
            split_report_errors.append(
                "split report evaluation capacity policy does not match validation"
            )
        expected_length_policy = {
            "min_formosan_tokens": min_formosan_tokens,
            "min_target_tokens": min_target_tokens,
            "min_combined_tokens": min_combined_tokens,
            "min_punctuated_combined_tokens": min_punctuated_combined_tokens,
            "max_eval_units_per_side": max_eval_units_per_side,
        }
        if split_report.get("evaluation_length_policy") != expected_length_policy:
            split_report_errors.append(
                "split report evaluation length policy does not match validation"
            )
    for language, group in keyed.groupby("lang_code", sort=True):
        language_key = str(language)
        group_candidate = candidate.loc[group.index]
        eligible_group = group[group_candidate]
        group_split = group["split"].astype(str).str.lower()
        group_synthetic = pivot_origin.loc[group.index].eq("synthetic")
        group_train_only = train_only.loc[group.index]
        human_rows = int((~group_train_only).sum())
        report_language = report_languages.get(language_key, {})
        reported_human_rows = int(report_language.get("human_rows", human_rows))
        test_rows = int(group_split.eq("test").sum())
        validate_rows = int(group_split.eq("validate").sum())
        required_test = int(
            report_language.get(
                "target_test_rows",
                max(math.ceil(human_rows * min_test_ratio), min_test_rows),
            )
        )
        required_validate = int(
            report_language.get(
                "target_validate_rows",
                max(math.ceil(human_rows * min_validate_ratio), min_validate_rows),
            )
        )
        assignment_tolerance = int(
            report_language.get("assignment_tolerance_rows", 0)
        )
        values = {
            "rows": len(group),
            "human_rows": human_rows,
            "synthetic_rows": int(group_synthetic.sum()),
            "variant_rows": int(variant_mask.loc[group.index].sum()),
            "train_only_rows": int(group_train_only.sum()),
            "reported_human_rows": reported_human_rows,
            "output_rows": len(group),
            "eligible_sentence_rows": len(eligible_group),
            "train": int(group_split.eq("train").sum()),
            "test": test_rows,
            "validate": validate_rows,
            "test_ratio": test_rows / max(human_rows, 1),
            "validate_ratio": validate_rows / max(human_rows, 1),
            "final_test_ratio": test_rows / max(len(group), 1),
            "final_validate_ratio": validate_rows / max(len(group), 1),
            "required_test": required_test,
            "required_validate": required_validate,
            "assignment_tolerance_rows": assignment_tolerance,
        }
        ratios[language_key] = values
        if split_report is not None:
            ratio_mismatch = reported_human_rows != human_rows or (
                abs(test_rows - required_test) > assignment_tolerance
                or abs(validate_rows - required_validate) > assignment_tolerance
            )
        else:
            ratio_mismatch = (
                reported_human_rows != human_rows
                or test_rows < required_test
                or validate_rows < required_validate
            )
        if ratio_mismatch:
            ratio_failures[language_key] = values
    missing_report_languages = sorted(set(report_languages) - set(ratios))
    if missing_report_languages:
        split_report_errors.append(
            "split report languages absent from corpus: "
            + ", ".join(missing_report_languages)
        )

    source_ratios: dict[str, dict[str, dict[str, object]]] = {}
    source_ratio_failures: dict[str, dict[str, dict[str, object]]] = {}
    source_distribution_tvd: dict[str, dict[str, float]] = {}
    for language, language_frame in keyed.groupby("lang_code", sort=True):
        language_key = str(language)
        language_train_only = train_only.loc[language_frame.index]
        human_language = language_frame[~language_train_only]
        eligible_language = language_frame[
            candidate.loc[language_frame.index] & ~language_train_only
        ]
        report_sources = (
            split_report.get("source_strata", {}).get(language_key, {})
            if isinstance(split_report, dict)
            else {}
        )
        if report_sources:
            all_distribution = Counter(
                {
                    str(source): int(
                        values.get("human_input_rows", values["input_rows"])
                    )
                    for source, values in report_sources.items()
                }
            )
            evaluation_targets = {
                str(source): int(values["target_test_rows"])
                + int(values["target_validate_rows"])
                for source, values in report_sources.items()
            }
            validate_targets = {
                str(source): int(values["target_validate_rows"])
                for source, values in report_sources.items()
            }
        else:
            all_distribution = Counter(human_language["_source_corpus"])
            eligible_distribution = Counter(eligible_language["_source_corpus"])
            language_test = max(
                math.ceil(len(human_language) * min_test_ratio),
                min_test_rows,
            )
            language_validate = max(
                math.ceil(len(human_language) * min_validate_ratio),
                min_validate_rows,
            )
            evaluation_targets = weighted_apportioned_counts(
                all_distribution,
                eligible_distribution,
                language_test + language_validate,
            )
            validate_targets = weighted_apportioned_counts(
                evaluation_targets,
                evaluation_targets,
                language_validate,
            )
        source_ratios[language_key] = {}
        source_ratio_failures[language_key] = {}
        source_distribution_tvd[language_key] = {}
        for split_name in ("test", "validate"):
            distribution = Counter(
                eligible_language[
                    eligible_language["split"].astype(str).str.lower().eq(split_name)
                ]["_source_corpus"]
            )
            total = sum(distribution.values())
            all_total = sum(all_distribution.values())
            source_distribution_tvd[language_key][split_name] = 0.5 * sum(
                abs(
                    all_distribution[source] / max(all_total, 1)
                    - distribution[source] / max(total, 1)
                )
                for source in set(all_distribution) | set(distribution)
            )
        output_sources = {
            str(source): source_frame
            for source, source_frame in language_frame.groupby(
                "_source_corpus", sort=True
            )
        }
        for source in sorted(set(output_sources) | set(all_distribution)):
            source_frame = output_sources.get(
                source,
                language_frame.iloc[0:0],
            )
            source_key = str(source)
            source_split = source_frame["split"].astype(str).str.lower()
            total = int(all_distribution.get(source_key, len(source_frame)))
            source_human = ~train_only.loc[source_frame.index]
            eligible_rows = int(
                (candidate.loc[source_frame.index] & source_human).sum()
            )
            test_rows = int(source_split.eq("test").sum())
            validate_rows = int(source_split.eq("validate").sum())
            target_validate = validate_targets.get(source_key, 0)
            target_test = evaluation_targets.get(source_key, 0) - target_validate
            row_tolerance = int(
                report_sources.get(source_key, {}).get(
                    "assignment_tolerance_rows",
                    max(1, math.ceil(total * source_ratio_tolerance)),
                )
            )
            required_test = max(0, target_test - row_tolerance)
            required_validate = max(0, target_validate - row_tolerance)
            allowed_test = target_test + row_tolerance
            allowed_validate = target_validate + row_tolerance
            values = {
                "rows": total,
                "eligible_sentence_rows": eligible_rows,
                "train": int(source_split.eq("train").sum()),
                "test": test_rows,
                "validate": validate_rows,
                "test_ratio": test_rows / max(total, 1),
                "validate_ratio": validate_rows / max(total, 1),
                "target_test": target_test,
                "target_validate": target_validate,
                "test_bounds": [required_test, allowed_test],
                "validate_bounds": [required_validate, allowed_validate],
            }
            source_ratios[language_key][source_key] = values
            if not (
                required_test <= test_rows <= allowed_test
                and required_validate <= validate_rows <= allowed_validate
            ):
                source_ratio_failures[language_key][source_key] = values
        if not source_ratio_failures[language_key]:
            source_ratio_failures.pop(language_key)

    train_eval = pairwise_leakage(
        train,
        evaluation,
        target_by_language=True,
        formosan_ngram_index=formosan_ngram_index,
        target_ngram_index=target_ngram_index,
    )
    validate_test = pairwise_leakage(
        test,
        validate,
        target_by_language=True,
        formosan_ngram_index=formosan_ngram_index,
        target_ngram_index=target_ngram_index,
    )
    validate_test_cross_language_diagnostic = pairwise_leakage(
        test,
        validate,
        formosan_ngram_index=formosan_ngram_index,
        target_ngram_index=target_ngram_index,
    )
    duplicate_pairs = int(keyed["_pair_key"].duplicated().sum())
    length_balance, length_balance_failures = validate_test_length_balance(keyed, split)
    ok = (
        not unknown_splits
        and not ratio_failures
        and not source_ratio_failures
        and not length_balance_failures
        and not split_report_errors
        and (
            not require_human_eval
            or (synthetic_eval_rows == 0 and variant_eval_rows == 0)
        )
        and variant_base_eval_rows == 0
        and variant_unknown_base_rows == 0
        and mt_ineligible_eval_rows == 0
        and ambiguous_normalization_eval_rows == 0
        and lexical_eval_rows == 0
        and non_sentence_eval_rows == 0
        and lexical_like_eval_rows == 0
        and model_length_overflow_rows == 0
        and gloss_translation_rows == 0
        and annotation_gloss_rows == 0
        and target_metadata_rows == 0
        and malformed_escaping_rows == 0
        and target_language_mismatch_rows == 0
        and uncertain_target_language_eval_rows == 0
        and unbalanced_target_eval_rows == 0
        and lexical_quality_rows == 0
        and duplicate_pairs == 0
        and bool(train_eval["ok"])
        and bool(validate_test["ok"])
        and (
            not require_document_holdout
            or (
                bool(train_eval["document_disjoint"])
                and bool(validate_test["document_disjoint"])
            )
        )
    )
    return {
        "ok": ok,
        "unknown_splits": unknown_splits,
        "duplicate_pairs": duplicate_pairs,
        "synthetic_eval_rows": synthetic_eval_rows,
        "variant_eval_rows": variant_eval_rows,
        "variant_base_eval_rows": variant_base_eval_rows,
        "variant_unknown_base_rows": variant_unknown_base_rows,
        "synthetic_eval_allowed": not require_human_eval,
        "mt_ineligible_eval_rows": mt_ineligible_eval_rows,
        "ambiguous_normalization_eval_rows": ambiguous_normalization_eval_rows,
        "lexical_eval_rows": lexical_eval_rows,
        "non_sentence_eval_rows": non_sentence_eval_rows,
        "lexical_like_eval_rows": lexical_like_eval_rows,
        "model_length_overflow_rows": model_length_overflow_rows,
        "gloss_translation_rows": gloss_translation_rows,
        "annotation_gloss_rows": annotation_gloss_rows,
        "target_metadata_rows": target_metadata_rows,
        "malformed_escaping_rows": malformed_escaping_rows,
        "target_language_mismatch_rows": target_language_mismatch_rows,
        "uncertain_target_language_eval_rows": uncertain_target_language_eval_rows,
        "unbalanced_target_eval_rows": unbalanced_target_eval_rows,
        "lexical_quality_rows": lexical_quality_rows,
        "train_evaluation": train_eval,
        "validate_test": validate_test,
        "validate_test_cross_language_diagnostic": (
            validate_test_cross_language_diagnostic
        ),
        "required_human_ratios": {
            "train": round(1.0 - min_test_ratio - min_validate_ratio, 12),
            "test": min_test_ratio,
            "validate": min_validate_ratio,
        },
        "minimum_evaluation_rows": {
            "min_test_rows": min_test_rows,
            "min_validate_rows": min_validate_rows,
        },
        "ratio_basis": SPLIT_DEFAULTS["ratio_basis"],
        "split_report_errors": split_report_errors,
        "ratios_by_language": ratios,
        "ratio_failures": ratio_failures,
        "ratios_by_language_and_source": source_ratios,
        "source_ratio_failures": source_ratio_failures,
        "source_distribution_total_variation": source_distribution_tvd,
        "source_ratio_tolerance": source_ratio_tolerance,
        "validate_test_length_balance": length_balance,
        "validate_test_length_failures": length_balance_failures,
        "ngram_jaccard_threshold": ngram_threshold,
    }


def validate_heldout_sources(
    frame: pd.DataFrame,
    *,
    target_col: str,
    withheld_sources: dict[str, dict],
    min_source_human_sentence_pairs: int,
    max_source_human_sentence_fraction: float,
    ngram_threshold: float,
    min_formosan_tokens: int = SPLIT_DEFAULTS["min_formosan_tokens"],
    min_target_tokens: int = SPLIT_DEFAULTS["min_target_tokens"],
    min_combined_tokens: int = SPLIT_DEFAULTS["min_combined_tokens"],
    min_punctuated_combined_tokens: int = SPLIT_DEFAULTS[
        "min_punctuated_combined_tokens"
    ],
    max_eval_units_per_side: int = SPLIT_DEFAULTS["max_eval_units_per_side"],
) -> dict[str, object]:
    """Verify the held-out source tier rule from the emitted CSV.

    The tier trains and validates on the remaining sources and scores the
    withheld sources as test. This check fails when a withheld source reaches
    train or validation, when another source reaches test, when a withheld
    source falls outside the size bounds, when sources are withheld but no test
    rows remain, or when leakage survives between splits. A single withheld
    source with no eligible test rows is reported but is not a failure.
    """
    target_language = (
        "chinese" if target_col == "chinese_sentence" else "english"
    )
    normalized = add_normalized_columns(
        frame,
        target_col=target_col,
        target_lang=target_language,
    )
    keyed = add_validation_keys(normalized, target_col=target_col)
    keyed["_source_corpus"] = keyed["source"].map(source_corpus)
    split = keyed["split"].astype(str).str.strip().str.lower()
    unknown_splits = sorted(set(split) - {"train", "validate", "test"})
    withheld_pairs = {
        (str(language), str(source))
        for language, values in withheld_sources.items()
        for source in values.get("sources", {})
    }
    withheld = pd.Series(
        [
            (language, source) in withheld_pairs
            for language, source in zip(
                keyed["lang_code"].astype(str),
                keyed["_source_corpus"].astype(str),
                strict=True,
            )
        ],
        index=keyed.index,
    )
    test = keyed[split.eq("test")]
    validate = keyed[split.eq("validate")]
    train = keyed[split.eq("train")]
    evaluation = keyed[split.isin(EVAL_SPLITS)]

    withheld_test_counts = (
        test[withheld.loc[test.index]]
        .groupby(["lang_code", "_source_corpus"], sort=True)
        .size()
    )
    withheld_test_rows = {
        (str(language), str(source)): int(count)
        for (language, source), count in withheld_test_counts.items()
    }
    missing_withheld_sources = sorted(
        f"{language}/{source}"
        for language, source in withheld_pairs
        if not withheld_test_rows.get((language, source))
    )
    source_size_violations: dict[str, dict[str, object]] = {}
    for language, values in withheld_sources.items():
        language_key = str(language)
        language_total = int(values.get("language_human_sentence_pairs", 0))
        max_rows = math.floor(
            language_total * max_source_human_sentence_fraction
        )
        for source, record in values.get("sources", {}).items():
            pairs = int(record.get("human_sentence_pairs", 0))
            violations: list[str] = []
            if pairs < min_source_human_sentence_pairs:
                violations.append("below_minimum_human_sentence_pairs")
            if language_total and pairs > max_rows:
                violations.append("above_maximum_language_fraction")
            if violations:
                source_size_violations.setdefault(language_key, {})[
                    str(source)
                ] = {
                    "human_sentence_pairs": pairs,
                    "language_human_sentence_pairs": language_total,
                    "max_rows": max_rows,
                    "violations": violations,
                }

    pivot_origin = keyed.get(
        "pivot_origin",
        pd.Series("original", index=keyed.index),
    ).astype(str)
    synthetic_eval_rows = int(
        (pivot_origin.eq("synthetic") & split.isin(EVAL_SPLITS)).sum()
    )
    mt_eval_eligible = bool_series(
        keyed["mt_eval_eligible"],
        context="held-out source validation input:mt_eval_eligible",
    )
    mt_ineligible_eval_rows = int(
        (~mt_eval_eligible & split.isin(EVAL_SPLITS)).sum()
    )
    ambiguous_normalization_eval_rows = int(
        (
            keyed["mt_normalization_confidence"].astype(str).eq("ambiguous")
            & split.isin(EVAL_SPLITS)
        ).sum()
    )
    lexical_eval_rows = int(
        (
            keyed["row_type"]
            .astype(str)
            .str.lower()
            .isin({"lexeme", "morpheme"})
            & split.isin(EVAL_SPLITS)
        ).sum()
    )
    non_sentence_eval_rows = int(
        (
            ~keyed["row_type"].astype(str).str.lower().eq("sentence")
            & split.isin(EVAL_SPLITS)
        ).sum()
    )
    candidate = evaluation_candidate_mask(
        keyed,
        min_formosan_tokens=min_formosan_tokens,
        min_target_tokens=min_target_tokens,
        min_combined_tokens=min_combined_tokens,
        min_punctuated_combined_tokens=min_punctuated_combined_tokens,
        max_eval_units_per_side=max_eval_units_per_side,
    )
    lexical_like_eval_rows = int((split.isin(EVAL_SPLITS) & ~candidate).sum())
    duplicate_pairs = int(keyed["_pair_key"].duplicated().sum())

    formosan_ngram_index = ValidationNgramIndex(
        keyed,
        "_formosan_key",
        by_language=True,
        threshold=ngram_threshold,
    )
    target_ngram_index = ValidationNgramIndex(
        keyed,
        "_target_key",
        by_language=False,
        threshold=ngram_threshold,
    )
    train_eval = pairwise_leakage(
        train,
        evaluation,
        target_by_language=True,
        formosan_ngram_index=formosan_ngram_index,
        target_ngram_index=target_ngram_index,
    )
    validate_test = pairwise_leakage(
        test,
        validate,
        target_by_language=True,
        formosan_ngram_index=formosan_ngram_index,
        target_ngram_index=target_ngram_index,
    )

    withheld_train_rows = int((withheld & split.eq("train")).sum())
    withheld_validate_rows = int((withheld & split.eq("validate")).sum())
    withheld_outside_test_rows = int((withheld & ~split.eq("test")).sum())
    non_withheld_test_rows = int((~withheld & split.eq("test")).sum())
    ok = (
        not unknown_splits
        and withheld_train_rows == 0
        and withheld_validate_rows == 0
        and non_withheld_test_rows == 0
        and not (withheld_pairs and test.empty)
        and not source_size_violations
        and synthetic_eval_rows == 0
        and mt_ineligible_eval_rows == 0
        and ambiguous_normalization_eval_rows == 0
        and lexical_eval_rows == 0
        and non_sentence_eval_rows == 0
        and lexical_like_eval_rows == 0
        and duplicate_pairs == 0
        and bool(train_eval["ok"])
        and bool(validate_test["ok"])
    )
    return {
        "ok": ok,
        "tier": "heldout_source",
        "unknown_splits": unknown_splits,
        "withheld_sources": withheld_sources,
        "withheld_source_train_rows": withheld_train_rows,
        "withheld_source_validate_rows": withheld_validate_rows,
        "withheld_source_rows_outside_test": withheld_outside_test_rows,
        "non_withheld_test_rows": non_withheld_test_rows,
        "missing_withheld_sources": missing_withheld_sources,
        "source_size_violations": source_size_violations,
        "withheld_test_rows_by_source": {
            language: {
                source: count
                for (row_language, source), count in withheld_test_rows.items()
                if row_language == language
            }
            for language in sorted(
                {language for language, _ in withheld_test_rows}
            )
        },
        "duplicate_pairs": duplicate_pairs,
        "synthetic_eval_rows": synthetic_eval_rows,
        "mt_ineligible_eval_rows": mt_ineligible_eval_rows,
        "ambiguous_normalization_eval_rows": (
            ambiguous_normalization_eval_rows
        ),
        "lexical_eval_rows": lexical_eval_rows,
        "non_sentence_eval_rows": non_sentence_eval_rows,
        "lexical_like_eval_rows": lexical_like_eval_rows,
        "train_evaluation": train_eval,
        "validate_test": validate_test,
        "ngram_jaccard_threshold": ngram_threshold,
    }
