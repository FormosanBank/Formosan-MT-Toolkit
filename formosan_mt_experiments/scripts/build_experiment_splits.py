#!/usr/bin/env python3
"""Build one source-stratified, similarity-controlled hard MT split."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pandas as pd
from experiment_config import load_corpus_pipeline_config
from mt_common import (
    PAIR_SEP,
    add_normalized_columns,
    evaluation_candidate_mask,
    mt_standard_contract,
    normalize_target_language,
    read_parallel_csv,
    split_counts,
    split_counts_by_language,
    target_col_for,
    target_tag_for,
    train_only_rows,
    variant_row_mask,
    write_columnar_cache,
    write_json,
)
from split_allocation import (
    MAX_EVAL_SHARE_OF_ELIGIBLE,
    apply_registry,
    fill_assignments,
    fill_language_shortfalls,
    materialize_splits,
    select_withheld_sources,
    selection_priorities,
    source_stratum_targets,
    withheld_source_pairs,
)
from split_cli import parse_split_args
from split_reporting import SplitReportContext, build_split_report
from split_similarity import (
    NgramSimilarityIndex,
    SplitNgramIndexes,
    block_candidate_neighborhood,
    block_evaluation_conflicts_with_training,
    exclude_test_conflicts_with_validation,
    group_safe_evaluation_mask,
    leakage_group_ids,
    near_candidate_conflicts,
)

PIPELINE_DEFAULTS = load_corpus_pipeline_config()
SPLIT_DEFAULTS = PIPELINE_DEFAULTS["splits"]
MAX_TRAINING_UNITS_PER_SIDE = PIPELINE_DEFAULTS["cleaning"][
    "max_training_units_per_side"
]
TIER = SPLIT_DEFAULTS["headline_tier"]
HELDOUT_DEFAULTS = SPLIT_DEFAULTS["heldout_source_tier"]
HELDOUT_TIER = HELDOUT_DEFAULTS["tier"]
SUPPORTED_TIERS = {TIER, HELDOUT_TIER}

SPLIT_REQUIRED_COLUMNS = ("row_id", "row_type")
SPLIT_OPTIONAL_COLUMNS = ("pivot_origin", "variant_of", "quality_flags")
SPLIT_CONTRACT_ONLY_COLUMNS = (
    "dialect",
    "kindOf",
    "standard_namespace",
    "formosan_mt_standard",
    "mt_standard_sha256",
    "mt_normalization_status",
    "mt_standard_profile",
    "mt_standard_profile_sha256",
)


def split_projection_columns(path: Path) -> list[str]:
    """Return the non-core columns needed to assign splits.

    The release table carries dozens of provenance fields that do not affect
    allocation or similarity. Keeping them out of the policy frame avoids
    copying them through every sort, group, and index construction.
    """
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle))
    except (OSError, StopIteration) as exc:
        raise SystemExit(f"Cannot read corpus header from {path}: {exc}") from exc
    available = set(header)
    missing = sorted(set(SPLIT_REQUIRED_COLUMNS) - available)
    if missing:
        raise SystemExit(f"Hard-split input is missing required columns: {missing}")
    return [
        *SPLIT_REQUIRED_COLUMNS,
        *(column for column in SPLIT_OPTIONAL_COLUMNS if column in available),
    ]


def materialize_full_rows(
    full_frame: pd.DataFrame,
    policy_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Join policy results back onto full provenance rows in policy order."""
    base = full_frame.drop(
        columns=["source_bucket", "_source_bucket"],
        errors="ignore",
    ).copy()
    base["__row_key"] = base["row_id"].astype(str)
    if base["__row_key"].duplicated().any():
        raise SystemExit("Cannot materialize split output with duplicate row_id values")
    lookup = base.set_index("__row_key", drop=True)
    row_keys = policy_frame["row_id"].astype(str).tolist()
    missing = sorted(set(row_keys) - set(lookup.index))
    if missing:
        raise SystemExit(
            "Cannot materialize split output; policy rows are absent from the "
            f"release table: {missing[:5]}"
        )
    materialized = lookup.loc[row_keys].reset_index(drop=True)
    for column in policy_frame.columns:
        values = policy_frame[column].reset_index(drop=True)
        if column == "split" or column not in materialized.columns:
            materialized[column] = values
    return materialized


def deduplicate_input(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = frame.copy()
    work["_dedupe_key"] = (
        work["lang_code"].astype(str)
        + "\u241f"
        + work["_pair_key"].astype(str)
    )
    work["_human_priority"] = train_only_rows(work).astype(int)
    row_priority = {"sentence": 0, "lexeme": 1, "morpheme": 2, "unknown": 3}
    work["_row_priority"] = work["row_type"].map(row_priority).fillna(4)
    work["_input_order"] = range(len(work))
    work = work.sort_values(
        ["_dedupe_key", "_human_priority", "_row_priority", "_input_order"],
        kind="stable",
    )
    canonical = work.groupby("_dedupe_key", sort=False)["row_id"].first().to_dict()
    duplicate_mask = work.duplicated("_dedupe_key", keep="first")
    duplicates = work[duplicate_mask].copy()
    duplicates["canonical_row_id"] = duplicates["_dedupe_key"].map(canonical)
    duplicates["exclusion_reason"] = "duplicate_pair"
    kept = work[~duplicate_mask].copy()
    drop = ["_dedupe_key", "_human_priority", "_row_priority", "_input_order"]
    return (
        kept.sort_values("_input_order", kind="stable").drop(columns=drop).reset_index(drop=True),
        duplicates.drop(columns=drop).reset_index(drop=True),
    )


def evaluation_masks(
    frame: pd.DataFrame,
    *,
    min_formosan_tokens: int,
    min_target_tokens: int,
    min_combined_tokens: int,
    min_punctuated_combined_tokens: int,
    max_eval_units_per_side: int,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    train_only = train_only_rows(frame)
    candidate = evaluation_candidate_mask(
        frame,
        min_formosan_tokens=min_formosan_tokens,
        min_target_tokens=min_target_tokens,
        min_combined_tokens=min_combined_tokens,
        min_punctuated_combined_tokens=min_punctuated_combined_tokens,
        max_eval_units_per_side=max_eval_units_per_side,
    )
    human_candidate = candidate & ~train_only
    return train_only, human_candidate, candidate


def assign_variant_splits(
    frame: pd.DataFrame,
    split: pd.Series,
    *,
    ngram_threshold: float,
    ngram_indexes: SplitNgramIndexes,
) -> tuple[pd.Series, set[int], set[int]]:
    """Keep FORM variants in training only when their base row is in training.

    A variant that belongs to a validation or test base row is excluded instead
    of being moved, so the base group cannot leak into training. Variants that
    are near-duplicates of any evaluation row are excluded for the same reason.
    """
    variant_mask = variant_row_mask(frame)
    if not variant_mask.any():
        return split, set(), set()
    row_split = pd.Series(split.to_numpy(), index=frame["row_id"].astype(str))
    base_split = pd.Series("", index=frame.index, dtype="object")
    variant_indexes = frame.index[variant_mask]
    base_split.loc[variant_indexes] = (
        frame.loc[variant_indexes, "variant_of"]
        .astype(str)
        .str.strip()
        .map(row_split)
    )
    base_excluded = {
        int(index)
        for index in frame.index[
            variant_mask & split.eq("train") & ~base_split.eq("train")
        ]
    }
    split.loc[list(base_excluded)] = "excluded"
    evaluation = frame[split.isin({"validate", "test"})]
    remaining = split.index[split.eq("train") & variant_mask]
    conflicts = near_candidate_conflicts(
        evaluation,
        frame.loc[remaining],
        ngram_threshold=ngram_threshold,
        target_by_language=True,
        ngram_indexes=ngram_indexes,
    )
    split.loc[list(conflicts)] = "excluded"
    return split, base_excluded, conflicts


def build_hard_split(
    frame: pd.DataFrame,
    *,
    target_col: str,
    test_ratio: float,
    val_ratio: float,
    seed: int,
    min_formosan_tokens: int,
    min_target_tokens: int,
    min_combined_tokens: int,
    min_punctuated_combined_tokens: int,
    min_test_rows: int,
    min_validate_rows: int,
    ngram_threshold: float,
    registry_in: Path | None,
    preserve_internal: bool = False,
    compact_policy: bool = False,
    max_eval_units_per_side: int = SPLIT_DEFAULTS["max_eval_units_per_side"],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    frame = frame.drop(
        columns=["source_bucket", "_source_bucket"],
        errors="ignore",
    )
    if "row_id" not in frame.columns or frame["row_id"].astype(str).duplicated().any():
        raise SystemExit("Input must contain unique stable row_id values")
    if "kindOf" not in frame.columns or not frame["kindOf"].astype(str).str.lower().eq("standard").all():
        raise SystemExit("Hard splitting requires every row to use kindOf=standard")
    mt_profile = mt_standard_contract(frame, context="hard-split input")
    if compact_policy:
        frame = frame.drop(columns=list(SPLIT_CONTRACT_ONLY_COLUMNS))

    frame = add_normalized_columns(
        frame.copy(),
        target_col=target_col,
        target_lang=(
            "chinese" if target_col == "chinese_sentence" else "english"
        ),
    )
    overlength = (
        frame["_formosan_tokens"].gt(MAX_TRAINING_UNITS_PER_SIDE)
        | frame["_target_tokens"].gt(MAX_TRAINING_UNITS_PER_SIDE)
    )
    if overlength.any():
        raise SystemExit(
            "Hard-split input contains "
            f"{int(overlength.sum()):,} rows above the "
            f"{MAX_TRAINING_UNITS_PER_SIDE}-unit training limit"
        )
    frame["_document_key"] = (
        frame["lang_code"].astype(str)
        + "\u241f"
        + frame["source"].astype(str)
    )
    frame, duplicate_rows = deduplicate_input(frame)
    frame["_document_key"] = (
        frame["lang_code"].astype(str)
        + "\u241f"
        + frame["source"].astype(str)
    )
    frame["_selection_priority"] = selection_priorities(
        frame["lang_code"].astype(str) + PAIR_SEP + frame["_pair_key"].astype(str),
        seed,
    )
    variant_mask = variant_row_mask(frame)
    group_ids = leakage_group_ids(frame)
    ngram_indexes = SplitNgramIndexes(
        formosan=NgramSimilarityIndex(
            frame,
            "_formosan_key",
            by_language=True,
            threshold=ngram_threshold,
        ),
        target=NgramSimilarityIndex(
            frame,
            "_target_key",
            by_language=False,
            threshold=ngram_threshold,
        ),
    )
    train_only, human_candidate, _ = (
        evaluation_masks(
            frame,
            min_formosan_tokens=min_formosan_tokens,
            min_target_tokens=min_target_tokens,
            min_combined_tokens=min_combined_tokens,
            min_punctuated_combined_tokens=min_punctuated_combined_tokens,
            max_eval_units_per_side=max_eval_units_per_side,
        )
    )
    candidate_mask = group_safe_evaluation_mask(
        frame,
        human_candidate,
        group_ids,
    )
    source_targets, targets = source_stratum_targets(
        frame,
        candidate_mask,
        test_ratio=test_ratio,
        val_ratio=val_ratio,
        min_test_rows=min_test_rows,
        min_validate_rows=min_validate_rows,
    )
    language_reports: dict[str, dict] = {}
    for language, language_frame in frame.groupby("lang_code", sort=True):
        index = language_frame.index
        eligible_total = int(candidate_mask.loc[index].sum())
        train_only_rows_language = int(train_only.loc[index].sum())
        variant_rows_language = int(
            variant_row_mask(language_frame).sum()
        )
        human_rows = len(language_frame) - train_only_rows_language
        test_target, validate_target = targets[str(language)]
        language_reports[str(language)] = {
            "rows_total": len(language_frame),
            "human_rows": human_rows,
            "eligible_sentence_rows": int(human_candidate.loc[index].sum()),
            "group_safe_human_sentence_rows": eligible_total,
            "eligible_human_sentence_rows": int(
                human_candidate.loc[index].sum()
            ),
            "eligible_synthetic_sentence_rows": 0,
            "synthetic_rows": int(
                language_frame.get(
                    "pivot_origin",
                    pd.Series("original", index=language_frame.index),
                )
                .astype(str)
                .eq("synthetic")
                .sum()
            ),
            "variant_rows": variant_rows_language,
            "train_only_rows": train_only_rows_language,
            "lexical_rows": int(
                language_frame["row_type"].isin({"lexeme", "morpheme"}).sum()
            ),
            "evaluation_ineligible_human_rows": int(
                human_rows - human_candidate.loc[index].sum()
            ),
            "target_test_rows": test_target,
            "target_validate_rows": validate_target,
            "evaluation_capped": test_target + validate_target
            < max(math.ceil(human_rows * test_ratio), min_test_rows)
            + max(math.ceil(human_rows * val_ratio), min_validate_rows),
        }
        if language_reports[str(language)]["evaluation_capped"]:
            print(
                f"{language}: evaluation capped at {test_target:,} test and "
                f"{validate_target:,} validation rows "
                f"({MAX_EVAL_SHARE_OF_ELIGIBLE:.0%} of {eligible_total:,} eligible sentences)"
            )

    assignments, registry_stats = apply_registry(
        frame,
        group_ids,
        candidate_mask,
        registry_in,
    )
    registry_groups = set(assignments)
    ngram_train_blocked_indexes = near_candidate_conflicts(
        frame[~candidate_mask & ~variant_mask],
        frame[candidate_mask],
        ngram_threshold=ngram_threshold,
        target_by_language=True,
        ngram_indexes=ngram_indexes,
    )
    effective_candidate_mask = candidate_mask.copy()
    ngram_train_blocked_indexes = block_candidate_neighborhood(
        frame,
        effective_candidate_mask,
        group_ids,
        ngram_train_blocked_indexes,
        ngram_threshold=ngram_threshold,
        ngram_indexes=ngram_indexes,
    )
    validate_test_blocked_indexes: set[int] = set()
    train_eval_blocked_indexes: set[int] = set()
    near_iterations: list[dict[str, int]] = []
    max_iterations = int(group_ids.nunique()) + 1
    for _ in range(max_iterations):
        source_targets, current_targets = source_stratum_targets(
            frame,
            effective_candidate_mask,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            min_test_rows=min_test_rows,
            min_validate_rows=min_validate_rows,
        )
        if current_targets != targets:
            raise SystemExit(
                "Similarity filtering left insufficient eligible rows for "
                "the human-corpus language targets"
            )
        for group_id in set(assignments) - registry_groups:
            assignments.pop(group_id)
        fill_assignments(
            frame,
            group_ids,
            effective_candidate_mask,
            source_targets,
            assignments,
        )
        fill_language_shortfalls(
            frame,
            group_ids,
            effective_candidate_mask,
            source_targets,
            targets,
            assignments,
        )
        split = materialize_splits(
            frame,
            group_ids,
            effective_candidate_mask,
            assignments,
        )
        # Exact and one-edit variants share a group and cannot cross splits.
        # Iterative stabilization only needs to resolve the wider n-gram gate.
        iteration = exclude_test_conflicts_with_validation(
            frame,
            split,
            group_ids,
            effective_candidate_mask,
            assignments,
            validate_test_blocked_indexes,
            ngram_threshold=ngram_threshold,
            include_one_edit=False,
            ngram_indexes=ngram_indexes,
        )
        if iteration["conflicting_eval_rows"]:
            iteration["train_eval_conflicting_rows"] = 0
            near_iterations.append(iteration)
            continue
        split = materialize_splits(
            frame,
            group_ids,
            effective_candidate_mask,
            assignments,
        )
        blocking_split = split.copy()
        blocking_split.loc[variant_mask] = "excluded"
        train_eval_iteration = block_evaluation_conflicts_with_training(
            frame,
            blocking_split,
            group_ids,
            effective_candidate_mask,
            assignments,
            train_eval_blocked_indexes,
            ngram_threshold=ngram_threshold,
            include_one_edit=False,
            ngram_indexes=ngram_indexes,
        )
        iteration["train_eval_conflicting_rows"] = train_eval_iteration[
            "conflicting_eval_rows"
        ]
        near_iterations.append(iteration)
        if train_eval_iteration["conflicting_eval_rows"] == 0:
            break
    else:
        raise SystemExit("Near-duplicate split stabilization did not converge")

    split = materialize_splits(
        frame,
        group_ids,
        effective_candidate_mask,
        assignments,
    )
    split, variant_base_excluded, variant_near_excluded = assign_variant_splits(
        frame,
        split,
        ngram_threshold=ngram_threshold,
        ngram_indexes=ngram_indexes,
    )
    variant_excluded_mask = split.eq("excluded") & variant_row_mask(frame)
    heldout_group_non_eval = split.eq("excluded") & ~variant_excluded_mask
    frame["split"] = split
    frame["eval_tier"] = TIER
    frame["source_corpus"] = frame["_source_corpus"]
    frame["formosan_tokens"] = frame["_formosan_tokens"].astype(int)
    frame["target_tokens"] = frame["_target_tokens"].astype(int)
    frame["short_entry"] = frame["_short_entry"].astype(bool)
    frame["document_id"] = frame["_document_key"]

    exclusion_reason = pd.Series("", index=frame.index, dtype="object")
    exclusion_reason.loc[
        variant_excluded_mask
    ] = "variant_not_in_training"
    exclusion_reason.loc[
        heldout_group_non_eval
    ] = "heldout_group_non_evaluation_row"
    exclusion_reason.loc[
        list(validate_test_blocked_indexes)
    ] = "near_duplicate_between_test_and_validation"
    exclusion_reason.loc[
        list(variant_base_excluded)
    ] = "variant_base_row_not_in_training"
    exclusion_reason.loc[
        list(variant_near_excluded)
    ] = "variant_near_duplicate_of_evaluation"
    excluded = frame[split.eq("excluded")].copy()
    excluded["exclusion_reason"] = exclusion_reason.loc[
        excluded.index
    ]
    output = frame[split.isin({"train", "validate", "test"})].copy()
    train = output[output["split"].eq("train")]
    evaluation = output[output["split"].isin({"validate", "test"})]
    test = output[output["split"].eq("test")]
    validate = output[output["split"].eq("validate")]

    final_near = near_candidate_conflicts(
        train,
        evaluation,
        ngram_threshold=ngram_threshold,
        target_by_language=True,
        ngram_indexes=ngram_indexes,
    )
    validate_test_near = near_candidate_conflicts(
        test,
        validate,
        ngram_threshold=ngram_threshold,
        target_by_language=True,
        ngram_indexes=ngram_indexes,
    )
    validate_test_near_global = near_candidate_conflicts(
        test,
        validate,
        ngram_threshold=ngram_threshold,
        ngram_indexes=ngram_indexes,
    )
    if final_near or validate_test_near:
        raise SystemExit(
            f"Near-duplicate validation failed: train/eval={len(final_near)}, "
            f"validate/test={len(validate_test_near)}"
        )

    report = build_split_report(
        SplitReportContext(
            frame=frame,
            output=output,
            excluded=excluded,
            duplicate_rows=duplicate_rows,
            candidate_mask=candidate_mask,
            effective_candidate_mask=effective_candidate_mask,
            group_ids=group_ids,
            targets=targets,
            source_targets=source_targets,
            language_reports=language_reports,
            heldout_group_non_eval=heldout_group_non_eval,
            variant_excluded_mask=variant_excluded_mask,
            validate_test_blocked_indexes=validate_test_blocked_indexes,
            ngram_train_blocked_indexes=ngram_train_blocked_indexes,
            train_eval_blocked_indexes=train_eval_blocked_indexes,
            final_near=final_near,
            validate_test_near=validate_test_near,
            validate_test_near_global=validate_test_near_global,
            near_iterations=near_iterations,
            ngram_threshold=ngram_threshold,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            target_language=(
                "chinese" if target_col == "chinese_sentence" else "english"
            ),
            min_formosan_tokens=min_formosan_tokens,
            min_target_tokens=min_target_tokens,
            min_combined_tokens=min_combined_tokens,
            min_punctuated_combined_tokens=min_punctuated_combined_tokens,
            max_eval_units_per_side=max_eval_units_per_side,
            mt_profile=mt_profile,
            registry_in=registry_in,
            registry_stats=registry_stats,
        )
    )

    internal_columns = [column for column in output.columns if column.startswith("_")]
    if preserve_internal:
        return output, excluded, duplicate_rows, report
    return (
        output.drop(columns=internal_columns),
        excluded.drop(columns=[column for column in internal_columns if column in excluded]),
        duplicate_rows,
        report,
    )


def build_heldout_source_split(
    frame: pd.DataFrame,
    *,
    target_col: str,
    test_ratio: float,
    seed: int,
    min_source_human_sentence_pairs: int,
    max_source_human_sentence_fraction: float,
    min_formosan_tokens: int,
    min_target_tokens: int,
    min_combined_tokens: int,
    min_punctuated_combined_tokens: int,
    max_eval_units_per_side: int,
    ngram_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Hold out whole source corpora per language and score them as test.

    The in-domain split still supplies training and validation rows from the
    remaining sources. Rows from withheld sources leave training and
    validation; their eligible human sentences become test. Any near-duplicate
    conflict between a withheld test row and validation, or between a training
    row and withheld test, removes the conflicting leakage group.
    """
    target_language = "chinese" if target_col == "chinese_sentence" else "english"
    frame = frame.copy()
    if "_pair_key" not in frame.columns:
        frame = add_normalized_columns(
            frame,
            target_col=target_col,
            target_lang=target_language,
        )
    synthetic = (
        frame["pivot_origin"].astype(str).eq("synthetic")
        if "pivot_origin" in frame.columns
        else pd.Series(False, index=frame.index)
    )
    candidate = evaluation_candidate_mask(
        frame,
        min_formosan_tokens=min_formosan_tokens,
        min_target_tokens=min_target_tokens,
        min_combined_tokens=min_combined_tokens,
        min_punctuated_combined_tokens=min_punctuated_combined_tokens,
        max_eval_units_per_side=max_eval_units_per_side,
    )
    human_candidate = candidate & ~synthetic
    group_ids = leakage_group_ids(frame)
    group_safe = group_safe_evaluation_mask(frame, human_candidate, group_ids)
    selection = select_withheld_sources(
        frame,
        seed=seed,
        target_fractions={
            str(language): test_ratio
            for language in frame["lang_code"].unique()
        },
        min_source_human_sentence_pairs=min_source_human_sentence_pairs,
        max_source_human_sentence_fraction=max_source_human_sentence_fraction,
    )
    skipped_languages = sorted(
        language
        for language, values in selection.items()
        if values["language_human_sentence_pairs"] and not values["sources"]
    )
    withheld_pairs = withheld_source_pairs(selection)
    withheld = pd.Series(
        [
            (language, source) in withheld_pairs
            for language, source in zip(
                frame["lang_code"].astype(str),
                frame["_source_corpus"].astype(str),
                strict=True,
            )
        ],
        index=frame.index,
    )
    split = frame["split"].astype(str).copy()
    split.loc[~withheld & split.eq("test")] = "train"
    split.loc[withheld] = "excluded"
    split.loc[withheld & group_safe] = "test"
    reasons = pd.Series("", index=frame.index, dtype="object")
    reasons.loc[withheld & split.eq("excluded")] = (
        "heldout_source_non_evaluation_row"
    )

    def exclude_groups(indexes: set[int], reason: str) -> int:
        groups = set(group_ids.loc[list(indexes)].astype(int))
        blocked = frame.index[group_ids.isin(groups)]
        split.loc[blocked] = "excluded"
        reasons.loc[blocked] = reason
        return len(blocked)

    test_validation_conflicts = near_candidate_conflicts(
        frame[split.eq("validate")],
        frame[split.eq("test")],
        ngram_threshold=ngram_threshold,
        target_by_language=True,
        include_one_edit=True,
    )
    blocked_test_rows = exclude_groups(
        test_validation_conflicts,
        "near_duplicate_with_validation",
    )
    train_test_conflicts = near_candidate_conflicts(
        frame[split.eq("test")],
        frame[split.eq("train")],
        ngram_threshold=ngram_threshold,
        target_by_language=True,
        include_one_edit=True,
    )
    blocked_train_rows = exclude_groups(
        train_test_conflicts,
        "near_duplicate_with_heldout_test",
    )

    train = frame[split.eq("train")]
    validate = frame[split.eq("validate")]
    test = frame[split.eq("test")]
    final_train_test = near_candidate_conflicts(
        train,
        test,
        ngram_threshold=ngram_threshold,
        target_by_language=True,
        include_one_edit=True,
    )
    final_validate_test = near_candidate_conflicts(
        validate,
        test,
        ngram_threshold=ngram_threshold,
        target_by_language=True,
        include_one_edit=True,
    )
    if final_train_test or final_validate_test:
        raise SystemExit(
            "Held-out source tier still has near-duplicate leakage: "
            f"train/test={len(final_train_test)}, "
            f"validate/test={len(final_validate_test)}"
        )
    withheld_train_rows = int((withheld & split.eq("train")).sum())
    withheld_validate_rows = int((withheld & split.eq("validate")).sum())
    other_test_rows = int((~withheld & split.eq("test")).sum())
    if withheld_train_rows or withheld_validate_rows or other_test_rows:
        raise SystemExit(
            "Held-out source tier assignment failed: "
            f"withheld_train={withheld_train_rows}, "
            f"withheld_validate={withheld_validate_rows}, "
            f"other_test={other_test_rows}"
        )

    frame["split"] = split
    frame["eval_tier"] = HELDOUT_TIER
    output = frame[split.isin({"train", "validate", "test"})].copy()
    excluded = frame[split.eq("excluded")].copy()
    excluded["exclusion_reason"] = reasons.loc[excluded.index]

    test_counts = (
        output[output["split"].eq("test")]
        .groupby(["lang_code", "_source_corpus"], sort=True)
        .size()
    )
    test_by_source = {
        (str(language), str(source)): int(count)
        for (language, source), count in test_counts.items()
    }
    for language, values in selection.items():
        for source, record in values["sources"].items():
            record["test_rows"] = test_by_source.get((language, source), 0)
    excluded_by_reason = {
        str(reason): int(count)
        for reason, count in excluded["exclusion_reason"].value_counts().items()
    }
    report = {
        "schema_version": 3,
        "complete": True,
        "tier": HELDOUT_TIER,
        "target_language": target_language,
        "seed": seed,
        "selection_policy": {
            "min_source_human_sentence_pairs": min_source_human_sentence_pairs,
            "max_source_human_sentence_fraction": (
                max_source_human_sentence_fraction
            ),
            "target_fraction": test_ratio,
            "order": "seeded_source_corpus_metadata",
        },
        "withheld_sources": selection,
        "skipped_languages": {
            language: "no_source_meets_size_bounds"
            for language in skipped_languages
        },
        "evaluation_selection": "whole_heldout_source_corpora",
        "evaluation_length_policy": {
            "min_formosan_tokens": min_formosan_tokens,
            "min_target_tokens": min_target_tokens,
            "min_combined_tokens": min_combined_tokens,
            "min_punctuated_combined_tokens": min_punctuated_combined_tokens,
            "max_eval_units_per_side": max_eval_units_per_side,
        },
        "ngram_jaccard_threshold": ngram_threshold,
        "input_rows": len(frame),
        "output_rows": len(output),
        "excluded_rows": len(excluded),
        "excluded_by_reason": excluded_by_reason,
        "split_counts": split_counts(output),
        "split_counts_by_language": split_counts_by_language(output),
        "withheld_source_train_rows": withheld_train_rows,
        "withheld_source_validate_rows": withheld_validate_rows,
        "non_withheld_test_rows": other_test_rows,
        "blocked_train_rows_near_heldout_test": blocked_train_rows,
        "blocked_test_rows_near_validation": blocked_test_rows,
        "near_duplicate_train_eval_rows": len(final_train_test),
        "near_duplicate_validate_test_rows": len(final_validate_test),
        "synthetic_eval_rows": int(
            (
                synthetic.loc[output.index]
                & output["split"].isin({"test", "validate"})
            ).sum()
        ),
        "lexical_eval_rows": int(
            (
                output["row_type"].isin({"lexeme", "morpheme"})
                & output["split"].isin({"test", "validate"})
            ).sum()
        ),
    }
    return output, excluded, report


def validate_report(report: dict) -> None:
    failures: dict[str, object] = {}
    if report.get("complete") is not True:
        failures["complete"] = report.get("complete")
    for key in (
        "synthetic_eval_rows",
        "variant_eval_rows",
        "lexeme_eval_rows",
        "lexical_like_eval_rows",
        "mt_ineligible_eval_rows",
        "ambiguous_normalization_eval_rows",
        "near_duplicate_train_eval_rows",
        "near_duplicate_validate_test_rows",
    ):
        if report.get(key) != 0:
            failures[key] = report.get(key)
    for family in ("exact", "skeleton"):
        for key, value in report["overlap"][family].items():
            if key in {"formosan", "target", "pair"} and value["overlap_unique"]:
                failures[f"{family}:{key}"] = value["overlap_unique"]
    if report.get("ratio_shortfalls"):
        failures["ratio_shortfalls"] = report["ratio_shortfalls"]
    if report.get("source_ratio_shortfalls"):
        failures["source_ratio_shortfalls"] = report[
            "source_ratio_shortfalls"
        ]
    if failures:
        raise SystemExit(
            "Hard-split release validation failed: "
            + json.dumps(failures, sort_keys=True)
        )


def write_registry(path: Path, output: pd.DataFrame, report: dict) -> None:
    evaluation = output[output["split"].isin({"test", "validate"})]
    payload = {
        "schema_version": 3,
        "complete": True,
        "tier": TIER,
        "ratio_basis": report["ratio_basis"],
        "mt_standardization": report["mt_standardization"],
        "evaluation_rows": [
            {
                "row_id": str(row["row_id"]),
                "split": str(row["split"]),
                "lang_code": str(row["lang_code"]),
                "source": str(row["source"]),
            }
            for _, row in evaluation.sort_values(["lang_code", "split", "row_id"]).iterrows()
        ],
    }
    write_json(path, payload)


def main() -> None:
    args = parse_split_args()
    requested_tiers = {value.strip() for value in args.tiers.split(",") if value.strip()}
    unknown_tiers = requested_tiers - SUPPORTED_TIERS
    if unknown_tiers or TIER not in requested_tiers:
        raise SystemExit(
            "Corpus pipeline v3 supports --tiers "
            f"{TIER} with optional {HELDOUT_TIER}; got {sorted(requested_tiers)}"
        )
    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-9:
        raise SystemExit("Split ratios must sum to 1.0")
    if not 0.5 <= args.ngram_jaccard_threshold <= 1.0:
        raise SystemExit("--ngram-jaccard-threshold must be in [0.5, 1.0]")
    if min(args.min_formosan_tokens, args.min_target_tokens) < 1:
        raise SystemExit("Evaluation per-side token minimums must be positive")
    if args.max_eval_units_per_side < 1:
        raise SystemExit("Evaluation per-side unit maximum must be positive")
    if args.min_punctuated_combined_tokens > args.min_combined_tokens:
        raise SystemExit("Punctuated combined minimum cannot exceed the general combined minimum")

    target_language = normalize_target_language(args.target_lang, args.target_col)
    target_col = args.target_col or target_col_for(target_language)
    target_tag = target_tag_for(target_language)
    short = "en" if target_tag == "eng" else target_tag
    output_prefix = args.output_prefix or f"big_corpus_{short}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    policy_input = read_parallel_csv(
        args.input,
        target_col=target_col,
        columns=split_projection_columns(args.input),
    )
    output, excluded, duplicates, report = build_hard_split(
        policy_input,
        target_col=target_col,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        min_formosan_tokens=args.min_formosan_tokens,
        min_target_tokens=args.min_target_tokens,
        min_combined_tokens=args.min_combined_tokens,
        min_punctuated_combined_tokens=args.min_punctuated_combined_tokens,
        max_eval_units_per_side=args.max_eval_units_per_side,
        min_test_rows=args.min_test_rows,
        min_validate_rows=args.min_validate_rows,
        ngram_threshold=args.ngram_jaccard_threshold,
        registry_in=args.registry_in,
        preserve_internal=True,
        compact_policy=True,
    )
    validate_report(report)

    heldout = None
    if HELDOUT_TIER in requested_tiers:
        heldout = build_heldout_source_split(
            output,
            target_col=target_col,
            test_ratio=args.test_ratio,
            seed=args.seed,
            min_source_human_sentence_pairs=HELDOUT_DEFAULTS[
                "min_source_human_sentence_pairs"
            ],
            max_source_human_sentence_fraction=HELDOUT_DEFAULTS[
                "max_source_human_sentence_fraction"
            ],
            min_formosan_tokens=args.min_formosan_tokens,
            min_target_tokens=args.min_target_tokens,
            min_combined_tokens=args.min_combined_tokens,
            min_punctuated_combined_tokens=args.min_punctuated_combined_tokens,
            max_eval_units_per_side=args.max_eval_units_per_side,
            ngram_threshold=args.ngram_jaccard_threshold,
        )

    full_input = read_parallel_csv(args.input, target_col=target_col)
    output = materialize_full_rows(full_input, output)
    excluded = materialize_full_rows(full_input, excluded)
    duplicates = materialize_full_rows(full_input, duplicates)
    if heldout is not None:
        heldout_output = materialize_full_rows(full_input, heldout[0])
        heldout_excluded = materialize_full_rows(full_input, heldout[1])
        heldout = (heldout_output, heldout_excluded, heldout[2])
    del full_input, policy_input

    internal_columns = [column for column in output.columns if column.startswith("_")]
    release_output = output.drop(columns=internal_columns)
    release_excluded = excluded.drop(
        columns=[column for column in internal_columns if column in excluded]
    )

    full_path = args.output_dir / f"{output_prefix}_{TIER}.csv"
    test_path = args.output_dir / f"{output_prefix}_{TIER}_test.csv"
    validate_path = args.output_dir / f"{output_prefix}_{TIER}_validate.csv"
    excluded_path = args.output_dir / f"{output_prefix}_{TIER}_excluded.csv"
    duplicate_path = args.output_dir / f"{output_prefix}_{TIER}_duplicates.csv"
    registry_path = args.output_dir / "benchmark_registry.json"
    release_output.to_csv(full_path, index=False)
    release_output[release_output["split"].eq("test")].to_csv(test_path, index=False)
    release_output[release_output["split"].eq("validate")].to_csv(validate_path, index=False)
    release_excluded.to_csv(excluded_path, index=False)
    duplicates.to_csv(duplicate_path, index=False)
    write_registry(registry_path, release_output, report)
    columnar_path = write_columnar_cache(output, full_path)
    report["files"] = {
        "full": str(full_path),
        "test": str(test_path),
        "validate": str(validate_path),
        "excluded": str(excluded_path),
        "duplicates": str(duplicate_path),
        "benchmark_registry": str(registry_path),
        "full_columnar": str(columnar_path),
    }
    write_json(args.output_dir / f"report_{TIER}.json", report)
    tier_reports = {TIER: report}
    if heldout is not None:
        heldout_output, heldout_excluded, heldout_report = heldout
        heldout_internal = [
            column for column in heldout_output.columns if column.startswith("_")
        ]
        heldout_release_output = heldout_output.drop(columns=heldout_internal)
        heldout_release_excluded = heldout_excluded.drop(
            columns=[
                column for column in heldout_internal if column in heldout_excluded
            ]
        )
        heldout_full_path = (
            args.output_dir / f"{output_prefix}_{HELDOUT_TIER}.csv"
        )
        heldout_test_path = (
            args.output_dir / f"{output_prefix}_{HELDOUT_TIER}_test.csv"
        )
        heldout_validate_path = (
            args.output_dir / f"{output_prefix}_{HELDOUT_TIER}_validate.csv"
        )
        heldout_excluded_path = (
            args.output_dir / f"{output_prefix}_{HELDOUT_TIER}_excluded.csv"
        )
        heldout_report_path = args.output_dir / f"report_{HELDOUT_TIER}.json"
        heldout_release_output.to_csv(heldout_full_path, index=False)
        heldout_release_output[
            heldout_release_output["split"].eq("test")
        ].to_csv(heldout_test_path, index=False)
        heldout_release_output[
            heldout_release_output["split"].eq("validate")
        ].to_csv(heldout_validate_path, index=False)
        heldout_release_excluded.to_csv(heldout_excluded_path, index=False)
        heldout_report["files"] = {
            "full": str(heldout_full_path),
            "test": str(heldout_test_path),
            "validate": str(heldout_validate_path),
            "excluded": str(heldout_excluded_path),
        }
        write_json(heldout_report_path, heldout_report)
        tier_reports[HELDOUT_TIER] = heldout_report
        print(f"[{HELDOUT_TIER}] wrote {heldout_full_path}")
        print(
            "Held-out sources: "
            + json.dumps(
                {
                    language: sorted(values["sources"])
                    for language, values in heldout_report[
                        "withheld_sources"
                    ].items()
                },
                sort_keys=True,
            )
        )
        print(
            "Splits: "
            + json.dumps(heldout_report["split_counts"], sort_keys=True)
        )
    write_json(
        args.output_dir / "report_all_tiers.json",
        {
            "schema_version": 3,
            "complete": True,
            "input": str(args.input),
            "target_lang": target_language,
            "target_col": target_col,
            "tiers": tier_reports,
        },
    )
    print(f"[{TIER}] wrote {full_path}")
    print(f"Splits: {json.dumps(report['split_counts'], sort_keys=True)}")


if __name__ == "__main__":
    main()
