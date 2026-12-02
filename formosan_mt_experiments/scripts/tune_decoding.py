#!/usr/bin/env python3
"""Choose decoding settings on validation data only, for later test evaluation.

Runs a grid of length penalties, and optionally MBR at the best one, on a fixed
seeded validation sample per language. Writes every result and the chosen
setting. Pass the file to evaluate_directional.py with --decoding-config.
"""

from __future__ import annotations

import argparse
import copy
import time

import evaluate_directional as evaluation_runner
import pandas as pd
from experiment_config import profile_record
from mt_common import is_formosan_to_target, write_json
from mt_metrics import headline_metric, macro_average, sentence_statistics
from training_data import validation_subset

SCHEMA_VERSION = 1


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.set_defaults(split="validate")
    parser.add_argument(
        "--length-penalties",
        type=float,
        nargs="+",
        default=[0.8, 1.0, 1.2],
    )
    parser.add_argument(
        "--mbr-candidates",
        type=int,
        default=1,
        help="Also try MBR over this many beam candidates at the best length penalty. 1 skips MBR.",
    )
    parser.add_argument("--eval-samples", type=int, default=200, help="Validation rows per language.")
    parser.add_argument("--seed", type=int, default=42)


def sample_validation(evaluation: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Same per-language sampling rule as the training validation sample."""
    return pd.concat(
        [validation_subset(group, str(language), args) for language, group in evaluation.groupby("lang_code", sort=True)]
    )


def run_setting(
    sample: pd.DataFrame,
    tokenizer,
    model,
    device,
    args: argparse.Namespace,
    runtime,
    *,
    length_penalty: float,
    mbr_candidates: int,
) -> dict[str, object]:
    """Decode the sample with one setting and score it with the direction's headline metric."""
    setting = copy.copy(args)
    setting.length_penalty = length_penalty
    setting.mbr_candidates = mbr_candidates
    start = time.perf_counter()
    hypotheses, _ = evaluation_runner.generate_mode(
        sample,
        tokenizer,
        model,
        mode="default",
        device=device,
        args=setting,
        runtime=runtime,
    )
    seconds = time.perf_counter() - start
    if is_formosan_to_target(args.direction):
        source_column, reference_column = "formosan_sentence", args.target_col
    else:
        source_column, reference_column = args.target_col, "formosan_sentence"
    statistics = sentence_statistics(
        hypotheses.tolist(),
        sample[reference_column].astype(str).tolist(),
        sources=sample[source_column].astype(str).tolist(),
        bleu_tokenize=evaluation_runner.bleu_tokenizer_for(args.direction),
    )
    macro = macro_average(statistics, sample["lang_code"].astype(str).tolist())
    return {
        "length_penalty": length_penalty,
        "mbr_candidates": mbr_candidates,
        "score": macro[headline_metric(args.direction)],
        "seconds_per_sentence": seconds / len(sample),
        "samples": len(sample),
    }


def choose(results: list[dict[str, object]]) -> dict[str, object]:
    """Highest headline score; the earlier setting wins a tie."""
    best = results[0]
    for result in results[1:]:
        if result["score"] > best["score"]:
            best = result
    return best


def tune(
    sample: pd.DataFrame,
    tokenizer,
    model,
    device,
    args: argparse.Namespace,
    runtime,
) -> list[dict[str, object]]:
    def run(length_penalty: float, mbr_candidates: int) -> dict[str, object]:
        return run_setting(
            sample,
            tokenizer,
            model,
            device,
            args,
            runtime,
            length_penalty=length_penalty,
            mbr_candidates=mbr_candidates,
        )

    results = [run(value, 1) for value in args.length_penalties]
    if args.mbr_candidates > 1:
        results.append(run(choose(results)["length_penalty"], args.mbr_candidates))
    return results


def main() -> None:
    args, profile = evaluation_runner.parse_args(add_arguments, output_csv=False)
    if args.split != "validate":
        raise SystemExit("Decoding is tuned on the validation split only")
    if args.decoding_config:
        raise SystemExit("--decoding-config is for evaluation, not tuning")
    if args.eval_samples <= 0 or not args.length_penalties or args.mbr_candidates < 1:
        raise SystemExit("Need a positive --eval-samples, at least one length penalty, and --mbr-candidates >= 1")
    runtime = evaluation_runner.runtime_for(profile)
    evaluation_runner.resolve_target(args)
    contract = evaluation_runner.validate_evaluation_contract(args, profile)
    _, evaluation = evaluation_runner.load_evaluation_rows(args)
    sample = sample_validation(evaluation, args)
    tokenizer, model, device = evaluation_runner.load_model(args, runtime)

    results = tune(sample, tokenizer, model, device, args, runtime)
    best = choose(results)
    write_json(
        args.output_json,
        {
            "schema_version": SCHEMA_VERSION,
            "kind": "decoding_tuning",
            "complete": True,
            "split": args.split,
            "direction": args.direction,
            "headline_metric": headline_metric(args.direction),
            "profile": profile_record(args.profile),
            "contract": contract,
            "fixed_options": evaluation_runner.fixed_decoding_options(args),
            "sample": {
                "seed": args.seed,
                "rows_per_language_limit": args.eval_samples,
                "samples": len(sample),
                "row_ids": sample["row_id"].astype(str).tolist(),
            },
            "results": results,
            "chosen": {key: best[key] for key in ("length_penalty", "mbr_candidates", "score")},
        },
    )
    print(f"chosen: {best}")
    print(f"tuning: {args.output_json}")


if __name__ == "__main__":
    main()
