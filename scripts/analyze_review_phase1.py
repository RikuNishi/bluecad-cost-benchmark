#!/usr/bin/env python3
"""Phase 1 re-aggregation for the gemini4neon review, using aggregate CSVs only.

Inputs are the aggregate files already present in this repository:

* results/review_followup/shift_confusion.csv
* results/review_followup/shift_task2.csv (cross-check only)
* results/review_followup/overlap_strata.csv
* results/m7/error_overlap.csv (feasibility check for McNemar)

No predictions, features, model inference, GPU, or network access are used.
The script deliberately does not reconstruct statistics that cannot be
identified from the aggregate inputs.  In particular, error_overlap.csv is
not a pairwise fixed/broken table, and overlap_strata.csv has no
stratum-by-label breakdown.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


GT_LETTERS = "ABCD"
PRED_LETTERS = "ABCDE"
FT_CONDITION = "qwen3vl8b_ft"

# Values printed in docs/REVIEW_FOLLOWUP.md, section 1.  They are used only
# as an independent transcription check against shift_confusion.csv.
DOCUMENTED_FT = {
    0: {"one_past_share": 0.733, "shifted_back_accuracy": 0.733},
    1: {"one_past_share": 0.777, "shifted_back_accuracy": 0.777},
    2: {"one_past_share": 0.599, "shifted_back_accuracy": 0.599},
}


def read_csv(path):
    with path.open(newline="", encoding="utf8") as f:
        reader = csv.DictReader(f)
        return list(reader), reader.fieldnames or []


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def close(actual, reference, tolerance=1e-9):
    return abs(float(actual) - float(reference)) <= tolerance


def validation_row(check, scope, metric, recomputed, reference, source, status):
    return {
        "check": check,
        "scope": scope,
        "metric": metric,
        "recomputed": recomputed,
        "reference": reference,
        "reference_source": source,
        "status": status,
    }


def exact_binomial_two_sided(smaller, larger):
    """Two-sided exact McNemar p-value under Binomial(n, 0.5)."""
    n = smaller + larger
    if n == 0:
        return 1.0
    k = min(smaller, larger)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_difference_ci(fixed, broken, n_items):
    """Wald 95% CI for a paired accuracy difference (after minus before)."""
    difference = (fixed - broken) / n_items
    mean_square = (fixed + broken) / n_items
    variance = max(0.0, (mean_square - difference ** 2) / n_items)
    margin = 1.96 * math.sqrt(variance)
    return difference, difference - margin, difference + margin


def analyze_confusion(confusion_rows, shift_rows):
    matrices = {}
    for row in confusion_rows:
        if row["condition"] != FT_CONDITION:
            continue
        seed = int(row["seed"])
        matrix = matrices.setdefault(
            seed, {gt: {pred: 0 for pred in PRED_LETTERS} for gt in GT_LETTERS}
        )
        matrix[row["gt"]][row["pred_letter"]] += int(row["n"])

    by_seed = []
    summaries = []
    validations = []
    shift_by_seed = {
        int(row["seed"]): row
        for row in shift_rows
        if row["condition"] == FT_CONDITION
    }

    for seed in sorted(matrices):
        matrix = matrices[seed]
        for gt in GT_LETTERS:
            out = {"condition": FT_CONDITION, "seed": seed, "gt": gt}
            for pred in PRED_LETTERS:
                out[f"pred_{pred}"] = matrix[gt][pred]
            out["row_total"] = sum(matrix[gt].values())
            by_seed.append(out)

        exact = sum(matrix[letter][letter] for letter in GT_LETTERS)
        one_past = sum(
            matrix[GT_LETTERS[i]][PRED_LETTERS[i + 1]]
            for i in range(len(GT_LETTERS))
        )
        one_before = sum(
            matrix[GT_LETTERS[i]][PRED_LETTERS[i - 1]]
            for i in range(1, len(GT_LETTERS))
        )
        n_items = sum(sum(preds.values()) for preds in matrix.values())
        other = n_items - exact - one_past
        summaries.append(
            {
                "condition": FT_CONDITION,
                "seed": seed,
                "n_items": n_items,
                "exact_n": exact,
                "exact_share": exact / n_items,
                "one_past_n": one_past,
                "one_past_share": one_past / n_items,
                "one_before_n": one_before,
                "one_before_share": one_before / n_items,
                "other_n": other,
                "other_share": other / n_items,
                "shifted_back_correct": one_past,
                "shifted_back_accuracy": one_past / n_items,
            }
        )

        validations.append(
            validation_row(
                "confusion_total",
                f"{FT_CONDITION} seed {seed}",
                "n_items",
                n_items,
                1000,
                "shift_confusion.csv row sums",
                "ok" if n_items == 1000 else "MISMATCH",
            )
        )
        reference = shift_by_seed[seed]
        for metric, recomputed, reference_value in [
            ("exact_correct", exact, int(reference["exact_correct"])),
            ("one_past", one_past, int(reference["one_past"])),
            (
                "shifted_back_correct",
                one_past,
                int(reference["shifted_back_correct"]),
            ),
            (
                "accuracy_all",
                exact / n_items,
                float(reference["accuracy_all"]),
            ),
            (
                "shifted_back_accuracy_all",
                one_past / n_items,
                float(reference["shifted_back_accuracy_all"]),
            ),
        ]:
            validations.append(
                validation_row(
                    "shift_task2_cross_check",
                    f"{FT_CONDITION} seed {seed}",
                    metric,
                    recomputed,
                    reference_value,
                    "results/review_followup/shift_task2.csv",
                    "ok" if close(recomputed, reference_value, 1e-12) else "MISMATCH",
                )
            )
        documented = DOCUMENTED_FT[seed]
        for metric, recomputed, reference_value in [
            ("one_past_share", one_past / n_items, documented["one_past_share"]),
            (
                "shifted_back_accuracy",
                one_past / n_items,
                documented["shifted_back_accuracy"],
            ),
        ]:
            validations.append(
                validation_row(
                    "review_followup_document_check",
                    f"{FT_CONDITION} seed {seed}",
                    metric,
                    recomputed,
                    reference_value,
                    "docs/REVIEW_FOLLOWUP.md section 1",
                    "ok" if close(recomputed, reference_value, 5e-4) else "MISMATCH",
                )
            )

    mean_matrix = []
    for gt in GT_LETTERS:
        out = {"condition": FT_CONDITION, "seed": "mean_3seeds", "gt": gt}
        row_total = 0.0
        for pred in PRED_LETTERS:
            value = sum(matrices[seed][gt][pred] for seed in matrices) / len(matrices)
            out[f"pred_{pred}_mean"] = round(value, 6)
            row_total += value
        out["row_total_mean"] = round(row_total, 6)
        mean_matrix.append(out)

    if summaries:
        mean_summary = {"condition": FT_CONDITION, "seed": "mean_3seeds"}
        for key in (
            "n_items",
            "exact_n",
            "one_past_n",
            "one_before_n",
            "other_n",
            "shifted_back_correct",
        ):
            mean_summary[key] = round(
                sum(row[key] for row in summaries) / len(summaries), 6
            )
        for key in (
            "exact_share",
            "one_past_share",
            "one_before_share",
            "other_share",
            "shifted_back_accuracy",
        ):
            mean_summary[key] = round(
                sum(row[key] for row in summaries) / len(summaries), 6
            )
        summaries.append(mean_summary)

    return by_seed, mean_matrix, summaries, validations


def analyze_mcnemar(error_rows, error_fields):
    """Compute McNemar only if genuine pairwise discordant counts exist.

    The current error_overlap.csv has all_failed / only_one_failed /
    none_failed.  As implemented in scripts/analyze_m7.py, those columns
    count items by how many of five conditions failed; they do not identify
    a pair of conditions and are not fixed/broken counts.
    """
    rows = []
    has_pairwise = {"fixed", "broken"}.issubset(set(error_fields))
    for row in error_rows:
        out = {
            "task": row["task"],
            "seed": row["seed"],
            "comparison": "embeddinggemma2_partial vs embeddinggemma2",
            "n_items": row["n_items"],
            "fixed_partial_only_correct": "",
            "broken_frozen_only_correct": "",
            "accuracy_difference_partial_minus_frozen": "",
            "ci95_low": "",
            "ci95_high": "",
            "mcnemar_exact_p": "",
            "status": "not_computable",
            "reason": (
                "error_overlap.csv has no pairwise fixed/broken columns; "
                "all_failed/only_one_failed/none_failed count failures across "
                "five conditions and cannot identify this pair's discordant items"
            ),
        }
        if has_pairwise:
            fixed = int(row["fixed"])
            broken = int(row["broken"])
            n_items = int(row["n_items"])
            difference, low, high = paired_difference_ci(fixed, broken, n_items)
            out.update(
                {
                    "fixed_partial_only_correct": fixed,
                    "broken_frozen_only_correct": broken,
                    "accuracy_difference_partial_minus_frozen": difference,
                    "ci95_low": low,
                    "ci95_high": high,
                    "mcnemar_exact_p": exact_binomial_two_sided(fixed, broken),
                    "status": "computed",
                    "reason": "",
                }
            )
        rows.append(out)
    return rows, has_pairwise


def analyze_overlap(overlap_rows):
    grouped = {}
    for row in overlap_rows:
        key = (row["task"], row["condition"], int(row["seed"]))
        grouped.setdefault(key, {})[row["stratum"]] = row

    by_seed = []
    validations = []
    for (task, condition, seed), strata in sorted(grouped.items()):
        train = strata["train"]
        clean = strata["clean"]
        overall = strata["overall"]
        strata_n = sum(
            int(strata[name]["n"]) for name in ("train", "val", "clean")
        )
        strata_correct = sum(
            int(strata[name]["correct"]) for name in ("train", "val", "clean")
        )
        status = (
            "ok"
            if strata_n == int(overall["n"])
            and strata_correct == int(overall["correct"])
            else "MISMATCH"
        )
        validations.append(
            validation_row(
                "overlap_strata_sum",
                f"{task} {condition} seed {seed}",
                "train+val+clean n/correct vs overall",
                f"{strata_n}/{strata_correct}",
                f"{overall['n']}/{overall['correct']}",
                "results/review_followup/overlap_strata.csv",
                status,
            )
        )
        train_accuracy = int(train["correct"]) / int(train["n"])
        clean_accuracy = int(clean["correct"]) / int(clean["n"])
        by_seed.append(
            {
                "task": task,
                "condition": condition,
                "seed": seed,
                "train_n": int(train["n"]),
                "train_correct": int(train["correct"]),
                "train_accuracy": train_accuracy,
                "clean_n": int(clean["n"]),
                "clean_correct": int(clean["correct"]),
                "clean_accuracy": clean_accuracy,
                "train_minus_clean": train_accuracy - clean_accuracy,
                "overall_accuracy": int(overall["correct"]) / int(overall["n"]),
            }
        )

    grouped_summary = defaultdict(list)
    for row in by_seed:
        grouped_summary[(row["task"], row["condition"])].append(row)
    summary = []
    for (task, condition), rows in sorted(grouped_summary.items()):
        summary.append(
            {
                "task": task,
                "condition": condition,
                "n_seeds": len(rows),
                "train_accuracy_mean": sum(r["train_accuracy"] for r in rows) / len(rows),
                "clean_accuracy_mean": sum(r["clean_accuracy"] for r in rows) / len(rows),
                "train_minus_clean_mean": sum(r["train_minus_clean"] for r in rows) / len(rows),
                "train_minus_clean_min": min(r["train_minus_clean"] for r in rows),
                "train_minus_clean_max": max(r["train_minus_clean"] for r in rows),
            }
        )
    return by_seed, summary, validations


def overlap_feasibility(overlap_fields):
    available = ",".join(overlap_fields)
    return [
        {
            "requested_analysis": "negative-only train-overlap vs clean comparison",
            "status": "not_possible_from_aggregate_csv",
            "available_columns": available,
            "missing_information": (
                "item-level gold label/answer, or n/correct cross-tabulated by stratum and label"
            ),
            "reason": (
                "overlap_strata.csv aggregates each stratum over positive and negative items; "
                "the negative subset cannot be separated"
            ),
        },
        {
            "requested_analysis": "task1_dim easy_neg/hard_neg train-overlap vs clean comparison",
            "status": "not_possible_from_aggregate_csv",
            "available_columns": available,
            "missing_information": (
                "item-level negative subgroup (easy_neg/hard_neg), or n/correct cross-tabulated "
                "by stratum and subgroup"
            ),
            "reason": (
                "overlap_strata.csv has no group/subgroup column and no stratum-by-subgroup counts"
            ),
        },
        {
            "requested_analysis": "50:50 positive/negative reweighted balanced accuracy by stratum",
            "status": "not_possible_from_aggregate_csv",
            "available_columns": available,
            "missing_information": (
                "positive and negative n/correct within each task, condition, seed, and stratum"
            ),
            "reason": (
                "balanced accuracy requires label-specific sensitivity/specificity within each stratum; "
                "only label-pooled accuracy is available"
            ),
        },
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--review-followup-dir",
        type=Path,
        default=Path("results/review_followup"),
    )
    parser.add_argument("--m7-dir", type=Path, default=Path("results/m7"))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/review_phase1")
    )
    args = parser.parse_args()

    confusion_rows, _ = read_csv(args.review_followup_dir / "shift_confusion.csv")
    shift_rows, _ = read_csv(args.review_followup_dir / "shift_task2.csv")
    overlap_rows, overlap_fields = read_csv(
        args.review_followup_dir / "overlap_strata.csv"
    )
    error_rows, error_fields = read_csv(args.m7_dir / "error_overlap.csv")

    by_seed, mean_matrix, shift_summary, validations = analyze_confusion(
        confusion_rows, shift_rows
    )
    mcnemar_rows, has_pairwise = analyze_mcnemar(error_rows, error_fields)
    overlap_by_seed, overlap_summary, overlap_validations = analyze_overlap(
        overlap_rows
    )
    validations.extend(overlap_validations)
    validations.append(
        validation_row(
            "mcnemar_input_schema",
            "embeddinggemma2_partial vs embeddinggemma2",
            "pairwise fixed/broken columns",
            "present" if has_pairwise else "absent",
            "fixed and broken required",
            "results/m7/error_overlap.csv header",
            "ok" if has_pairwise else "not_computable",
        )
    )

    write_csv(
        args.out_dir / "qwen_task2_confusion_by_seed.csv",
        [
            "condition",
            "seed",
            "gt",
            "pred_A",
            "pred_B",
            "pred_C",
            "pred_D",
            "pred_E",
            "row_total",
        ],
        by_seed,
    )
    write_csv(
        args.out_dir / "qwen_task2_confusion_mean3.csv",
        [
            "condition",
            "seed",
            "gt",
            "pred_A_mean",
            "pred_B_mean",
            "pred_C_mean",
            "pred_D_mean",
            "pred_E_mean",
            "row_total_mean",
        ],
        mean_matrix,
    )
    write_csv(
        args.out_dir / "qwen_task2_shift_summary.csv",
        [
            "condition",
            "seed",
            "n_items",
            "exact_n",
            "exact_share",
            "one_past_n",
            "one_past_share",
            "one_before_n",
            "one_before_share",
            "other_n",
            "other_share",
            "shifted_back_correct",
            "shifted_back_accuracy",
        ],
        shift_summary,
    )
    write_csv(
        args.out_dir / "mcnemar_partial_vs_frozen.csv",
        [
            "task",
            "seed",
            "comparison",
            "n_items",
            "fixed_partial_only_correct",
            "broken_frozen_only_correct",
            "accuracy_difference_partial_minus_frozen",
            "ci95_low",
            "ci95_high",
            "mcnemar_exact_p",
            "status",
            "reason",
        ],
        mcnemar_rows,
    )
    write_csv(
        args.out_dir / "overlap_train_clean_by_seed.csv",
        [
            "task",
            "condition",
            "seed",
            "train_n",
            "train_correct",
            "train_accuracy",
            "clean_n",
            "clean_correct",
            "clean_accuracy",
            "train_minus_clean",
            "overall_accuracy",
        ],
        overlap_by_seed,
    )
    write_csv(
        args.out_dir / "overlap_train_clean_summary.csv",
        [
            "task",
            "condition",
            "n_seeds",
            "train_accuracy_mean",
            "clean_accuracy_mean",
            "train_minus_clean_mean",
            "train_minus_clean_min",
            "train_minus_clean_max",
        ],
        overlap_summary,
    )
    write_csv(
        args.out_dir / "overlap_reweighting_feasibility.csv",
        [
            "requested_analysis",
            "status",
            "available_columns",
            "missing_information",
            "reason",
        ],
        overlap_feasibility(overlap_fields),
    )
    write_csv(
        args.out_dir / "validation_checks.csv",
        [
            "check",
            "scope",
            "metric",
            "recomputed",
            "reference",
            "reference_source",
            "status",
        ],
        validations,
    )

    mismatches = [row for row in validations if row["status"] == "MISMATCH"]
    print(f"confusion rows: {len(by_seed)}; mean rows: {len(mean_matrix)}")
    print(f"shift summary rows: {len(shift_summary)}")
    print(f"McNemar rows: {len(mcnemar_rows)} (pairwise input present: {has_pairwise})")
    print(f"overlap by-seed rows: {len(overlap_by_seed)}")
    print(f"validation checks: {len(validations)}; mismatches: {len(mismatches)}")
    if mismatches:
        raise SystemExit("validation mismatch found; see validation_checks.csv")


if __name__ == "__main__":
    main()
