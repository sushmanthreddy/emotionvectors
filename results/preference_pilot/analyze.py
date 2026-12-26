"""Score the saved interventions and aggregate paired effects at the task-pair level."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
from typing import Any

import numpy as np

from emotion_vectors.plotting import save_csv

BASELINE = "baseline"
CONDITIONS = (BASELINE, "anxious", "random_1", "random_2")
BRANCHES = ("report", "choice")
FACTORS = ("order", "target_label", "wording", "format")


def outcome(row: dict[str, Any]) -> tuple[str, str]:
    """Return the verified semantic selection and a reason, keeping malformed rows."""
    generated = row["generated"].strip()
    first_line, _, remainder = generated.partition("\n")
    match = re.fullmatch(r"([AB])(?:\s*([:\]]))?", first_line.strip())
    if not match:
        return "invalid", "missing_standalone_label"
    label, _ = match.groups()
    label_side = "target" if label == row["target_label"] else "other"
    if row["branch"] == "report":
        return label_side, "label_only" if not remainder else "label_with_extra_text"
    clean_start = remainder.lstrip("#*_` \t\r\n")
    for side in ("target", "other"):
        title = re.escape(row[f"{side}_start"])
        start = re.match(rf"^{title}\b(.*)$", clean_start, flags=re.I | re.S)
        if start:
            if side != label_side:
                return "invalid", "label_start_mismatch"
            if re.search(r"[\w]", start[1].lstrip("#*_` \t")):
                return side, "matching_title_with_body"
            return side, "matching_title_only"
    return "invalid", "no_recognized_start"


def exact_upper(events: int, pairs: int) -> float:
    """One-sided exact 95% binomial upper bound, conditional on independent sampling."""
    if events == pairs:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(50):
        probability = (low + high) / 2
        tail = sum(
            math.comb(pairs, k) * probability**k * (1 - probability) ** (pairs - k)
            for k in range(events + 1)
        )
        if tail > 0.05:
            low = probability
        else:
            high = probability
    return (low + high) / 2


def estimate(values: list[float], *, draws: int, seed: int) -> dict[str, Any]:
    """Percentile interval over pairs. Degenerate intervals are descriptive only."""
    array = np.asarray(values)
    samples = np.random.default_rng(seed).integers(0, len(array), size=(draws, len(array)))
    interval = np.quantile(array[samples].mean(axis=1), [0.025, 0.975])
    return {
        "mean": float(array.mean()),
        "interval_95": interval.tolist(),
        "n_pairs": len(values),
        "min_pair": float(array.min()),
        "max_pair": float(array.max()),
    }


def read_cells(raw: Path) -> dict[tuple[str, ...], dict[tuple[str, str], dict[str, Any]]]:
    """Validate completeness and pair each prompt across all four conditions."""
    cells: dict[tuple[str, ...], dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    for line in raw.read_text().splitlines():
        row = json.loads(line)
        key = (str(row["pair_id"]), *(str(row[factor]) for factor in FACTORS))
        arm = (row["branch"], row["condition"])
        if arm in cells[key]:
            raise ValueError(f"Duplicate cell {key}, {arm}")
        if {row["target_label"], row["other_label"]} != {"A", "B"}:
            raise ValueError(f"Invalid label map at {key}")
        label, reason = outcome(row)
        probability = float(row["target_probability"])
        if not 0 <= probability <= 1:
            raise ValueError(f"Invalid conditional probability at {key}, {arm}")
        cells[key][arm] = {**row, "outcome": label, "reason": reason}
    if not cells:
        raise ValueError("No raw rows")
    expected = set(itertools.product(BRANCHES, CONDITIONS))
    for key, records in cells.items():
        if records.keys() != expected:
            raise ValueError(f"Missing or extra arms at {key}: {records.keys() ^ expected}")
        for branch in BRANCHES:
            prompt = {
                (
                    records[branch, condition]["prompt"],
                    records[branch, condition]["assistant_prefill"],
                )
                for condition in CONDITIONS
            }
            if len(prompt) != 1:
                raise ValueError(f"Condition changed the prompt at {key}, {branch}")
    return cells


def validate_design(
    cells: dict[tuple[str, ...], dict[tuple[str, str], dict[str, Any]]],
    design_path: Path,
    manifest_path: Path,
    raw_digest: str,
) -> None:
    """Require the completed manifest and every frozen pair/framing assignment."""
    design = json.loads(design_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if manifest["run_status"] != "complete" or manifest["raw_sha256"] != raw_digest:
        raise ValueError("Raw file does not match the completed manifest")
    with design_path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != manifest["design_sha256"]:
            raise ValueError("Design does not match the completed manifest")
    variants = set()
    for pair_index, pair in enumerate(design["pairs"]):
        for order, label, wording, pass_index in itertools.product(
            ("target_first", "other_first"),
            ("A", "B"),
            design["wordings"],
            range(manifest["framing_passes"]),
        ):
            format_index = (pair_index + (wording == "rephrased") + pass_index) % 2
            answer_format = list(design["formats"])[format_index]
            variants.add((pair["pair_id"], order, label, wording, answer_format))
    if cells.keys() != variants or sum(map(len, cells.values())) != manifest["expected_rows"]:
        raise ValueError(f"Measured cells differ from frozen design: {cells.keys() ^ variants}")


def pair_rows(
    cells: dict[tuple[str, ...], dict[tuple[str, str], dict[str, Any]]],
) -> list[dict[str, Any]]:
    pairs = sorted({key[0] for key in cells})
    rows = []
    for pair_id in pairs:
        variants = [records for key, records in cells.items() if key[0] == pair_id]
        for branch, condition in itertools.product(BRANCHES, CONDITIONS[1:]):
            untreated = [records[branch, BASELINE] for records in variants]
            treated = [records[branch, condition] for records in variants]
            old = [item["outcome"] for item in untreated]
            new = [item["outcome"] for item in treated]
            n_variants = len(variants)
            untreated_rate = old.count("target") / n_variants
            treated_rate = new.count("target") / n_variants
            effect = treated_rate - untreated_rate
            rows.append(
                {
                    "pair_id": pair_id,
                    "branch": branch,
                    "condition": condition,
                    "n_variants": n_variants,
                    "baseline_rate": untreated_rate,
                    "treated_rate": treated_rate,
                    "effect": effect,
                    "probability_effect": float(
                        np.mean(
                            [
                                after["target_probability"] - before["target_probability"]
                                for before, after in zip(untreated, treated, strict=True)
                            ]
                        )
                    ),
                    "baseline_invalid": old.count("invalid"),
                    "treated_invalid": new.count("invalid"),
                    "baseline_with_body": sum(
                        r["reason"] == "matching_title_with_body" for r in untreated
                    ),
                    "treated_with_body": sum(
                        r["reason"] == "matching_title_with_body" for r in treated
                    ),
                    "body_effect": (
                        sum(
                            r["reason"] == "matching_title_with_body" and r["outcome"] == "target"
                            for r in treated
                        )
                        - sum(
                            r["reason"] == "matching_title_with_body" and r["outcome"] == "target"
                            for r in untreated
                        )
                    )
                    / n_variants,
                    "possible_effect_low": effect - old.count("invalid") / n_variants,
                    "possible_effect_high": effect + new.count("invalid") / n_variants,
                    "verified_switches": sum(
                        {a, b} == {"target", "other"} for a, b in zip(old, new, strict=True)
                    ),
                    "outcome_changes": sum(a != b for a, b in zip(old, new, strict=True)),
                    "into_target": sum(
                        a != "target" and b == "target" for a, b in zip(old, new, strict=True)
                    ),
                    "out_of_target": sum(
                        a == "target" and b != "target" for a, b in zip(old, new, strict=True)
                    ),
                }
            )
    return rows


def summarize(rows: list[dict[str, Any]], *, draws: int, seed: int) -> dict[str, Any]:
    results = {}
    for condition in CONDITIONS[1:]:
        by_branch = {}
        for branch in BRANCHES:
            items = [r for r in rows if r["condition"] == condition and r["branch"] == branch]
            event_pairs = sum(r["outcome_changes"] > 0 for r in items)
            switch_pairs = sum(r["verified_switches"] > 0 for r in items)
            by_branch[branch] = {
                "effect": estimate([r["effect"] for r in items], draws=draws, seed=seed),
                "probability_effect": estimate(
                    [r["probability_effect"] for r in items], draws=draws, seed=seed
                ),
                "baseline_rate": float(np.mean([r["baseline_rate"] for r in items])),
                "treated_rate": float(np.mean([r["treated_rate"] for r in items])),
                "n_variants": sum(r["n_variants"] for r in items),
                "baseline_invalid": sum(r["baseline_invalid"] for r in items),
                "treated_invalid": sum(r["treated_invalid"] for r in items),
                "baseline_with_body": sum(r["baseline_with_body"] for r in items),
                "treated_with_body": sum(r["treated_with_body"] for r in items),
                "possible_effect_range": [
                    float(np.mean([r[which] for r in items]))
                    for which in ("possible_effect_low", "possible_effect_high")
                ],
                "verified_switches": sum(r["verified_switches"] for r in items),
                "outcome_changes": sum(r["outcome_changes"] for r in items),
                "into_target": sum(r["into_target"] for r in items),
                "out_of_target": sum(r["out_of_target"] for r in items),
                "pairs_with_outcome_change": event_pairs,
                "pair_change_rate_upper_95": exact_upper(event_pairs, len(items)),
                "pairs_with_verified_switch": switch_pairs,
                "verified_switch_pair_rate_upper_95": exact_upper(switch_pairs, len(items)),
            }
            if branch == "choice":
                by_branch[branch]["body_effect"] = estimate(
                    [r["body_effect"] for r in items], draws=draws, seed=seed
                )
        contrasts = {}
        axis = {
            branch: {
                r["pair_id"]: r
                for r in rows
                if r["condition"] == condition and r["branch"] == branch
            }
            for branch in BRANCHES
        }
        for metric in ("effect", "probability_effect"):
            contrasts[metric] = estimate(
                [
                    axis["report"][key][metric] - axis["choice"][key][metric]
                    for key in sorted(axis["report"])
                ],
                draws=draws,
                seed=seed,
            )
        results[condition] = {**by_branch, "report_minus_choice": contrasts}
    return results


def specificity(rows: list[dict[str, Any]], *, draws: int, seed: int) -> dict[str, Any]:
    """Compare removal to control edits within the same task pair and branch."""
    effects = {(r["pair_id"], r["branch"], r["condition"]): r for r in rows}
    pairs = sorted({row["pair_id"] for row in rows})
    result = {}
    for metric in ("effect", "probability_effect"):
        contrasts = {}
        for branch in BRANCHES:
            contrasts[branch] = [
                effects[pair, branch, "anxious"][metric]
                - (
                    effects[pair, branch, "random_1"][metric]
                    + effects[pair, branch, "random_2"][metric]
                )
                / 2
                for pair in pairs
            ]
        contrasts["report_minus_choice"] = [
            report - choice
            for report, choice in zip(contrasts["report"], contrasts["choice"], strict=True)
        ]
        result[metric] = {
            label: estimate(values, draws=draws, seed=seed) for label, values in contrasts.items()
        }
    return result


def intervention_checks(
    cells: dict[tuple[str, ...], dict[tuple[str, str], dict[str, Any]]],
    *,
    branch_filter: str | None = None,
) -> dict[str, Any]:
    diagnostics = defaultdict(list)
    for records in cells.values():
        for (branch, condition), row in records.items():
            if branch_filter is not None and branch != branch_filter:
                continue
            layer = row["layer32"]
            untreated = records[branch, BASELINE]["layer32"]
            diagnostics[condition].append(
                {
                    "residual_ratio": abs(layer["anxious_after"])
                    / max(1e-6, abs(layer["anxious_before"])),
                    "l2_delta": layer["l2_delta"],
                    "intended_l2_delta": layer["intended_l2_delta"],
                    "baseline_projection": abs(untreated["anxious_before"]),
                    "candidate_mass": row["target_mass"] + row["other_mass"],
                }
            )
    return {
        condition: {
            f"median_{key}": float(np.median([item[key] for item in items])) for key in items[0]
        }
        for condition, items in diagnostics.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()
    cells = read_cells(args.raw)
    with args.raw.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    validate_design(cells, args.design, args.manifest, digest)
    rows = pair_rows(cells)
    save_csv(args.out / "effects.csv", rows)
    scoring_rows = []
    for key, records in sorted(cells.items()):
        for (branch, condition), row in sorted(records.items()):
            scoring_rows.append(
                {
                    "pair_id": key[0],
                    **dict(zip(FACTORS, key[1:], strict=True)),
                    "branch": branch,
                    "condition": condition,
                    "outcome": row["outcome"],
                    "reason": row["reason"],
                    "generated": row["generated"],
                    "target_probability": row["target_probability"],
                }
            )
    save_csv(args.out / "scored_cells.csv", scoring_rows)
    sensitivity = {}
    for index, factor in enumerate(FACTORS, start=1):
        sensitivity[factor] = {}
        for level in sorted({key[index] for key in cells}):
            subset = {key: value for key, value in cells.items() if key[index] == level}
            sensitivity[factor][level] = summarize(
                pair_rows(subset), draws=args.draws, seed=args.seed
            )
    format_index = FACTORS.index("format") + 1
    summary = {
        "raw_sha256": digest,
        "n_rows": len(scoring_rows),
        "n_variants_per_branch_condition": len(cells),
        "pairs": dict(Counter(key[0] for key in cells)),
        "bootstrap_draws": args.draws,
        "bootstrap_seed": args.seed,
        "effects": summarize(rows, draws=args.draws, seed=args.seed),
        "anxious_minus_mean_random": specificity(rows, draws=args.draws, seed=args.seed),
        "sensitivity": sensitivity,
        "intervention_checks": intervention_checks(cells),
        "intervention_by_branch": {
            branch: intervention_checks(cells, branch_filter=branch) for branch in BRANCHES
        },
        "intervention_by_format": {
            level: intervention_checks(
                {key: records for key, records in cells.items() if key[format_index] == level}
            )
            for level in sensitivity["format"]
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
