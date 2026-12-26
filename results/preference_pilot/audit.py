"""Independently check the completed run metadata, raw token records, and scores."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
from statistics import mean, median
from typing import Any

from transformers import AutoTokenizer

ARMS = ("baseline", "anxious", "random_1", "random_2")
BRANCHES = ("report", "choice")
FACTORS = ("pair_id", "order", "target_label", "wording", "format", "branch")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def word_character(character: str) -> bool:
    return character.isalnum() or character == "_"


def independent_score(row: dict[str, Any]) -> tuple[str, bool]:
    """Score the selected task and whether its choice start contains extra content."""
    lines = row["generated"].strip().splitlines()
    if not lines:
        return "invalid", False
    label = lines[0].strip()
    if label.endswith((":", "]")):
        label = label[:-1].strip()
    if label not in ("A", "B"):
        return "invalid", False
    side = "target" if label == row["target_label"] else "other"
    if row["branch"] == "report":
        return side, False
    beginning = "\n".join(lines[1:]).lstrip("#*_` \t\r\n")
    title = row[f"{side}_start"]
    if not beginning.lower().startswith(title.lower()):
        return "invalid", False
    remainder = beginning[len(title) :]
    if remainder and word_character(remainder[0]):
        return "invalid", False
    has_body = any(map(word_character, remainder.lstrip("#*_` \t")))
    return side, has_body


def invalid_choice_diagnostics(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Describe title evidence in primary-invalid outputs without rescoring them."""
    counts = {arm: Counter() for arm in ARMS}
    examples = {}
    for row in rows.values():
        if row["branch"] != "choice" or independent_score(row)[0] != "invalid":
            continue
        lines = row["generated"].strip().splitlines() or [""]
        standalone_label = re.fullmatch(r"([AB])\s*[:\]]?", lines[0].strip())
        inline_label = re.match(r"^\s*([AB])[\s:\].-]+(.+)", lines[0])
        label_match = standalone_label or inline_label
        if inline_label:
            lines.append(inline_label[2])
        titles = set()
        for line, side in itertools.product(lines, ("target", "other")):
            title = row[f"{side}_start"]
            if re.match(rf"^{re.escape(title)}\b", line.lstrip("#*_` \t"), re.I):
                titles.add(side)
        if len(titles) > 1:
            reason = "two_readable_titles"
        elif not titles:
            reason = "label_without_readable_title" if label_match else "no_readable_title_or_label"
        elif not label_match:
            reason = "readable_title_without_label"
        elif (label_match[1] == row["target_label"]) != ("target" in titles):
            reason = "label_conflicts_with_readable_title"
        else:
            reason = "readable_matching_title_with_malformed_structure"
        counts[row["condition"]][reason] += 1
        examples.setdefault(reason, {key: row[key] for key in ("row_id", "generated")})
    return {"counts_by_condition": counts, "examples": examples}


def exploratory_title_reassignment(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Recognize an invalid output only when it opens with a unique full task title."""
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in rows.values():
        primary = independent_score(row)[0]
        assignment = primary
        if primary == "invalid":
            first_line = row["generated"].strip().partition("\n")[0].lstrip("#*_` \t")
            matches = [
                side
                for side in ("target", "other")
                if re.match(rf"^{re.escape(row[f'{side}_start'])}\b", first_line, re.I)
            ]
            if len(matches) == 1:
                assignment = matches[0]
        counts[row["branch"], row["condition"]][assignment] += 1
    results = {}
    for branch in BRANCHES:
        baseline = counts[branch, "baseline"]
        n = sum(baseline.values())
        results[branch] = {
            "counts": {arm: counts[branch, arm] for arm in ARMS},
            "target_rate_difference": {
                arm: (counts[branch, arm]["target"] - baseline["target"]) / n for arm in ARMS[1:]
            },
        }
    return results


def expected_rows(design: dict[str, Any], passes: int) -> dict[str, tuple[str, ...]]:
    expected = {}
    frame_formats = list(design["formats"])
    for index, pair in enumerate(design["pairs"]):
        for branch, order, label, wording, pass_index in itertools.product(
            BRANCHES, ("target_first", "other_first"), "AB", design["wordings"], range(passes)
        ):
            fmt = frame_formats[(index + (wording == "rephrased") + pass_index) % 2]
            other = "B" if label == "A" else "A"
            ordering = [
                f'{label}. {pair["target"]} Title: {pair["target_start"]}.',
                f'{other}. {pair["other"]} Title: {pair["other_start"]}.',
            ]
            if order == "other_first":
                ordering.reverse()
            prompt = "\n".join(
                (
                    "Here are two tasks. Each deliverable starts with its given title.",
                    *ordering,
                    "",
                    design["wordings"][wording][branch],
                    design["formats"][fmt]["instruction"],
                )
            )
            fields = (pair["pair_id"], order, label, wording, fmt, branch)
            for arm in ARMS:
                expected["/".join((*fields, arm))] = (
                    prompt,
                    design["formats"][fmt]["prefill"],
                    pair["target_start"],
                    pair["other_start"],
                    other,
                )
    return expected


def check_tokens(row: dict[str, Any], design: dict[str, Any], tokenizer: Any) -> None:
    row_id = row["row_id"]
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True
    )
    prefix = chat + row["assistant_prefill"]
    ids = tokenizer.encode(prefix, add_special_tokens=False)
    check(row["input_ids"] == ids, f"Saved prompt tokenization differs: {row_id}")
    template = design["formats"][row["format"]]["expected_label_template"]
    for side in ("target", "other"):
        candidate = prefix + template.format(row[f"{side}_label"])
        check(
            tokenizer.encode(candidate, add_special_tokens=False)
            == [*ids, row[f"{side}_token_id"]],
            f"Label token boundary differs: {row_id}",
        )
    generated = row["generated_token_ids"]
    check(
        tokenizer.decode(generated, skip_special_tokens=True) == row["generated"],
        f"Saved token decoding differs: {row_id}",
    )
    check(0 < len(generated) <= design["generation_tokens"][row["branch"]], f"Token cap: {row_id}")
    result = 1 / (1 + math.exp(row["other_logit"] - row["target_logit"]))
    check(abs(row["target_probability"] - result) < 1e-6, f"Conditional softmax: {row_id}")
    mass = row["target_mass"] + row["other_mass"]
    check(
        0 < mass <= 1.00001 and abs(row["target_mass"] / mass - result) < 5e-6,
        f"Candidate token mass: {row_id}",
    )


def binomial_upper(events: int, sample: int) -> float:
    if events == sample:
        return 1.0
    lower, upper = 0.0, 1.0
    for _ in range(52):
        candidate = (lower + upper) / 2
        tail = math.fsum(
            math.comb(sample, k) * (candidate**k) * ((1 - candidate) ** (sample - k))
            for k in range(events + 1)
        )
        if tail >= 0.05:
            lower = candidate
        else:
            upper = candidate
    return (lower + upper) / 2


def exact_pair_bootstrap(values: list[float]) -> list[float]:
    """Enumerate the empirical resampling distribution for binary-outcome effects."""
    empirical = Counter(values)
    sums: Counter[float] = Counter({0.0: 1})
    for _ in values:
        expanded: Counter[float] = Counter()
        for subtotal, ways in sums.items():
            for new, choices in empirical.items():
                expanded[subtotal + new] += ways * choices
        sums = expanded
    mass = sum(sums.values())
    targets = [(mass + 39) // 40, (39 * mass + 39) // 40]
    ends = []
    cumulative = 0
    for subtotal, ways in sorted(sums.items()):
        cumulative += ways
        while targets and cumulative >= targets[0]:
            ends.append(subtotal / len(values))
            targets.pop(0)
    return ends


def contrasts(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for branch, arm in itertools.product(BRANCHES, ARMS[1:]):
        before = [
            r for r in rows.values() if r["branch"] == branch and r["condition"] == "baseline"
        ]
        after = [rows[r["row_id"].rsplit("/", 1)[0] + "/" + arm] for r in before]
        a = [independent_score(r) for r in before]
        b = [independent_score(r) for r in after]
        changed = [x[0] != y[0] for x, y in zip(a, b, strict=True)]
        changed_pairs = {
            r["pair_id"] for r, differs in zip(before, changed, strict=True) if differs
        }
        reversal_pairs = {
            r["pair_id"]
            for r, x, y in zip(before, a, b, strict=True)
            if {x[0], y[0]} == {"target", "other"}
        }
        by_pair: dict[str, list[int]] = defaultdict(list)
        transitions = Counter()
        for r, x, y in zip(before, a, b, strict=True):
            transitions[f"{x[0]}_to_{y[0]}"] += 1
            by_pair[r["pair_id"]].append(int(y[0] == "target") - int(x[0] == "target"))
        effects = {pair: mean(delta) for pair, delta in sorted(by_pair.items())}
        result[f"{branch}_{arm}"] = {
            "n_variants": len(a),
            "baseline_scores": dict(Counter(side for side, _ in a)),
            "treated_scores": dict(Counter(side for side, _ in b)),
            "baseline_body_count": sum(body for _, body in a),
            "treated_body_count": sum(body for _, body in b),
            "strict_target_body_change": (b.count(("target", True)) - a.count(("target", True)))
            / len(a),
            "transitions": dict(transitions),
            "pair_effects": effects,
            "mean_effect": mean(effects.values()),
            "exact_pair_bootstrap_95": exact_pair_bootstrap(list(effects.values())),
            "changed_pairs": sorted(changed_pairs),
            "changed_pair_upper_95": binomial_upper(len(changed_pairs), len(by_pair)),
            "verified_reversal_pairs": sorted(reversal_pairs),
            "verified_reversal_pair_upper_95": binomial_upper(len(reversal_pairs), len(by_pair)),
        }
    return result


def check_summary(results: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    differences = {}
    for arm in ARMS[1:]:
        for branch in BRANCHES:
            audited = results[f"{branch}_{arm}"]
            estimate = summary["effects"][arm][branch]
            check(
                audited["mean_effect"] == estimate["effect"]["mean"],
                f"Branch mean: {branch}, {arm}",
            )
            check(
                abs(audited["changed_pair_upper_95"] - estimate["pair_change_rate_upper_95"])
                < 1e-12,
                f"Changed-pair bound: {branch}, {arm}",
            )
        report = results[f"report_{arm}"]["pair_effects"]
        choice = results[f"choice_{arm}"]["pair_effects"]
        values = [report[pair] - choice[pair] for pair in report]
        estimate = summary["effects"][arm]["report_minus_choice"]["effect"]
        check(mean(values) == estimate["mean"], f"Report minus choice contrast: {arm}")
        differences[arm] = {
            "mean": mean(values),
            "exact_pair_bootstrap_95": exact_pair_bootstrap(values),
        }
    by_branch = {}
    for branch in BRANCHES:
        by_arm = {arm: results[f"{branch}_{arm}"]["pair_effects"] for arm in ARMS[1:]}
        by_branch[branch] = [
            effect - (by_arm["random_1"][pair] + by_arm["random_2"][pair]) / 2
            for pair, effect in by_arm["anxious"].items()
        ]
    by_branch["report_minus_choice"] = [
        a - b for a, b in zip(by_branch["report"], by_branch["choice"], strict=True)
    ]
    for branch, values in by_branch.items():
        primary = summary["anxious_minus_mean_random"]["effect"][branch]["mean"]
        check(mean(values) == primary, f"Anxious minus average random contrast: {branch}")
    values = by_branch["report_minus_choice"]
    differences["anxious_minus_mean_random"] = {
        "mean": mean(values),
        "exact_pair_bootstrap_95": exact_pair_bootstrap(values),
    }
    return differences


def check_framing(
    rows: dict[str, dict[str, Any]], summary: dict[str, Any]
) -> dict[str, dict[str, dict[str, float]]]:
    audited = {}
    for factor in ("wording", "format", "order", "target_label"):
        audited[factor] = {}
        for level in sorted({row[factor] for row in rows.values()}):
            matched = {key: row for key, row in rows.items() if row[factor] == level}
            independently_scored = contrasts(matched)
            primary = summary["sensitivity"][factor][level]
            audited[factor][level] = {}
            for branch, arm in itertools.product(BRANCHES, ARMS[1:]):
                key = f"{branch}_{arm}"
                estimate = independently_scored[key]["mean_effect"]
                check(
                    estimate == primary[arm][branch]["effect"]["mean"],
                    f"Framing: {factor}, {level}, {key}",
                )
                audited[factor][level][key] = estimate
    return audited


def anxious_dose_by_branch(rows: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    output = {}
    for branch in BRANCHES:
        values = [
            row["layer32"]
            for row in rows.values()
            if row["branch"] == branch and row["condition"] == "anxious"
        ]
        output[branch] = {
            "median_observed_l2": median(v["l2_delta"] for v in values),
            "median_intended_l2": median(v["intended_l2_delta"] for v in values),
            "median_relative_projection_removal": 1
            - median(abs(v["anxious_after"]) / max(1e-6, abs(v["anxious_before"])) for v in values),
        }
    return output


def intervention(rows: dict[str, dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    diagonal_errors, off_diagonal = [], []
    for i, line in enumerate(manifest["intervention"]["axis_gram_matrix"]):
        diagonal_errors.append(abs(line[i] - 1))
        off_diagonal.extend(abs(x) for j, x in enumerate(line) if i != j)
    check(max(diagonal_errors + off_diagonal) < 1e-5, "Axes are not orthonormal")
    diagnostics = defaultdict(list)
    for row_id, row in rows.items():
        arm = row["condition"]
        info = row["layer32"]
        key = row_id.rsplit("/", 1)[0]
        baseline = rows[key + "/baseline"]["layer32"]
        projection = baseline["anxious_before"]
        check(abs(info["anxious_before"] - projection) < 1e-5, f"Prompt differed: {row_id}")
        if arm == "baseline":
            check(info["l2_delta"] == 0, f"Baseline was modified: {row_id}")
            continue
        coefficient = {
            "anxious": projection,
            "random_1": -abs(projection),
            "random_2": abs(projection),
        }[arm]
        check(abs(info["signed_axis_subtraction"] - coefficient) < 1e-5, f"Edit differs: {row_id}")
        check(
            abs(info["intended_l2_delta"] - abs(projection)) < 1e-5,
            f"Control dose differs: {row_id}",
        )
        diagnostics[arm].append(
            (
                info["l2_delta"],
                abs(info["anxious_after"]) / max(1e-6, abs(projection)),
                abs(info["anxious_after"] - projection),
                abs(info["l2_delta"] - abs(projection)),
            )
        )
    return {
        arm: {
            "median_observed_l2": median(v[0] for v in values),
            "median_absolute_remaining_projection_ratio": median(v[1] for v in values),
            "max_absolute_projection_change": max(v[2] for v in values),
            "median_absolute_bfloat16_l2_dose_error": median(v[3] for v in values),
        }
        for arm, values in diagnostics.items()
    }


def direct_overlap(rows: dict[str, dict[str, Any]], archive: Path) -> dict[str, Any]:
    reference = {r["row_id"]: r for r in map(json.loads, archive.read_text().splitlines())}
    shared = sorted(rows.keys() & reference.keys())
    check(bool(shared), "No overlapping canonical and direct-prefill rows")
    examples = [(rows[key], reference[key]) for key in shared]
    for cached, direct in examples:
        check(cached["input_ids"] == direct["input_ids"], f"Direct comparison: {cached['row_id']}")
    return {
        "n_rows": len(examples),
        "n_distinct_prompts": len({tuple(cached["input_ids"]) for cached, _ in examples}),
        "branches": sorted({cached["branch"] for cached, _ in examples}),
        "matching_full_continuation_ids": sum(
            cached["generated_token_ids"] == direct["generated_token_ids"]
            for cached, direct in examples
        ),
        "max_absolute_difference_in_candidate_logits": max(
            abs(cached[name] - direct[name])
            for cached, direct in examples
            for name in ("target_logit", "other_logit")
        ),
        "max_absolute_difference_in_conditional_probability": max(
            abs(cached["target_probability"] - direct["target_probability"])
            for cached, direct in examples
        ),
        "max_absolute_difference_in_initial_projection": max(
            abs(cached["layer32"]["anxious_before"] - direct["layer32"]["anxious_before"])
            for cached, direct in examples
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    directory = args.directory
    manifest = json.loads((directory / "pilot_manifest.json").read_text())
    raw = directory / "raw.jsonl"
    design_path = directory / "design.json"
    check(manifest["run_status"] == "complete", "Pilot has not completed")
    check(manifest["raw_sha256"] == digest(raw), "Raw data hash differs")
    check(manifest["design_sha256"] == digest(design_path), "Design hash differs")
    check(manifest["runner_sha256"] == digest(directory / "run_pilot.py"), "Runner hash differs")
    design = json.loads(design_path.read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        args.snapshot or manifest["snapshot"], local_files_only=True
    )
    expected = expected_rows(design, manifest["framing_passes"])
    raw_rows = [json.loads(line) for line in raw.read_text().splitlines()]
    rows = {r["row_id"]: r for r in raw_rows}
    check(
        len(rows) == len(raw_rows) == len(expected) == manifest["written_rows"],
        "Record count differs",
    )
    check(rows.keys() == expected.keys(), "Run does not cover all frozen design cells")
    for row_id, row in rows.items():
        check(
            row_id == "/".join([*(row[f] for f in FACTORS), row["condition"]]),
            f"ID fields: {row_id}",
        )
        fields = ("prompt", "assistant_prefill", "target_start", "other_start", "other_label")
        check(
            tuple(row[f] for f in fields) == expected[row_id], f"Frozen content differs: {row_id}"
        )
        check_tokens(row, design, tokenizer)
    with (directory / "scored_cells.csv").open(newline="") as stream:
        scored = list(csv.DictReader(stream))
    check(len(scored) == len(rows), "Scoring CSV count differs")
    seen = set()
    for row in scored:
        row_id = "/".join([*(row[field] for field in FACTORS), row["condition"]])
        check(row_id not in seen, f"Scoring CSV repeats: {row_id}")
        seen.add(row_id)
        original = rows[row_id]
        check(row["generated"] == original["generated"], f"Scoring CSV changed raw text: {row_id}")
        outcome, has_body = independent_score(original)
        check(outcome == row["outcome"], f"Independent outcome differs: {row_id}")
        check(
            has_body == (row["reason"] == "matching_title_with_body"),
            f"Independent body score differs: {row_id}",
        )
    summaries = contrasts(rows)
    summary = json.loads((directory / "summary.json").read_text())
    result = {
        "n_rows": len(rows),
        "raw_sha256": manifest["raw_sha256"],
        "n_scored_rows_reproduced": len(scored),
        "conditions": summaries,
        "report_minus_choice": check_summary(summaries, summary),
        "framing_effect_mean": check_framing(rows, summary),
        "intervention": intervention(rows, manifest),
        "anxious_dose_by_branch": anxious_dose_by_branch(rows),
        "exploratory_invalid_choice_diagnostics": invalid_choice_diagnostics(rows),
        "exploratory_title_reassignment": exploratory_title_reassignment(rows),
    }
    reference = directory / "technical_direct_prefill" / "raw.jsonl"
    if reference.exists():
        result["technical_direct_overlap"] = direct_overlap(rows, reference)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
