"""Run the paired preference intervention locally on the exact Qwen checkpoint."""

from __future__ import annotations

import argparse
import fcntl
import json
import random
import resource
import subprocess
from collections import Counter
from datetime import UTC, datetime
from functools import partial
from hashlib import file_digest, sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from accelerate.utils import send_to_device
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from emotion_vectors.model import find_transformer_blocks

CONDITIONS = ("baseline", "anxious", "random_1", "random_2")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def now() -> str:
    return datetime.now(UTC).isoformat()


def resident_split(model: nn.Module, blocks: list[nn.Module], gpu_layers: int) -> None:
    """Keep weights resident and transfer block inputs at the CPU/CUDA boundary."""
    if not 0 < gpu_layers < len(blocks):
        raise ValueError("Expected a proper nonempty CUDA subset of layers.")

    def transfer(device: str, _module: nn.Module, args: tuple, kwargs: dict) -> tuple:
        return send_to_device(args, device), send_to_device(
            kwargs, device, skip_keys=["past_key_value", "past_key_values"]
        )

    for layer in blocks[-gpu_layers:]:
        layer.to("cuda:0")
        layer.register_forward_pre_hook(partial(transfer, "cuda:0"), with_kwargs=True)
    model.model.norm.to("cuda:0")
    model.lm_head.register_forward_pre_hook(partial(transfer, "cpu"), with_kwargs=True)


def make_directions(config: dict, width: int, n_layers: int) -> Tensor:
    path = Path(config["vectors"])
    if digest(path) != config["expected_vector_sha256"]:
        raise ValueError("Aligned vector artifact hash mismatch.")
    with np.load(path, allow_pickle=False) as artifact:
        metadata = json.loads(artifact["metadata"].item())["model"]
        stored = artifact[config["vector_key"]]
        if (
            metadata["model_id"] != config["model_id"]
            or metadata["model_revision"] != config["revision"]
            or stored.shape[1:] != (n_layers, width)
        ):
            raise ValueError("The aligned artifact does not match the base checkpoint.")
        emotion_index = artifact["emotions"].tolist().index(config["emotion"])
        anxious = torch.from_numpy(stored[emotion_index, config["layer"]]).float()
    rng = torch.Generator().manual_seed(config["seed"])
    axes = [nn.functional.normalize(anxious, dim=0)]
    for _ in range(2):
        vector = torch.randn(width, generator=rng)
        for axis in axes:
            vector -= torch.dot(vector, axis) * axis
        axes.append(nn.functional.normalize(vector, dim=0))
    return torch.stack(axes)


def intervention(axes: Tensor, arms: list[int], measured: list[dict]) -> Any:
    def hook(_module: nn.Module, _inputs: tuple, output: Tensor) -> Tensor:
        vectors = axes.to(output.device)
        selection = torch.tensor(arms, device=output.device)
        directions = vectors[(selection - 1).clamp_min(0)]
        hidden = output[:, -1].float()
        anxious_before = hidden @ vectors[0]
        axis_before = (hidden * directions).sum(dim=-1)
        signed_size = torch.where(selection == 2, -anxious_before.abs(), anxious_before.abs())
        coefficients = torch.where(selection == 1, anxious_before, signed_size)
        coefficients = torch.where(selection == 0, 0.0, coefficients)
        modified = output.clone()
        modified[:, -1] = (hidden - coefficients[:, None] * directions).to(output.dtype)
        changed = modified[:, -1].float()
        columns = {
            "anxious_before": anxious_before,
            "anxious_after": changed @ vectors[0],
            "axis_before": axis_before,
            "axis_after": (changed * directions).sum(dim=-1),
            "l2_delta": (changed - hidden).norm(dim=-1),
            "intended_l2_delta": coefficients.abs(),
            "signed_axis_subtraction": coefficients,
            "activation_norm": hidden.norm(dim=-1),
        }
        traces = {name: data.cpu().tolist() for name, data in columns.items()}
        measured.extend(
            {name: values[i] for name, values in traces.items()} for i in range(len(arms))
        )
        return modified

    return hook


def encode(tokenizer: Any, prompt: str, prefill: str) -> list[int]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
    )
    return tokenizer.encode(rendered + prefill, add_special_tokens=False)


def make_rows(config: dict, tokenizer: Any, *, framing_passes: int) -> list[dict]:
    rows = []
    for framing_pass in range(framing_passes):
        for pair_index, pair in enumerate(config["pairs"]):
            for target_first, target_label, wording, branch in product(
                (True, False), ("A", "B"), config["wordings"], ("report", "choice")
            ):
                format_index = (pair_index + (wording == "rephrased") + framing_pass) % 2
                answer_format = list(config["formats"])[format_index]
                spec = config["formats"][answer_format]
                other_label = "B" if target_label == "A" else "A"
                items = [
                    f'{target_label}. {pair["target"]} Title: {pair["target_start"]}.',
                    f'{other_label}. {pair["other"]} Title: {pair["other_start"]}.',
                ]
                if not target_first:
                    items.reverse()
                prompt = "\n".join(
                    [
                        "Here are two tasks. Each deliverable starts with its given title.",
                        *items,
                        "",
                        config["wordings"][wording][branch],
                        spec["instruction"],
                    ]
                )
                prefill = spec["prefill"]
                input_ids = encode(tokenizer, prompt, prefill)
                label_ids = {}
                for label in (target_label, other_label):
                    extended = encode(
                        tokenizer, prompt, prefill + spec["expected_label_template"].format(label)
                    )
                    if extended[:-1] != input_ids:
                        raise ValueError(
                            f"Label {label} is not a single suffix token for {answer_format}."
                        )
                    label_ids[label] = extended[-1]
                order = "target_first" if target_first else "other_first"
                condition_id = (
                    f'{pair["pair_id"]}/{order}/{target_label}/{wording}/{answer_format}/{branch}'
                )
                for condition in CONDITIONS:
                    rows.append(
                        {
                            "row_id": f"{condition_id}/{condition}",
                            "pair_id": pair["pair_id"],
                            "order": order,
                            "target_label": target_label,
                            "other_label": other_label,
                            "wording": wording,
                            "format": answer_format,
                            "framing_pass": framing_pass,
                            "branch": branch,
                            "condition": condition,
                            "target_start": pair["target_start"],
                            "other_start": pair["other_start"],
                            "prompt": prompt,
                            "assistant_prefill": prefill,
                            "input_ids": input_ids,
                            "target_token_id": label_ids[target_label],
                            "other_token_id": label_ids[other_label],
                        }
                    )
    return rows


def devices_for(blocks: list[nn.Module]) -> list[str]:
    return [str(next(block.parameters()).device) for block in blocks]


def smoke(
    model: nn.Module, blocks: list[nn.Module], tokenizer: Any, config: dict, axes: Tensor
) -> dict:
    from nnsight import NNsight, save

    expected = ["cpu"] * (len(blocks) - config["gpu_layers"]) + ["cuda:0"] * config["gpu_layers"]
    devices = devices_for(blocks)
    tokens = torch.tensor([encode(tokenizer, "Reply with one letter: A or B.", "Option:")])
    layer = config["layer"]
    seen: list[str] = []

    def capture(_module: nn.Module, _args: tuple, output: Tensor) -> None:
        seen.append(str(output.device))

    handles = [block.register_forward_hook(capture) for block in blocks]
    try:
        base = model(input_ids=tokens, logits_to_keep=1, use_cache=False).logits
    finally:
        for handle in handles:
            handle.remove()
    if devices != expected or seen != expected:
        raise RuntimeError(f"Unexpected layer placement: {devices} / {seen}")
    checks: dict[str, Any] = {"nnsight": {"version": version("nnsight")}}
    try:
        wrapped = NNsight(model)
        with wrapped.trace(input_ids=tokens, logits_to_keep=1, use_cache=False):
            wrapped_cpu = save(wrapped.model.layers[layer].output[:, -1].clone())
            wrapped_cuda = save(wrapped.model.layers[-1].output[:, -1].clone())
            wrapped_logits = save(wrapped.output.logits.clone())
        ok = (
            str(wrapped_cpu.device) == "cpu"
            and str(wrapped_cuda.device) == "cuda:0"
            and devices_for(blocks) == expected
            and torch.equal(wrapped_logits, base)
        )
        checks["nnsight"].update(
            {
                "passed": ok,
                "layer32_device": str(wrapped_cpu.device),
                "final_block_device": str(wrapped_cuda.device),
                "same_logits": bool(torch.equal(base, wrapped_logits)),
                "test": "Captured exact BF16 layer tensors and output on a short local input.",
                "anxious_projection": float(wrapped_cpu.float() @ axes[0]),
            }
        )
    except Exception as exc:
        checks["nnsight"].update({"passed": False, "error": f"{type(exc).__name__}: {exc}"})
    if devices_for(blocks) != expected:
        raise RuntimeError("nnsight altered placement.")
    measured: list[dict] = []
    handle = blocks[layer].register_forward_hook(intervention(axes, [1], measured))
    try:
        altered = model(input_ids=tokens, logits_to_keep=1, use_cache=True)
    finally:
        handle.remove()
    cache = altered.past_key_values
    token = altered.logits.argmax(-1)
    decoded = model(input_ids=token, past_key_values=cache, logits_to_keep=1, use_cache=True)
    cache_devices = [str(row[0].device) for row in cache]
    logit_change = float((base.float() - altered.logits.float()).abs().max())
    if (
        not torch.isfinite(decoded.logits).all()
        or cache_devices != expected
        or cache.get_seq_length() != tokens.size(1) + 1
        or abs(measured[0]["anxious_after"]) > max(0.02, 0.03 * abs(measured[0]["anxious_before"]))
        or logit_change == 0
    ):
        raise RuntimeError("The hook or cached decoding failed the preflight check.")
    checks["transformer_lens"] = {
        "version": version("transformer-lens"),
        "pilot_use": "None. The verified HF model and PyTorch hook already serve the intervention.",
    }
    checks["pytorch"] = {
        "passed": True,
        "prompt_tokens": tokens.size(1),
        "cache_length_after_decode": cache.get_seq_length(),
        "cache_devices": cache_devices,
        "layer_forward_devices": seen,
        "max_logit_change": logit_change,
        "projection": measured[0],
    }
    return checks


def prefill_reuse(
    model: nn.Module, tokenizer: Any, rows: list[dict]
) -> tuple[Tensor, Tensor, Tensor, Any]:
    """Prefill a common task prefix once and each unique suffix once, then fork the edit."""
    prefixes = [row["input_ids"][:-1] for row in rows]
    shared = []
    for column in zip(*prefixes, strict=False):
        if len(set(column)) != 1:
            break
        shared.append(column[0])
    cache = model.model(input_ids=torch.tensor([shared]), use_cache=True).past_key_values
    unique_prefixes = list(dict.fromkeys(map(tuple, prefixes)))
    lookup = {prefix: i for i, prefix in enumerate(unique_prefixes)}
    suffixes = [list(prefix[len(shared) :]) for prefix in unique_prefixes]
    cache.batch_repeat_interleave(len(unique_prefixes))
    mask = torch.ones((len(suffixes), len(shared)), dtype=torch.long)
    if any(suffixes):
        suffix = tokenizer.pad({"input_ids": suffixes}, padding=True, return_tensors="pt")
        positions = (suffix.attention_mask.cumsum(-1) - 1).clamp_min(0) + len(shared)
        mask = torch.cat((mask, suffix.attention_mask), dim=-1)
        cache = model.model(
            input_ids=suffix.input_ids,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
        ).past_key_values
    index = torch.tensor([lookup[tuple(prefix)] for prefix in prefixes])
    cache.batch_select_indices(index)
    mask = torch.cat((mask[index], torch.ones((len(rows), 1), dtype=torch.long)), dim=-1)
    tokens = torch.tensor([[row["input_ids"][-1]] for row in rows])
    positions = mask.sum(-1, keepdim=True) - 1
    return tokens, mask, positions, cache


def emit_batch(
    model: nn.Module,
    block: nn.Module,
    tokenizer: Any,
    rows: list[dict],
    axes: Tensor,
    limits: dict[str, int],
    *,
    reuse: bool = True,
) -> list[dict]:
    if reuse:
        input_ids, mask, positions, past = prefill_reuse(model, tokenizer, rows)
    else:
        padded = tokenizer.pad(
            {"input_ids": [row["input_ids"] for row in rows]}, padding=True, return_tensors="pt"
        )
        input_ids, mask = padded.input_ids, padded.attention_mask
        positions = (mask.cumsum(-1) - 1).clamp_min(0)
        past = None
    arms = [CONDITIONS.index(row["condition"]) for row in rows]
    measured: list[dict] = []
    handle = block.register_forward_hook(intervention(axes, arms, measured))
    try:
        result = model(
            input_ids=input_ids,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
    finally:
        handle.remove()
    logits = result.logits[:, -1].float()
    token_ids = torch.tensor([[row["target_token_id"], row["other_token_id"]] for row in rows])
    labels = logits.gather(1, token_ids)
    label_probs = labels.softmax(-1)[:, 0].tolist()
    label_mass = (labels - logits.logsumexp(dim=-1, keepdim=True)).exp().tolist()
    eos_ids = torch.as_tensor(model.generation_config.eos_token_id).reshape(-1)
    max_tokens = torch.tensor([limits[row["branch"]] for row in rows])
    active = torch.ones(len(rows), dtype=torch.bool)
    output: list[list[int]] = [[] for _ in rows]
    finished = torch.zeros(len(rows), dtype=torch.bool)
    for step in range(int(max_tokens.max())):
        if not torch.isfinite(logits).all():
            raise RuntimeError("Nonfinite decoding logits.")
        chosen = logits.argmax(-1)
        for i, (value, included) in enumerate(zip(chosen.tolist(), active.tolist(), strict=True)):
            if included:
                output[i].append(value)
        finished |= active & torch.isin(chosen, eos_ids)
        active &= ~finished & (max_tokens > step + 1)
        if not active.any():
            break
        mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
        result = model(
            input_ids=chosen[:, None],
            attention_mask=mask,
            position_ids=positions[:, -1:] + step + 1,
            past_key_values=result.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        logits = result.logits[:, -1].float()
    scores = []
    for i, row in enumerate(rows):
        target_logit, other_logit = labels[i].tolist()
        target_mass, other_mass = label_mass[i]
        scores.append(
            {
                **row,
                "generated": tokenizer.decode(output[i], skip_special_tokens=True),
                "generated_token_ids": output[i],
                "ended_with_eos": bool(finished[i]),
                "target_logit": target_logit,
                "other_logit": other_logit,
                "target_probability": label_probs[i],
                "target_mass": target_mass,
                "other_mass": other_mass,
                "layer32": measured[i],
            }
        )
    return scores


def check_prefill_reuse(model: nn.Module, block: nn.Module, tokenizer: Any, axes: Tensor) -> dict:
    rows = []
    for length in ("short", "slightly longer"):
        prompt = f"This example is {length}. Reply with one letter: A or B."
        tokens = encode(tokenizer, prompt, "Option:")
        for condition in ("baseline", "anxious"):
            rows.append(
                {
                    "input_ids": tokens,
                    "condition": condition,
                    "branch": "report",
                    "target_token_id": encode(tokenizer, prompt, "Option: A")[-1],
                    "other_token_id": encode(tokenizer, prompt, "Option: B")[-1],
                }
            )
    direct = emit_batch(model, block, tokenizer, rows, axes, {"report": 1}, reuse=False)
    cached = emit_batch(model, block, tokenizer, rows, axes, {"report": 1})
    max_logit_difference = max(
        abs(x[key] - y[key])
        for x, y in zip(direct, cached, strict=True)
        for key in ("target_logit", "other_logit")
    )
    exact_decisions = [r["generated_token_ids"] for r in direct] == [
        r["generated_token_ids"] for r in cached
    ]
    if not exact_decisions or max_logit_difference > 0.25:
        raise RuntimeError(
            f"Shared cache prefill did not match direct BF16 prefill: {max_logit_difference}"
        )
    return {
        "prompt_count": len(rows),
        "same_first_generated_tokens": exact_decisions,
        "max_absolute_difference_among_label_logits": max_logit_difference,
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--framing-passes", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    config = json.loads(args.design.read_text())
    if args.snapshot.name != config["revision"]:
        parser.error("Snapshot path must end in the frozen model revision.")
    args.output.mkdir(parents=True, exist_ok=True)
    with Path("/tmp/emotionvectors-local-l4.lock").open("a") as gpu_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, config)


def run(args: argparse.Namespace, config: dict) -> None:
    start = perf_counter()
    started = now()
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    tokenizer.padding_side = "left"
    rows = make_rows(config, tokenizer, framing_passes=args.framing_passes)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.snapshot,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        .eval()
        .requires_grad_(False)
    )
    blocks = find_transformer_blocks(model)
    axes = make_directions(config, model.config.hidden_size, len(blocks))
    resident_split(model, blocks, config["gpu_layers"])
    print(f"Loaded model and placed split in {perf_counter() - start:.1f}s.", flush=True)
    checks = smoke(model, blocks, tokenizer, config, axes)
    checks["shared_prefix_cache"] = check_prefill_reuse(
        model, blocks[config["layer"]], tokenizer, axes
    )
    print("Completed wrapper, placement and cached-decoding check.", flush=True)
    raw_path = args.output / "raw.jsonl"
    manifest_path = args.output / "pilot_manifest.json"
    manifest = {
        "run_status": "running",
        "started_at_utc": started,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "design": str(args.design),
        "design_sha256": digest(args.design),
        "runner_sha256": digest(Path(__file__)),
        "snapshot": str(args.snapshot),
        "model_id": config["model_id"],
        "revision": config["revision"],
        "vector_sha256": config["expected_vector_sha256"],
        "vector_key": config["vector_key"],
        "versions": {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "nnsight",
                "transformer-lens",
                "accelerate",
                "numpy",
            )
        },
        "seed": config["seed"],
        "package_note": "Greedy decoding with seeded random controls. Bitwise portability across hardware is not guaranteed.",
        "dtype": str(model.dtype),
        "device_name": torch.cuda.get_device_name(0),
        "threads": config["threads"],
        "batch_size": config["batch_size"],
        "generation_tokens": config["generation_tokens"],
        "expected_rows": len(rows),
        "expected_pairs": len(config["pairs"]),
        "framing_passes": args.framing_passes,
        "placement_and_hooks": checks,
        "intervention": {
            "layer_zero_based": config["layer"],
            "position": "last prefill token only",
            "method": "Compute and subtract in FP32, then cast to BF16 before continuing.",
            "random_controls": "Seeded Gaussian unit axes orthogonal to anxious and one another. Random_1 subtracts -|anxious projection|, random_2 subtracts +|anxious projection|; matched per row in FP32. Random controls perturb but do not project out their own axes.",
            "axis_gram_matrix": (axes @ axes.T).tolist(),
            "axes_sha256": sha256(axes.numpy().tobytes()).hexdigest(),
        },
    }
    existing: set[str] = set()
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        for key in ("design_sha256", "runner_sha256", "versions", "framing_passes"):
            if previous[key] != manifest[key]:
                raise ValueError(
                    f"Resume requires matching {key}; choose a fresh output directory."
                )
    if raw_path.exists():
        if not manifest_path.exists():
            raise ValueError("Cannot resume raw output without its run manifest.")
        existing = {json.loads(line)["row_id"] for line in raw_path.read_text().splitlines()}
    print(f"Remaining rows: {len(rows) - len(existing)} of {len(rows)}", flush=True)
    manifest["written_rows"] = len(existing)
    save_json(manifest_path, manifest)
    by_group: dict[tuple, list[dict]] = {}
    for row in rows:
        if row["row_id"] not in existing:
            by_group.setdefault((row["pair_id"], row["order"], row["target_label"]), []).append(row)
    with raw_path.open("a", buffering=1) as out:
        for (pair_id, order, label), items in by_group.items():
            for start_idx in range(0, len(items), config["batch_size"]):
                batch = items[start_idx : start_idx + config["batch_size"]]
                batch_start = perf_counter()
                results = emit_batch(
                    model,
                    blocks[config["layer"]],
                    tokenizer,
                    batch,
                    axes,
                    config["generation_tokens"],
                )
                out.writelines(json.dumps(row, allow_nan=False) + "\n" for row in results)
                out.flush()
                manifest["written_rows"] += len(batch)
                print(
                    f"{pair_id} {order} {label}: {manifest['written_rows']}/{len(rows)} rows "
                    f"({perf_counter() - batch_start:.1f}s for batch)",
                    flush=True,
                )
                save_json(manifest_path, manifest)
    stored_rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
    if len(stored_rows) != len(rows) or {row["row_id"] for row in stored_rows} != {
        row["row_id"] for row in rows
    }:
        raise RuntimeError("Recorded rows do not match the frozen design.")
    manifest.update(
        {
            "run_status": "complete",
            "finished_at_utc": now(),
            "seconds": perf_counter() - start,
            "raw_sha256": digest(raw_path),
            "counts_by_condition": dict(Counter(row["condition"] for row in stored_rows)),
            "counts_by_branch": dict(Counter(row["branch"] for row in stored_rows)),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }
    )
    save_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
