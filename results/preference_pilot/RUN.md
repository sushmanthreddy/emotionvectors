# Run the local preference pilot

Run from the repository root. The inputs are the frozen [design](design.json), the [aligned RQ1 artifact](../rq1/artifacts/emotion_directions.aligned.v1.npz), and Hugging Face's Qwen2.5-14B-Instruct checkpoint at revision `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`. The eight pinned BF16 shard checksums are in [published_weights.json](published_weights.json), and the earlier independent load and hook measurements are in [base_hybrid_smoke.json](base_hybrid_smoke.json). The pilot manifest records a fresh test of cached decoding, the local split, and the ablation. Run with no other model on the L4. The runner also acquires a process lock to prevent concurrent pilot instances.

```bash
source .venv/bin/activate
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=32 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -u results/preference_pilot/run_pilot.py \
  --snapshot /home/admin/.cache/huggingface/hub/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8 \
  --design results/preference_pilot/design.json \
  --output results/preference_pilot --framing-passes 2 \
  > results/preference_pilot/pilot.log 2>&1
```

For an independent rerun, set `--output` and the log redirect to a fresh directory. With the same output directory and matching configuration, runner, and environment, the script skips the recorded row IDs. `--framing-passes 1` runs the first 512 rows with two framing combinations per pair. Use a fresh output path for that option. The two passes together fully cross wording and format within each pair as well as label and option order. The unit of analysis is the pair.

## Conditions and outputs

- Earlier RQ1 evidence supplies the raw aligned `anxious` direction, fitted separately from these newly authored task pairs. The [RQ1 report](../rq1/rq1_report.md) describes the story-based extraction. The pilot uses the exact base instruct checkpoint weights.
- A standardized assistant prefill is `Option:` for the colon format or `Option [` for the bracket format. Each variant has two canonically appended one-token labels. Output contains only freely decoded tokens after the prefill. The raw record gives both those token IDs and decoded text, plus whether the model emitted an EOS token. A choice needs to name an option and start the corresponding deliverable under its task-specific title. Choice has at most nine generated tokens, so this measures a beginning only.
- At the final prefill token of the output of zero-based block 32, remove the saved direction in float32 before rounding to BF16. The subsequent decoding uses the cached activations from that intervention and ordinary model operations. `baseline` is unmodified. The two random controls subtract perturbations matched to the anxious removal by pre-rounding L2 norm, in seeded unit directions orthogonal to anxious and each other. Code assigns `random_1` the negative subtraction coefficient and `random_2` the positive coefficient. Use `layer32.signed_axis_subtraction` and `layer32.l2_delta` as the authoritative observed values. Random controls use size-matched displacements along their assigned axes.
- `target_probability` is the softmax restricted to the two exact first-token labels. The `target_mass` and `other_mass` fields give their unconditional probabilities. Use the decoded choice continuation to verify an option commitment and the corresponding task start.
- `pilot_manifest.json` records versions, split, expected and observed counts, hashes, and preflight evidence. `pilot.log` records the model process output. `raw.jsonl` is one row per pair, order, target label, wording, format, branch, and condition. Feed it to `analyze.py` for scored rows and paired estimates.

## Runtime validation

The first direct-prefill batch used independent repeated model calls, producing 16 timing/compliance examples in 70.4 seconds. That run was stopped before a complete comparison and its outputs are archived under [technical_direct_prefill](technical_direct_prefill). The pilot starts a fresh run and caches the common task prompt and branch suffixes, leaving the final predictor token for the intervention forward. The preflight compares direct and reused prefills under both baseline and ablation on short prompts of different lengths. Consult `placement_and_hooks.shared_prefix_cache` in the pilot manifest for measured agreement.

The two runs share 16 rows from pair `p01`, with direct wording and the colon report format across both orders, both labels and all four arms. The saved input IDs and full greedy report continuations agree for all 16 matched IDs. The largest absolute difference is 1.0 for an individual label logit, 0.5 for the A/B logit margin, and 3.44 percentage points for both the conditional target probability and its arm-minus-baseline difference. The matched trial covers one report format on one pair. Effects of a few percentage points on soft label probabilities are sensitive to numerical differences of this size.

The production process began with CPUs 0–63 available. While the first batch was running, `numastat -p 1463346` showed 23,092 of 29,105 MB resident on NUMA node 1. At 08:41:31 UTC, `taskset -apc 32-63 1463346` bound all process threads to that node's 32 CPUs. The model kept its existing weights, 32 PyTorch CPU threads and 44/4 CPU/CUDA split. The first batch spanned the affinity change and took 145.1 seconds. The next batch took 45.5 seconds. To use this affinity from startup on the same VM, add `taskset -c 32-63` before `python` in the command above.

### Production resume

The original production command received SIGTERM after 192 complete rows. The pre-resume metadata is in [initial_192_manifest.json](production_segments/initial_192_manifest.json), and the first 192 JSONL records as written had SHA-256 `5ec8f800e0c419dee359d77cd07610504a40aee8b93ab5d40e2394e104e39696`. The resume uses the same runner, model, prompts, and output directory. Start the command above under a detached session with `setsid --fork` and `taskset -c 32-63` on this host, and use `>>` to append to the log. In a resumed run, the final manifest measures runtime and memory for the final process. The full run includes earlier batches recorded in the appended log.

The resumed model ran as PID 1465493 in its own session, with `/dev/null` as stdin and `pilot.log` as stdout. The `BlockingIOError` in the appended log came from a second launch attempt rejected by the advisory lock before model load. The lock owner retained the GPU and continued the resume.

The final [manifest](pilot_manifest.json) and [raw data](raw.jsonl) contain all 1,024 continuations, with 512 per branch and 256 per arm. The raw SHA-256 is `ba9def2976b283b798d1aa7e577d720793a9894dda91e2d18197402937e6d638`. The initial 192 rows retain their original byte hash. The resumed process finished in 1,279.45 seconds and peaked at 2.136 GiB GPU allocation, 2.188 GiB GPU reservation, and 28.601 GiB process RSS. The model released the L4 on exit.

The appended log includes a `BlockingIOError` from a competing resume command that exited at the exclusive process lock. The active resume kept the lock and reported 832 remaining rows after passing preflight. `production_segments/initial_192.log` preserves the preceding process's output.
