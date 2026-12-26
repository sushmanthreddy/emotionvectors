# Do Self-Reports, Choices, and Emotion Vectors Share Circuits?

[Week-one design](WEEK_ONE_DESIGN.md) · [Primary literature and public code](LITERATURE.md)

[One-page visual brief](visual_brief.pdf) · [Pilot results](RESULTS.md) · [Intervention diagram](diagram.svg) · [Paired effects graph](effects.svg) · [Independent review](REVIEW.md)

The local pilot measures sensitivity to one intervention. It removes the projection onto an independently fitted anxious direction at one layer and token. It measures the task named in a preference report and the task the model commits to and begins in a separate continuation. The design crosses task order, option label, wording, and answer prefix within each of eight held-out task pairs. Scoring treats the pair as the unit of analysis.

## Reproduce

Run local inference from the repository root following [RUN.md](RUN.md). The model run produces `raw.jsonl` and `pilot_manifest.json`. The earlier timing attempt is archived in [technical_direct_prefill](technical_direct_prefill/README.md).

Score the saved run and render the one-page brief with the following commands. These stages run on CPU and use the repository's shared plotting helpers.

```bash
source .venv/bin/activate
pilot_dir=results/preference_pilot
PYTHONPATH=src python "$pilot_dir/analyze.py" "$pilot_dir/raw.jsonl" \
  --design "$pilot_dir/design.json" --manifest "$pilot_dir/pilot_manifest.json" \
  --out "$pilot_dir" --draws 20000 --seed 20261226
PYTHONPATH=src python "$pilot_dir/render.py" \
  --effects "$pilot_dir/effects.csv" --summary "$pilot_dir/summary.json" \
  --copy "$pilot_dir/brief_copy.json" --out "$pilot_dir"
```

The scoring exports record per-continuation outcomes, per-pair contrasts for all three edits, manipulation checks, and framing sensitivities. [REVIEW.md](REVIEW.md) describes the independent check against the frozen design and raw outputs.
