# TA-OPD: Teachability-Aware On-Policy Distillation

This repository is the official code release for the paper **"Not All
Disagreement Is Learnable: Token Teachability in On-Policy Distillation"**.
It contains the implementation of Teachability-Aware OPD (TA-OPD), a
token-selection extension for sampled-token on-policy distillation. TA-OPD
keeps the original OPD rollout and teacher-scoring pipeline, but applies a
hard target-token mask so that the direct KL supervision is concentrated on
tokens whose teacher correction is both large and locally reachable by the
student.

> **Built on Megatron-LM and slime.** TA-OPD is implemented as a lightweight
> modification on top of [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
> and [THUDM/slime](https://github.com/THUDM/slime). We thank the Megatron-LM
> and slime teams for releasing these training and RL infrastructure projects.

## What is included

- `slime_ta_opd/`: the full anonymized slime checkout used for the TA-OPD
  experiments. This is the recommended entry point for running the released
  training and diagnostic scripts without reconstructing local slime changes.
- `ta_opd/slime_patch/`: a compact patch view of the core TA-OPD rollout files
  that implement top-k support logging, teachability scores, and OPD budget
  masks.
- `scripts/train/`: launch wrappers for full OPD, TA-OPD, entropy-only,
  TIP-style, and mixed selectors.
- `scripts/diagnostics/`: fixed-context diagnostic drivers used to measure
  token-level learning gain.
- `scripts/eval/`: lightweight downstream evaluation wrappers.
- `tools/`: token-bank merging, fixed-context scoring, regression analysis,
  within-Q3 analysis, support robustness, and checkpoint conversion utilities.
- `examples/on_policy_distillation/`: slime-style OPD example scripts.

All cluster-specific paths from the original experiments have been replaced by
placeholder defaults such as `/path/to/slime-main`, `/path/to/models`, and
`/path/to/outputs`.  Override them with environment variables before running.

## Method aliases

| Paper name | Script alias | Budget mask |
|---|---|---|
| Full OPD | `pure_opd` | `full` |
| TA-OPD | `teachability` | `dlearn_high` |
| TA-OPD + Entropy | `teachability_entropy` | `ca_softor` |
| Entropy-only | `entropy` | `entropy` |
| TIP-style | `tip` | `tip` |
| High divergence | `divergence` | `divergence` |
| Random | `random` | `random` |

The current implementation is supervision-token efficient: unselected response
tokens remain in the sequence context, but their direct OPD loss contribution is
masked out.  It should not be described as sparse attention or compute pruning.

## Running the released slime tree

For the exact code tree used in our experiments, start from the bundled slime
checkout:

```bash
cd slime_ta_opd
export SLIME_DIR=$PWD
export OUTPUT_ROOT=/path/to/outputs/slime_opd
export METHOD_LIST="pure_opd:1.0:10 teachability:0.10:20 entropy:0.10:30 teachability_entropy:0.10:40 tip:0.10:50"
export OPD_TOPK_METRICS_K=16
bash run_teachability_opd_method_suite_20260515.sh
```

The key TA-OPD implementation files inside `slime_ta_opd/` are
`slime/utils/arguments.py`, `slime/ray/rollout.py`,
`slime/rollout/sglang_rollout.py`, `slime/rollout/on_policy_distillation.py`,
and `slime/rollout/tip_compat.py`.

## Minimal patch integration with another slime checkout

If you prefer to patch an existing slime checkout manually, copy the compact
patch files:

```bash
cp ta_opd/slime_patch/slime/rollout/tip_compat.py /path/to/slime-main/slime/rollout/tip_compat.py
cp ta_opd/slime_patch/slime/rollout/on_policy_distillation.py /path/to/slime-main/slime/rollout/on_policy_distillation.py
```

Then launch a method suite with the wrappers in `scripts/train/`, or use the
full-tree scripts under `slime_ta_opd/`. See `docs/method_entrypoints.md`,
`docs/experiment_workflows.md`, and `slime_ta_opd/TA_OPD_README.md` for the
main training and diagnostic workflows.
