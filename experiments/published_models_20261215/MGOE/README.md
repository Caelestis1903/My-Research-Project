# MGOE

Yao et al., *Macro Graph of Experts for Billion-Scale Multi-Task Recommendation*, KDD 2026. The implementation follows the public Taobao release at commit `5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28`. The source trace covers `data/taobao/data_process.py`, `code/model.py`, `code/utils.py`, `code/train.py`, and `code/parse.py`. [ACM paper](https://doi.org/10.1145/3770854.3783958) · [arXiv v5](https://arxiv.org/abs/2506.10520v5) · [Pinned source](https://github.com/RainmannnnN/MGOE/tree/5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28)

## Adaptation

Each domain has its own two-task model and its own Train-only graph. Three chronological cutoffs at 10%, 30%, and 60% of domain Train are moved past ties when needed. Train rows use the preceding snapshot. Validation and the authorized Test endpoint use the full-Train snapshot. Current-event identity comes from the original MovieLens rows or the reconstructed KuaiRand P3 source rows, verified against all 36 published CSV columns for each permitted role.

The two tasks contribute ranks 1 and 2 to the merged graph, with independent positive-label unions on repeated pairs. Weighted clustering retains the release's two-sided Gram-row objective, 20 slots per side and random state 1. The implicit sparse-matrix path reproduces the Gram-row distance and weighted centroid update while bounding Gram storage. Snapshot clusters share stable slots across the windows. History uses the first task's positive events and the last task's exposure events, preserving their original event multiplicity.

The macro experts use two hops in both directions. Per-task gates mix the two specialized and one shared macro expert. One fusion layer consumes the task-specific and shared MLP experts, followed by two Dice towers. The source attention axis and parameter registration were corrected to train Q/K/V and scale across neighbors. The last tower receives the first tower's probability through a registered trainable cascade coefficient. Output logits encode the source's multiplicative calibration with `sigmoid(10)` for task 0 and the sigmoid of last-task prefix frequency for task 1.

## Run

From `experiments/published_models_20261215/examples/`, use the isolated experiment environment. The independent entry fixes the model to MGOE.

```bash
/home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python ../MGOE/run.py \
  --dataset movielens --data /home_new/xzf/datasets/ml-1m/ml-1m.csv \
  --seed 2022 --device cuda:0 --output /absolute/path/to/results \
  --cache-dir /absolute/path/to/temporary-cache
```

For KuaiRand use `--dataset kuairand --data /home_new/xzf/datasets/kuairand/processed/kuai_rand.csv` and `--graph-source /home_new/xzf/datasets/kuairand/kaggle_raw/KuaiRand-Pure/KuaiRand-Pure/data`. The seed-2022 search uses Adam learning rates 0.005 and 0.001, in that order. Other seeds reuse the frozen rate from seed 2022. Batch size is 1024 and the maximum is 10 epochs. The three member states advance together for each validation point, with the earliest strict six-cell Macro AUC maximum selecting the state tuple. The minimum is four epochs and the patience is five validations.

## Costs and graph receipts

MGOE caches verified keys and immutable per-domain Train snapshots outside the repository. Receipts include source and row hashes, projection coverage, graph scope and boundaries, occupied clusters and their matching, positive edge counts, cache size, access and original build times, and process peak RSS. Count each distinct graph cache key once when reporting shared cost. Add the original alignment and graph build time for a from-scratch run, or divide that shared cost by five for amortized per-seed time. Add fit and evaluation costs across all three domain members.

Use `rows` as the denominator for each graph coverage count in its role and domain. `cold_user` and `cold_item` count absence from a row's queried snapshot, and `unknown_user` and `unknown_item` count absence from the full Train vocabulary. The history fields count rows with at least one eligible neighbor on the indicated side. `task1_positive_frequency` counts rows with a positive last-task calibration frequency.
