# Running the published baselines

Run from this directory with the isolated experiment Python environment. The
same commands work with `STEM`, `MPT-Rec`, `MMFI`, or `MGOE` as the model
name. Export the approved configuration before dispatch.

```sh
python -B train.py --model STEM --print-config > /absolute/results/stem-config.json
python -B train.py --model STEM --dataset movielens --data /home_new/xzf/datasets/ml-1m/ml-1m.csv --config /absolute/results/stem-config.json --seed 2022 --device cuda:0 --output /absolute/results
```

KuaiRand uses `--dataset kuairand --data /home_new/xzf/datasets/kuairand/processed/kuai_rand.csv`.
MGOE accepts `--graph-source` for an alternate absolute raw KuaiRand source
directory. Keep the same output directory across seeds. After seed 2022 writes
`CONFIGURATION_FROZEN.json`, each of seeds 2023–2026 runs independently with the
frozen initial learning rate. Devices and CPU thread counts may vary.

Each model and dataset writes one result JSON per successful seed and one
attempt directory per invocation. The attempt directory contains the command,
source and population receipts, validation history, selection seal, and Test
access receipt. The external cache holds audited data arrays and any reusable
graph inputs. Model and optimizer snapshots stay in RAM.
