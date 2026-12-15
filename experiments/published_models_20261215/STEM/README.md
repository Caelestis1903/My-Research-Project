# STEM-Net

STEM-Net trains two tasks jointly in each of three independent domain members.
Each project field has a learned task 0, task 1, and shared embedding slice. The
task gate reads opposite-task expert outputs through stop-gradient, while the
opposite expert's gate coefficient remains trainable. The shared gate is
retained, and the single layer's two task outputs feed the towers.

The October task adapter supplies the layer structure and schema embedding
approach. This port uses the EXP068 feature schema, natural domain routes,
float logits and binary objectives. It uses the release's embedding and linear
initialization, the released batch size, and the approved validation search and
stopping schedule. See [source and configuration](config.json) and
[shared design](../DESIGN.md).

From the shared examples directory, invoke the model-specific entry point with
an absolute output path and the project Python environment.

```sh
python ../STEM/run.py --dataset movielens --data /home_new/xzf/datasets/ml-1m/ml-1m.csv --seed 2022 --device cuda:0 --config ../STEM/config.json --output /absolute/results
```

After seed 2022 writes the configuration freeze, invoke the same entry point
with seeds 2023–2026 using the same output directory.
