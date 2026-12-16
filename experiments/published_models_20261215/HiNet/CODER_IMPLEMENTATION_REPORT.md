# CODER IMPLEMENTATION REPORT · HiNet · EXP088

## Implementation

The [approved design](DESIGN.md) is implemented under the `HiNet (source adaptation with CGC axis correction)` label. The adapter exports `ROUTING = "mdmt"`, `CONFIG` and `build_model`. A single model serves all three domains and both tasks. [Adapter](./__init__.py) · [Fixed configuration](config.json) · [Model](model.py)

- The encoder follows the audited feature order with 32-wide categorical embeddings and float32 dense inputs. Category zero is trainable. SAN uses a separate 64-wide embedding of `batch.domain`. Input normalization uses mean zero and variance one throughout, with trainable affine parameters.
- Four independent SEI blocks each use five gated ReLU sub-experts and 0.5 training dropout after both hidden activations. SAN normalizes across all three domain scores before zeroing the active-domain contribution. The CGC input concatenates transfer, current-domain and shared SEI outputs in that order.
- Each head mixes its two private experts and two global shared candidates in that order. Shared expert values are computed once for the batch. The CGC softmax runs over the four experts. In the pinned release the scores have shape `[B,4,1]`, so softmax over the last dimension gives four unit weights and zero gradient through the gate. Six towers produce logits in domain-major order. The forward path gathers the two logits for the observed domain, using feature inputs alone. [Pinned CGC implementation](https://github.com/mrchor/HiNet/blob/17f07286e10dc2432f21278c66abf3dc2321affe/src/HiNet.py#L113-L175)
- The training scalar sums the two batch-mean BCEs with unit head and positive weights. The six logged cell contributions use the full batch size as denominator. Frozen configuration sets Adam at the two approved rates, batch size 4096, sequential batches with the tail, and the shared 20/4/3 epoch budget. PyTorch applies epsilon after second-moment bias correction. TensorFlow 1.x uses epsilon-hat. Model metadata records the initialization, source conventions, axis correction, and zero pretraining and refresh stages.

The upstream source is Zhou et al., *HiNet: Novel Multi-Scenario & Multi-Task Learning with Hierarchical Information Extraction* (2023). `config.json` records commit `17f07286e10dc2432f21278c66abf3dc2321affe` and the four consulted release files. The bundled MIT notice matches the pinned upstream file byte for byte. [Paper](https://arxiv.org/abs/2303.06095) · [Pinned tree](https://github.com/mrchor/HiNet/tree/17f07286e10dc2432f21278c66abf3dc2321affe) · [MIT notice](LICENSE)

## CLI and integration

[`run.py`](run.py) invokes the frozen `runner.main` with HiNet as its sole temporary model choice. It restores the original choices on normal return and parser exit. The entry uses the shared seed parser, strict validation selector, configuration and selection seals, and Test endpoint. With the standard raw directory, results use `raw/HiNet/<dataset>/seed_<seed>.json` and the shared per-attempt receipt names. The separate recovery CLI retains the four priority choices.

Run the configuration command from `experiments/published_models_20261215/examples/`.

```sh
/home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python -B ../HiNet/run.py --print-config
```

The reviewed configuration path is `../HiNet/config.json` from that directory. A formal invocation also supplies the approved `--dataset`, absolute `--data`, `--seed`, `--device` and `--output`. The shared fit record contains the selected and last validation metrics, which provide the inputs for their metric gaps.

## Engineering checks

Seven CPU fixture tests passed with the isolated EXP088 interpreter and one OpenMP and MKL thread.

- MovieLens and KuaiRand field layouts, input order and normalization, initialization, OOV use, and label-free singleton inference.
- Independent fixed-parameter references for SEI, SAN, CGC, tower logits, observed-cell objective and parameter gradients. The high diagonal SAN score distinguished post-softmax masking from exclusion before normalization. A controlled CGC fixture verified the unit weights and zero gate gradient at the release axis, and the normalized weights, output sensitivity and nonzero gate gradient at the implemented axis.
- Current-row gradient routing, seeded SEI dropout, deterministic evaluation, finite Adam updates, full `4096 + 1` sequential batch coverage, and accounting for both observed labels per row.
- Earliest strict selection on a tie and selected logit restoration in RAM. Two replays from the same `Member.snapshot` matched the uninterrupted next update in objective, model state, optimizer state, RNG state and step counter.
- The real example-directory configuration command, restoration of the model choices after parser exit, shared argument parsing and output naming against a stubbed seed function, and inclusion of the approved files in the HiNet source receipt. The 49 checked priority-model `SOURCE.json` receipts matched their current hashes.

All new Python files passed AST parsing. [Fixture tests](test_hinet.py)

## Review handoff

Implementation and CPU fixture checks are complete. Independent review and authorized benchmark execution remain pending. Engineering checks used synthetic fixtures and configuration and source receipts, with model states kept in RAM.
