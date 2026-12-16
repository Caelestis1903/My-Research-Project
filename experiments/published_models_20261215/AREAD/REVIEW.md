# REVIEW REPORT · AREAD · EXP088

## Verdict

**PASS.** AREAD implements the approved three-domain, single-task adaptation on both frozen datasets. It is ready for supervised CUDA calibration and formal runs under the experiment's scheduling and selected-Test gates.

## Requirement verification

| Requirement | Evidence |
| --- | --- |
| Source and MDR routing | The seven author file digests, Apache-2.0 license and reviewed paper digest matched the pinned release. The local builder requires three domains and one output. The common runner builds independent task members with seeds `seed` and `seed + 100000`. [Source receipt](upstream_source.json) · [Model builder](__init__.py) |
| Predictor, objectives and gradients | The fixed-tensor reference matched the four-expert MMoE, group embedding, masked gate normalization, DCN, shared linear term and mean of the terminal probabilities. Fixtures used nonconsecutive terminal IDs, both schemas, OOVs, a singleton and batches with absent domains. Branchwise BCE plus explicit L2 was verified for fit and adaptation. BCE on averaged probabilities plus explicit L2 was verified for warm-up and candidate scoring. The supervised gradient and finite Adam update checks passed. The label-free path scatters rows back in order and preserves sigmoid endpoints. [Predictor](model.py#L199) · [Reference fixtures](test_aread.py#L76) |
| HEMP proposals and pruning | The interlevel masks close over complete paths and retain absolute expert IDs. Gate-guided quantiles, Bernoulli fallback, annealing, incumbent union, OR/XOR perturbation, unit gates, first-minimum selection and empty-path retention agreed with the design. The initial event ran all 27 candidates per member, with five adaptation steps and prunes followed by five natural-Train scoring batches per candidate. [Mask closure](model.py#L18) · [Search](training.py#L147) · [Initial-search fixture](test_aread.py#L330) |
| Stage order, state rewind and continuation | Warm-up made 100 natural updates before the first search. Each candidate began at the same parameters and BatchNorm buffers and changed model parameters under its own Adam. The refresh restored the presearch state, preserved the outer Adam moments and installed all three winning masks together. The formal schedule refreshes before masked batches 1, 2000, 4000 and onward, with masked batches 1900–1999 furnishing the first recurring window. An independent two-route fixture crossed an epoch boundary and covered each natural row exactly once per route, including tails, while refreshing with held domains different from the final search domain. Repeated RAM restore and fresh-member continuation matched the uninterrupted state, including masks, optimizer, RNG, candidate samplers and gate window. [Native state](training.py#L223) · [Refresh and outer fit](training.py#L408) · [Restore fixture](test_aread.py#L392) |
| Train identity and counterfactual augmentation | The independent read-only Train audit verified the frozen MovieLens item bijection and the KuaiRand 36-column P3 projection. Separate item-count code reproduced donor support on all four dataset-task pairs. The draw uses inverse smoothed popularity and samples with replacement. The recipient softmax, draw reproducibility, retained label and MovieLens age, domain rewrite, and use of generated rows during candidate adaptation were verified. Warm-up, masked fit and candidate scoring use natural rows. [Augmentation and identity](augmentation.py) |
| Selection, CLI and Test | An independent six-cell equality fixture retained both earlier model states and masks. The main fixture exercised both learning rates and the frozen per-seed endpoint gate. A selected-mask mutation was rejected before the synthetic Test read. The intact seal passed the raw receipt reader from the frozen Git version in both full and Test-only modes. The CLI dispatched from `examples/`, restored its shared-runner hooks on exit and incorporated both audited item helpers into its source digest. The approved rates, batch size 1024, Adam settings and 20/4/3 epoch budget matched the design. [CLI and receipts](run.py) · [Synthetic endpoint fixture](test_aread.py#L468) · [Frozen selection and endpoint](../runner.py#L480) |
| Population and costs | The exact formal natural step counts are 783 per MovieLens member and 1,961 per KuaiRand member. Native stages keep separate row, label, forward, update and time counts. The full seed-2022 round-trip reconciled both routes and both rate candidates, with shared Train identity charged once and separate totals for the promoted fit, additional search and all fits. The shared runner and split adapter matched their frozen Git versions. [Fit totals](run.py#L130) · [Route receipts](training.py#L548) |

### Frozen Train audit

| Dataset | Eligible donor rows, tasks 0 and 1 | Draws per task | Recipient probabilities |
| --- | ---: | ---: | --- |
| MovieLens-1M | 201 / 70 | 80,016 | d0 1.000000 |
| KuaiRand-Pure | 157 / 3,466 | 200,613 | d2 0.730328, d0 0.269672 |

The ordered item hashes were `5ad6b63ef3b0068796b7526775563c6c40f35f74b41cba92eeea24ea44c44c8e` for MovieLens and `27ced2dbf18386f1eb2f283ff32dcdb9bf78e4642749ad57ef3555145fa1aa23` for KuaiRand. The KuaiRand P3 projection hash was `e8ecbb192aea347dc714cf94e7ce6098f2820a08ae203849f06abc3ed4e93b6a`.

## Bugs and deviations

**MINOR — Interrupted-attempt accounting.** The interruption receipt preserves elapsed wall time and completed native events. Masked-fit counts and timing for an epoch awaiting Validation are held in memory until the Validation event. An interruption in a later route or during Validation can therefore leave completed masked work visible only in the attempt wall time. Completed fits reconcile both standard and native costs. [Attempt journal](run.py#L222) · [Epoch logging](../runner.py#L379)

There were no critical or major findings.

## Corrections made

Review required no implementation edits.

## Remaining risks

The verified path is CPU-only. Static inspection confirmed that `--device cuda:0` reaches the frozen backend's CUDA device selection, and AREAD uses the selected device for dispatch tensors, RNG state, clocks and memory samples. GPU throughput and whole-card residency across warm-up, the first search, masked fit and Validation require calibration on the assigned card. Epoch-end residency samples supplement the runner's whole-card monitoring. [Device selection](../runner.py#L568) · [Memory sampling](training.py#L569)

## Run readiness

The eight AREAD CPU fixtures passed with the common PyTorch TF32 deprecation warning. The independent two-route and six-cell fixtures, frozen-reader round-trip, and real Train identity and donor audit also passed. The reviewed entry can proceed to supervised calibration and formal runs after the priority models and subject to the 8 GiB whole-card limit. The runner must freeze each dataset's five-seed matrix and seal both selected task states before that seed's final Test endpoint. This review used no real Test data and produced no formal training results.
