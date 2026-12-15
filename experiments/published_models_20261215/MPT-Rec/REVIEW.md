# MPT-Rec review report

## Verdict

**PASS** for the model and its adapter. Formal runs can start after the shared runner passes review, including the Adam checkpoint correction below.

## Requirement verification

- The port matches the official two-task endpoint and paper §4.2. Each domain gets independent embeddings, experts, prompts, classifier, optimizer, and assignments. The model encodes dense scalars before train-vocabulary categorical embeddings and uses the EXP068 domain indicator for routing. The third-task adoption stage belongs to the separate §3.3 endpoint. [Paper](https://arxiv.org/abs/2408.17214) · [Pinned two-task code](https://github.com/BAI-LAB/MPT-Rec/tree/77f7a1c27fea88dd2f9980ee1144057eb85dcf57)
- Direct CPU comparison with the pinned model matched fused and shared probabilities, both BCE terms by task, classifier NLL, L2, the total objective, and active gradients on both field schemas. Isolated classifier backprop matched the scheduled reversal on the shared representation and the ordinary classifier gradient sign. The fused path updated embeddings, prompts, gates, experts, and towers. The two CPU tests covered OOV input, singleton output, and serialization.
- The adapter initializes latent targets from a route-seeded stream and keys them by original training row ID. It uses fused BCE to refresh every training row once after epochs 2, 4, and subsequent even epochs. The CPU fixture verified order independence, ties to task 0, duplicate rejection, and restored targets. Each route retains both labels throughout training.
- On a three-member CPU fixture, the shared runner used one same-epoch six-cell checkpoint, kept the earliest exact tie, and matched uninterrupted epoch-two optimization and reassignment on first resume. The configuration uses stable-order batches of 4,000, LRs `1e-4` and `1e-3`, a 10-epoch cap, minimum five, and patience three. MovieLens and KuaiRand use 201 and 503 optimizer steps per epoch across all routes, with at most 12,060 and 30,180 steps across the two LR candidates and four subsequent seeds. A scheduled refresh scans every training row once, and its examples and time are logged separately.

## Findings and corrections

- **MAJOR, shared runner.** Restoring CPU Adam state and resuming mutates the saved optimizer tensors. In the fixture, the selected snapshot's Adam step changed from 2 to 4. A second restore can therefore pair the selected weights and latent targets with later optimizer moments. This is a shared runner dependency for exact resume. No model-specific correction was needed.

## Remaining limits

Formal-batch accelerator timing and memory remain run-stage measurements. The review used CPU fixtures and the pinned two-task sources.
