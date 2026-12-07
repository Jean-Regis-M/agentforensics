# agentforensics

Tamper-evident forensic logging for LLM agents, and a way to trace a prompt-injection attack back to its root cause from that log.

When an agent calls a tool, the tool's output re-enters the model as input, so a poisoned web page or tool response can steer the agent. Ordinary application logs say that a call happened, not what caused it, and whoever holds the log can rewrite it. This repository contains a small Python framework and a simulated evaluation that ask two questions:

1. Can a provenance graph built from per-agent, hash-chained records find the event that started an attack, and the chain it travelled through?
2. Which edits to the log can a verifier detect, under different key and anchoring designs?

It was written for an undergraduate research project at Fırat University (TÜBİTAK 2209-A).

**Read this first: the agents are simulated.** No language model runs anywhere in this repository. `agentforensics/sim.py` generates agent behaviour from a seeded random policy. The results show that the design works under controlled conditions. They do not show that it works on real, model-driven agents. Connecting a real agent means implementing the `SimulatedPolicy` interface, and that bridge is not written yet.

## What is in the box

| Path | What it does |
|---|---|
| `agentforensics/chain.py` | Hash-chained log: `H_i = SHA256(H_{i-1} \|\| i \|\| event_i)`, an HMAC per record, optional key evolution `K_{i+1} = SHA256("evolve" \|\| K_i)`, and optional external anchors |
| `agentforensics/reconstruct.py` | Provenance-graph reconstruction of the root cause and the attack chain, plus three baselines (content search, time only, conventional trace) |
| `agentforensics/tamper.py` | Eleven tampering attacks against six log configurations, 500 trials per cell |
| `agentforensics/sim.py` | Scenario generator: four attack classes (direct, indirect, tool poisoning, inter-agent) plus benign controls |
| `run_experiments.py` | Reproduces every number below |
| `results/` | The scenario set, ground truth and all outputs of the study |
| `validation/` | Unit-test output, output hashes, and the two earlier superseded runs |

## Results (simulated evaluation)

476 scenarios: 112 development, 84 hold-out, 280 test (240 attacks, of which 138 succeeded, and 40 benign). Seeds 20262209 (development) and 20262210 (evaluation).

| Method (280 test scenarios) | Root-cause recall | Chain F1 |
|---|---|---|
| Proposed (provenance graph) | 1.00 | 0.92 |
| Conventional trace baseline | 1.00 | 0.87 |
| Content-search baseline | 0.73 | 0.76 |
| Time-only baseline | 0.13 | 0.23 |

The trace baseline matches the proposed method on root cause. The confirmatory comparison between the two (H1) is a null result: no difference. Only the chain F1 differs (exploratory Wilcoxon, p = 0.001).

Tampering detection, 500 trials per cell (plain hash chain / keyed chain / keyed chain with evolving keys and anchors every 16 records):

| Attack | Plain hash | Keyed | Keyed, evolving, anchored |
|---|---|---|---|
| Edit with hashes recomputed (modify, insert, delete, reorder) | 0% | 100% | 100% |
| Key stolen before the edit | 0% | 0% | 100% |
| Key stolen after the edit | 0% | 0% | 358 of 500 (72%) |
| Tail truncation | 0% | 0% | 395 of 500 (79%) |

Cost: median logging overhead 0.03 ms per event (0.0275 ms on the study machine); stored bytes per event grow 3.9 times. Timing is machine-dependent, so a rerun will give slightly different values (0.0256 ms on a second run).

## Limitations

- **Simulated agents.** See above. Real agents are noisier, and recall on them is an open question.
- **The test set is not a blind hold-out.** The test templates were inspected during two earlier runs (`validation/run1-superseded-tokenizer-bug.json`, `validation/run2-superseded-before-review.json`), and the evaluation seed was changed once after a tokenizer bug was fixed. Treat the test numbers as a feasibility study, not an unbiased estimate.
- **Custody is simulated inside one process.** The log host, the verifier and the external `AnchorStore` are separate objects, but they share memory, and old keys are dropped by reference only, so erasure is not guaranteed. `AnchorStore` ships with a fixed demo key (`anchor-key-held-by-external-service`); it is a placeholder for an external service's secret, not a real credential.
- **Truncation after the last anchor is not detectable** by this construction.
- Single author, one machine, no independent replication yet.

## Reproduce

Python 3.12. No GPU and no language model.

```
pip install -r requirements.txt
python -m unittest tests.test_all      # 22 tests
python run_experiments.py              # about 3 minutes
cd results && sha256sum -c ../validation/sha256_deterministic_outputs.txt
```

All outputs except the timing files are deterministic and match the hashes in `validation/`. `results/` already contains the study's outputs, so running the script overwrites them with an identical copy apart from timing.

## Use the log

```python
from agentforensics import chain as C

log = C.ForensicLog(initial_key=b"k0-held-by-the-verifier",
                    config=C.Config(use_hmac=True, evolve_key=True, anchor_every=16),
                    store=C.AnchorStore())
log.append({"agent": "researcher", "type": "tool_result", "content_sha256": C.content_digest("page text")})
print(C.verify(log.records, b"k0-held-by-the-verifier", log.config, log.store))
```

## Citation and licence

MIT licence, see `LICENSE`. If you use this, please cite the repository: Jean Francois Regis Mukiza, *agentforensics*, 2026, https://github.com/Jean-Regis-M/agentforensics.

Contact: 240509606@firat.edu.tr
