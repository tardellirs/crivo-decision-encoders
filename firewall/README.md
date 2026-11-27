# Training-data firewall and final contamination checks

Code behind Section III-C(ii) of the paper: how training rows were kept apart from the Decision Index public test
requests, and the final checks reported there. The training data themselves cannot be redistributed, so the scripts
are released with their outputs.

| File | Role | Applied to |
|---|---|---|
| `data/dedup.py` | First firewall (v1): drops a training row if any normalized text leaf of at least 25 characters, occurring in at most 20 suite requests, equals a suite leaf, or if its normalized state equals a suite state. | The v1 mixes: `mix_v1`, `mix_v2c`, `mix_v3` (Crivo-150M v1) and `mix32` (Crivo-32M v1, which adds two dataset-specific filters: CLadder rows with at least 90% 8-gram overlap, and perturbed texts sharing a line with BPoMP). The rebuilt pool had 1.4M requests; 12,904 rows were dropped. |
| `data/new400/src/build/firewall.py` | Leaf-level firewall for the rewritten source blocks of the v2 mix: suite pools, suite rows, the new-domains selection battery (Akita panel included) and the same-skills development panel. | Source blocks of `mix400`. |
| `data/make_mix400.py` (`load_firewall`) | Production firewall of the v2 mix: same test item (state plus question instructions), same distinctive state (shared by at most 3 test requests), shared passage of at least 120 characters, and the strict leaf rule against our selection panels. | `mix400_s{1,2,3}`: training data of the released v2 family (17M to 1B). |
| `data/audit400.py` | Pre-submission audit of the final `mix400` files: re-runs the production rule, and reports (without dropping) rows with a leaf of at least 25 characters found in at most 20 test rows. This strict leaf rule is the one that exposed the API-Bank dialogue overlap; in `mix400` it found 187 API-Bank rows, all in the loss-only development sets (no gradient). | `mix400` (output: `runs/audit400.txt`). |
| `data/final_contam_check.py` | Exact per-question check: every training question (normalized state plus instructions) against every selected suite question. | Both families (outputs: `runs/contam_exact400.txt` for `mix400`; 0 matches against the 563,686 suite questions for the v1 mixes as well). |

**Scope, stated explicitly (reviewer 3, comment 4).** The v2 firewall and `audit400.py` ran on the `mix400` files only.
Crivo-150M v1, the teacher of Crivo-17M, was trained on the v1 mixes, which went through the first firewall
(`dedup.py`, against the rebuilt request pool) and the exact check. Those mixes included the API-Bank train split; that
it repeats dialogues of the board's test pool was found only later, by the audit of the v2 data (`audit400.py`), and the
v1 mixes were not re-filtered. Crivo-17M was distilled from Crivo-150M v1 logits computed on
`mix400` rows, not on v1 rows, but the teacher's knowledge of those dialogues can still reach it through the logits.
The paper's Section III-C and its response to reviewers describe this case.

The external-benchmark audit (S1-Arena, BTZSC; Table 2 of the revised paper) is a different procedure, in `exp/common/contam.py`.

Paths in the scripts assume the original layout (`pareto/data`, `pareto/kit/suite-0.3`).
