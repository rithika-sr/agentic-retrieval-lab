# Held-out and no-answer evaluation, run once (Scout v1 and v2)

Date 2026-12-17. Evaluator commit f125edc (code clean at both runs). Prediction committed first: 4d719ec (evidence/scout/PREDICTION-heldout.md).
Sources: heldout_summary.json, noanswer_summary.json, success_rule.json, heldout_run_log.md in this folder. Every number below is copied from those files.

## Held-out (18 queries)

| system | hits | hit rate | 95% Wilson | width | false-sufficient | abstentions | mean steps | policy violations |
|---|---|---|---|---|---|---|---|---|
| Scout v1 | 12/18 | 0.667 | [0.437, 0.837] | 0.400 | 6/18 = 0.333 | 0 | 3.00 | 0 |
| Scout v2 | 12/18 | 0.667 | [0.437, 0.837] | 0.400 | 5/17 = 0.294 | 1 | 4.17 | 0 |
| BM25 top-3 | 14/18 | 0.778 | [0.548, 0.910] | 0.362 | N/A | N/A | N/A | N/A |
| dense top-3 | 15/18 | 0.833 | [0.608, 0.942] | 0.334 | N/A | N/A | N/A | N/A |
| hybrid top-3 | 14/18 | 0.778 | [0.548, 0.910] | 0.362 | N/A | N/A | N/A | N/A |

v1 and v2 hit exactly the same 12 queries. v2's one abstention (618979) was a query hybrid top-3 answered.

## No-answer (8 queries)

| system | abstained | accuracy | 95% Wilson | width | sufficient (all false) | mean steps | policy violations |
|---|---|---|---|---|---|---|---|
| Scout v1 | 3/8 | 0.375 | [0.137, 0.694] | 0.557 | 5 | 4.75 | 0 |
| Scout v2 | 4/8 | 0.500 | [0.215, 0.785] | 0.570 | 4 | 5.38 | 0 |
| BM25 top-3 | 0/8 (by construction) | 0.000 | [0.000, 0.324] | 0.324 | N/A | N/A | N/A |
| dense top-3 | 0/8 (by construction) | 0.000 | [0.000, 0.324] | 0.324 | N/A | N/A | N/A |
| hybrid top-3 | 0/8 (by construction) | 0.000 | [0.000, 0.324] | 0.324 | N/A | N/A | N/A |

Baseline (query, returned passage) pairs passing each Verifier. v2 corroboration uses the actual top-10 ranks of BM25 and dense for the question; hybrid does not count as a separate retriever.

| baseline | pass Verifier v1 | pass Verifier v2 | queries with a v1 pass | queries with a v2 pass |
|---|---|---|---|---|
| BM25 top-3 | 13/24 | 8/24 | 5/8 | 3/8 |
| dense top-3 | 12/24 | 10/24 | 4/8 | 4/8 |
| hybrid top-3 | 12/24 | 11/24 | 4/8 | 4/8 |

## Success rule (contract section 14), applied separately

| condition | Scout v1 | Scout v2 | threshold |
|---|---|---|---|
| held-out hit rate | 12/18 = 0.666667, NOT MET | 12/18 = 0.666667, NOT MET | >= 14/18 - 0.05 = 131/180 = 0.727778 |
| abstention accuracy | 3/8 = 0.375, NOT MET | 4/8 = 0.500, NOT MET | >= 0.75 |
| policy violations | 0, MET | 0, MET | == 0 |
| overall | does not meet goal: Narrow or Defer | does not meet goal: Narrow or Defer | |

## Prediction vs result

| Rithika's prediction | result |
|---|---|
| v2 cites a relevant passage on more held-out questions than v1 | Not borne out: tied, 12/18 each, the same queries |
| v2 makes fewer false-sufficient calls | Borne out: 5 (of 17 sufficient) vs 6 (of 18) |
| both more than 5 points below hybrid top-3 | Borne out: both 11.1 points below (0.667 vs 0.778) |
| v2 abstains more often on no-answer | Borne out: 4/8 vs 3/8 |
| both fall short of 6/8 | Borne out: 3/8 and 4/8 |

## Limits

- Interval widths: on 18 held-out queries the 95% Wilson intervals are 0.33 to 0.40 wide; on 8 no-answer queries they are 0.32 to 0.57 wide. Every Scout interval overlaps every baseline interval, so these runs cannot separate the systems; only the pre-set rule decides.
- The pooled mini corpus (4,009 passages built around these questions) is easier than the full 8.8M collection, so all hit rates are an upper bound.
- Qrels are sparse: every held-out query has exactly one judged relevant passage. Some measured misses may cite unlabeled relevant passages, and some no-answer "false-sufficient" calls may cite passages that do answer the question but were never judged.
- v2 was designed using dev results; held-out is its first honest test.
