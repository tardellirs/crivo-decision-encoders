| Dataset | Test items | v2 family (17M-1B): class | rows same source | overlap items | 32M v1 | 150M v1 | Overlap sources (v2) |
|---|---:|---|---:|---:|---|---|---|
| amazonpolarity | 10,000 | seen-train-split | 297 | 0 (0.0%) | seen-train-split (0) | unseen (0) |  |
| imdb | 10,000 | seen-train-split | 541 | 1 (0.0%) | seen-train-split (1) | unseen (0) | t3/imdb |
| appreviews | 4,000 | unseen | 0 | 0 (0.0%) | seen-train-split (5) | unseen (0) |  |
| yelpreviews | 10,000 | seen-train-split | 297 | 4 (0.0%) | seen-train-split (4) | unseen (stray overlap) (1) | t3/yelp_review_full/yelp_review_full, src400/exact/ragtruth |
| rottentomatoes | 1,066 | seen-train-split | 525 | 3 (0.3%) | seen-train-split (3) | unseen (0) | t3/glue/sst2 |
| financialphrasebank | 690 | seen-test-overlap | 514 | 78 (11.3%) | seen-test-overlap (78) | unseen (stray overlap) (1) | t3/financial_phrasebank/sentences_allagree, t3/auditor_review, bekko/laya__ag_news |
| emotiondair | 2,000 | seen-train-split | 297 | 2 (0.1%) | seen-train-split (2) | unseen (stray overlap) (2) | extra/bfcl-glaive, bekko/helpsteer3 |
| empathetic | 2,542 | unseen | 0 | 0 (0.0%) | unseen (0) | unseen (0) |  |
| banking77 | 3,080 | seen-test-overlap | 18,744 | 119 (3.9%) | seen-test-overlap (163) | seen-test-overlap (164) | src400/exact/banking77, pub/banking77, bekko/banking77 |
| biasframes_intent | 3,648 | seen-test-overlap | 294 | 44 (1.2%) | seen-test-overlap (46) | unseen (stray overlap) (2) | t3/SBIC_Disagreement, t3/hate_speech18, t2/opaque/bekko/cosmos_qa |
| biasframes_offensive | 3,838 | seen-test-overlap | 294 | 46 (1.2%) | seen-test-overlap (49) | unseen (stray overlap) (3) | t3/SBIC_Disagreement, t3/hate_speech18, t2/opaque/bekko/cosmos_qa |
| biasframes_sex | 4,404 | seen-test-overlap | 294 | 52 (1.2%) | seen-test-overlap (54) | unseen (stray overlap) (3) | t3/SBIC_Disagreement, t3/hate_speech18, bekko/measuring_hate |
| massive | 2,974 | seen-test-overlap | 2,892 | 72 (2.4%) | seen-test-overlap (104) | seen-test-overlap (104) | bekko/massive, src400/exact/clinc150, pub/when2call |
| agnews | 7,600 | seen-train-split | 5,824 | 22 (0.3%) | seen-test-overlap (45) | seen-test-overlap (45) | bekko/synthetic_relevance__agnews, bekko/agnews, bekko/laya__ag_news |
| yahootopics | 45,002 | seen-train-split | 293 | 0 (0.0%) | seen-train-split (0) | unseen (0) |  |
| trueteacher | 8,955 | unseen | 0 | 0 (0.0%) | unseen (stray overlap) (2) | unseen (0) |  |
| manifesto | 17,018 | seen-train-split | 282 | 3 (0.0%) | seen-train-split (7) | unseen (stray overlap) (4) | t3/Pol_NLI |
| capsotu | 3,355 | unseen | 0 | 0 (0.0%) | unseen (0) | unseen (0) |  |
| wikitoxic_toxicaggregated | 10,000 | seen-train-split | 297 | 18 (0.2%) | seen-train-split (21) | unseen (stray overlap) (6) | t3/jigsaw_toxicity, src400/sister/ragtruth/ragbench_techqa, t1/gutenberg-poetry |
| wikitoxic_obscene | 8,691 | seen-train-split | 297 | 18 (0.2%) | seen-train-split (19) | unseen (stray overlap) (8) | t3/jigsaw_toxicity, bekko/synthetic_relevance__trivia_qa, bekko/taskmaster |
| wikitoxic_threat | 5,211 | seen-train-split | 297 | 11 (0.2%) | seen-train-split (11) | unseen (stray overlap) (3) | t3/jigsaw_toxicity, t2/nota_present/bekko/taskmaster, pub/esci |
| wikitoxic_insult | 8,427 | seen-train-split | 297 | 19 (0.2%) | seen-train-split (22) | unseen (stray overlap) (7) | t3/jigsaw_toxicity, src400/exact/hellaswag, t3/liar |

Counts: v2: seen-test-overlap 6, seen-train-split 12, unseen 4; 32Mv1: seen-test-overlap 7, seen-train-split 12, unseen 3; 150Mv1: seen-test-overlap 3, unseen 19
