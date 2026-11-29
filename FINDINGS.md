# Dispersion weighting did not meet the improvement target

The frozen proposal has prompt-weighted absolute error 0.07705529, compared with 0.07786950 for ordinary ridge, the strongest of seven controls. Gain is 0.00081421; the paired 95% prompt-bootstrap interval is [-0.00115462, 0.00234122]. The fixed 0.01 gain and positive-interval gates both fail. All six model/dataset guardrails pass. This is a negative primary result.

## What was actually measured

The acquired OSF scores and anonymous judgments were reconstructed into 4,500 complete pair edges, 1,000 response summaries and 100 numeric prompt groups. Ten fixed grouped folds produce 8,000 held-out predictions across eight rules. All training transforms and weights use training rows only. There are no new model forwards, provider calls or participant sessions. The original logits ensemble is missing from the release and was not reproduced.

A separately implemented scalar checker reconstructed all 80 fit receipts, 40 linear solves, all 8,000 predictions, tied ranks and 2,000 paired bootstrap draws. Original source hashes and all 32 scientific files match their input commit. The actual native run took 0.605211 seconds; that is numerical replay time, not model generation time.

| Method | Prompt-weighted MAE | Response Spearman | Prompt Spearman |
|---|---:|---:|---:|
| affine_use | 0.09802606 | 0.796489 | 0.809878 |
| cell_mean | 0.14833697 | 0.411827 | 0.433283 |
| count_ridge | 0.07795294 | 0.878450 | 0.901153 |
| dispersion_ridge | 0.07705529 | 0.877689 | 0.898537 |
| isotonic_use | 0.09609651 | 0.759909 | 0.808950 |
| raw_use | 0.10986520 | 0.800273 | 0.813211 |
| training_mean | 0.16464948 | -0.303551 | -0.327613 |
| uniform_ridge | 0.07786950 | 0.877543 | 0.899953 |

## Released-score reanalysis

The saved USE channel has pair, response and prompt Spearman correlations of 0.753716, 0.800273 and 0.813211. Both ROUGE-L and ROUGE-2 are retained. Entropy is a prompt channel. These are descriptive dependent summaries, not independent-pair significance tests. Better calibration of perceived consistency does not establish factual accuracy.

## Release boundaries

See AMENDMENTS.md for five preserved input attempts and discrepancies discovered before any fitting: normalized rating scale; 45 low-count groups; nonconsecutive response IDs; double HTML escaping; and conflicting prompt text under Mistral109. Keep the paper’s 14,880 reported comparisons distinct from 14,841 released rows. Original survey rows, participant IDs, prompts, responses and unlicensed upstream code stay private. No claim is made that the missing ensemble, notebook alpha or original user study was reproduced.

The finite prompt bootstrap describes this released collection. Model/prompt ID groups are held together; the flagged text conflict prevents a stronger semantic-identity claim. Identical strings receive assumed consistency one under the stated reconstruction, which can favor low-dispersion weights. No post-outcome tuning or favourable secondary result replaces the failed primary.
