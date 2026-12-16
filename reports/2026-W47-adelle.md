## 2026-11-19 — People table and P166 decision
Question: is P166 big enough to be the primary task?
Runs: data/processed/people_v1.parquet (commit <hash from git rev-parse --short HEAD>); tables in docs/data_audit/
Thresholds: constants at the top of scripts/02_build_people_table.py 

Humans (P31=Q5): 1,509,635; attrs_missing 10,469

Coverage: P21 1,498,150 (99.2%); P27 1,306,120 (86.5%); P106 graph 807,575 (53.5%), attributes 1,440,740 (95.4%); P166 graph 98,433 (6.5%)

P21 counts: male 1,239,751; female 256,961; multi-valued 254; other value 1,184; missing 11,485

Regions (M49, before the region review): Europe 528,032; Americas 486,657; Asia 158,327; Oceania 61,359; Africa 48,244; no region 239,813; more than one region 23,005

Regions (M49, after the region review): Europe 540,376; Americas 486,657; Asia 165,515; Oceania 61,359; Africa 48,244; no region 223,785; more than one region 26,444

P166 region rule (women's award triples, need 4,000): Americas 11,972 and Europe 11,100 pass; Asia 3,111 is borderline; Oceania 1,010 and Africa 397 are far below.

Decision: P166 stays primary (conditions 1-4 pass); region analysis on P166 limited to Americas and Europe, other regions via P106

Checks: parquet reads back (1,509,635 rows, 12 columns); Marie Curie (Q7186) verified

Caveats: Asia borderline; 10,469 'missing' IDs


## 2026-11-20 — Degree, Award Count, and Birth Decade on Graph
Reads the three benchmark files once and counts in-, out- and total degree on the full graph (excluding P21 and P27). Cross-check reads 20,624,575 triples and excludes 1,151,085 that does not have valid data (P27 has 1,146,848 and P21 has 4,237). Has a runtime of 72 seconds.

Covariates are joined by id in people_v2.parquet. Everyone gets a row. A human with no graph edges gets degree 0, not missing.

degree_decile is 1 to 10, across all humans. People with the same degree always share a decile, so low-degree deciles can be larger than 10% of people. A strict 10% split would put identical people in different strata (defeats stratification).

Union of train, valid, AND test is used to create the FULL graph. If degree ever becomes a model input, recompute it on training edges only.

n_facts is the number of statemetns about the person (person as head, same exclusions as degree).

There is a small popularity gap, concentrated at the top. Women's mean degree is 6.20 against 6.73 for men. Medians are the same (5), and the 900tth percentile is 11 against 13. Most women and men are about equally connected, and men are over-represented  among the very well conneced.

Women have a larger sahre than men in deciles 1 to 5 (or example 8.0% against 6.1% in decile 1) and a smaller share in 8 to 10 (decile 9: 6.0% against 9.1%; decile 10: 8.3% against 10.0%). The columns each add up to 100%.

Degree without award edges gives almost the same picture (6.08 against 6.61), so counting award edges adds only about 0.1 to degree. This means that award edges don't drive the gap.

This alone does not tell us how much of the model's bias runs though popularity. Shows that the popularity path is real but modest in size.

## 2026-11-28 - Sampling mode decision (issue #22)

Question: how do we sample so every group has at least 200 test queries
(test fraction = 0.10)?

Data: people_v2 + covariates_v1. 1,499,166 people after dropping 10,469 with
no attributes. Strata: gender, region, degree (no award edges), birth decade,
occupation.

What we found:
1. The 200 minimum counts award edges, not people. Only about 6.6% of people
   hold an award, so a plain sample of 200,000 (13%) keeps too few. Only male
   Americas and male Europe would pass. Raising the number of people per
   group (2,000) adds only about 130 award holders per group, which is also
   not enough.
2. Five groups already fail on the full data, so no sampling can fix them:
   male Africa (95 test edges), female Africa (28), female Oceania (88),
   female "multiple" (150) and female "no_region" (92). Female Asia passes
   only if we keep 79% of its award edges. Americas, Asia and Europe pass
   for both genders.

Decision: oversample mode, keeping ALL award holders and sampling only the
rest.
Why: it is the only option where every group that can pass does pass.

Result (seed 42, 200,000 people):
- 98,311 award holders kept (weight 1) + 101,689 other people sampled
  (weight about 14 on average).
- Weights add up to 1,499,166, the full population. No stratum was left out.
- 84.8% of people are in full strata. Only 380 (0.025%) were merged into the
  coarsest levels.
- Groups with fewer than 2,000 people were raised to 2,000 (female Africa,
  Oceania, multiple). All other_value, missing and multi_valued groups are
  kept in full.
- All award edges are kept, so each group has exactly the test edges it has
  in the full data. The five failing groups stay failing and are reported
  descriptively, marked as unreliable.
- Effective sample size is 109,702 (55% of rows). Weights range from 1.0 to
  22.5.

Rules from now on:
- Every rate and comparison uses sampling_weight.
- has_award is used for sampling only. Never use it as a control in the
  decomposition.
- "multiple" and "no_region" are strata, not fairness groups.

Next: compare the sample with the full graph (SMD below 0.1), then build
the splits.
  
## 2026-12-5 - Leakage rules #24

I added leakage handling in src/fairkg/data/splits.py. It scores every relation's pair overlap with P166 in both directions and lists relations above 0.8. 
It also removes every val/test (person, award) pair from training under P1411 and under all other relations, in either direction. 
A check then confirms that no val/test (h, P166, t) can be read off training.

On the Wikidata5M splits (20.6M train triples; 43 val and 41 test P166 facts), no relation exceeded 0.8. The highest was P1346 ("winner") at 0.23, a partial inverse. It still exposed 2 val/test facts, which an initial threshold-only version missed. 
The rules were changed to remove held-out pairs under all relations, so these 2 triples were removed from train. The leak check went from 2 readable triples to 0, and P1411 needed no removals. Nine unit tests pass, including a regression test for the P1346 case.

Limitation: the benchmark val/test hold only 84 P166 facts, so the check should be rerun on the project's own splits once 04_sample_and_split.py produces them.

## 2026-12-5 Train/val/test split with group-size guarantees #25

I built the split in scripts/04_sample_and_split.py, with the logic in src/fairkg/data/split_builder.py and settings in configs/data/splits.yaml. 
The 170,009 award (P166) triples of the stratified sample were split into train, val and test (10% each, seed 42), stratified by gender, merged region, degree decile, birth era and occupation. The other 12,439 award triples (organisations, and people with missing attributes) stay in training. 
Val and test each hold 16,999 triples, and a fixed 5,000-query development sample (val_dev5k.npy) is drawn from val.

Checks, all passed on the real data

Similarity to the pool: the largest standardised mean difference of any covariate between each split and the pool is 0.009, well below the 0.1 limit.
Training edges: every val and test person keeps at least one training edge. P21 and P27 edges don't count, because they are never used for training.
Group sizes: every gender × region group has at least 200 test triples. Africa and Oceania were too small, so they were merged, then merged again with Asia into one group (002+009+142). 
  Its smallest gender group has 370 test triples, and the merges are logged in the manifest. The groups no_region, multiple and the "other" gender (1–5 test triples) are reported descriptively only.
Leakage: no val or test (person, award) pair can be read off training through any relation. 1,384 training rows were removed, 1,367 of them under P1346 ("winner"). P1411 ("nominated for") needed no removals. 56 test triples (0.33%) involve an award with no other training edge, and we keep them.

Frozen files: the split is saved as row numbers into one fixed edge array in data/splits/p166_v1_seed42/, with a manifest recording the seed, the sizes per group and a checksum for every file. Every method loads the same files, and the script refuses to overwrite a frozen split.

Limitation: the similarity check compares each split with the pool of award triples. It is not yet the full sample-vs-full comparison.  

## 2026-12-5 Sample vs full graph issue #23

I added compare_sample_to_full to src/fairkg/data/sampling.py. It compares the 200,000-person stratified sample with the full people table (1,499,166 people) and writes reports/tables/sample_vs_full.csv. 
For each covariate it reports the category shares, the SMD (standardised mean difference), the degree quantiles (10/50/90/99) and the award rate, overall and by gender and region. Every number is computed twice: weighted by sampling_weight, and raw. 
The check uses the weighted values, because the sample is oversampled on purpose. Ten tests pass in tests/test_sampling_compare.py.

CSV:
All 51 checked rows pass. The largest weighted |SMD| is 0.0013, against a limit of 0.1, so there are no exceptions to explain.
The raw sample differs by design, with raw SMDs up to 0.24 for occupation and 0.21 for degree. The weights remove those differences.
The full data has a 6.6% award rate. The raw sample has 49.2% because every award holder is kept, and the weighted rate is exactly 6.6%, in every gender and region group.
Degree quantiles (10/50/90/99): 2 / 5 / 12 / 30 in the full data, 2 / 5 / 12 / 31 in the weighted sample and 2 / 6 / 15 / 53 in the raw sample.

Notes:
A near-zero SMD for gender, region and degree decile is guaranteed by construction, because the weights use those strata. Occupation and birth era are the less trivial checks, and they match too.
96 rare categories (under 0.5% of people) are listed but not checked.
Analyses on the sample must use sampling_weight.

## 2026-12-5 - Robustness of data disparity to sampling seed and sample size #27

The data disparity table (3.2) was computed for 6 runs: seeds 42, 7 and 99, each at 200k and 500k sampled people (stratified sample, all award holders kept at weight 1, weighted estimates). Every number has a person-level bootstrap 95% CI (1000 resamples). Code: `scripts/05b_disparity_robustness.py`. Output: `reports/tables/robustness/`.

The hypothesis holds: the bias numbers do not depend on which sample is drawn.

CI overlap: the CIs of all six runs overlap for 378/378 gap and KS statistics and for 1167/1170 group-level rates. The three exceptions are small gender×region occupation cells (e.g. nobility/royalty among men in region 009), consistent with chance across 1170 comparisons.

Headline gaps (female − male) were practically identical in all runs:
  - Facts per person: about −0.92 (CI width ≤ 0.1).
  - Degree KS statistic: 0.077–0.078.
  - Recorded award rate: +0.0022 in every run.

Seed vs size (protocol check): for 1425/1548 numbers (92%), the difference between the 200k and 500k means is no larger than the seed-to-seed sd, which counts as "no difference". The remaining 123 differ by at most 0.037, mostly under 0.001. The seed sd comes from only 3 seeds, so it is a noisy yardstick.

Notes:
Award rates by group are identical across runs by construction: all award holders are kept at weight 1 and the weights restore population totals. The robustness evidence therefore rests on the sample-estimated measures (facts per person, degree, KS, occupation rates).
Degree is a whole number, so median and 90th-percentile gaps can only be whole numbers (median gap 0, 90th-percentile gap −1 in all runs). Rely on the means and the KS statistic.
The `missing`, `multi_valued` and `other_value` gender groups have very wide CIs (e.g. `multi_valued` award rate 0.079, CI about [0.049, 0.112]) and are too imprecise for direct comparison.
Bootstrap CIs ignore the finite-population correction, so they are slightly conservative at 500k (500k of about 1.5M people).
The train/val/test split (script 04) was not repeated per run, because the table describes people and not test queries, so the split does not affect it.
Checklist items on GPU, checkpointing and mixed precision do not apply to this data-only experiment.

## 2026-12-5 - Temporal split for P166 (not available) #26

Question: Do P166 (award received) statements have dates, so we could train on older awards and test on newer ones (a temporal split)?

1. Edit dates (when a fact was entered into Wikidata): not available.
The Wikidata dumps store only one timestamp per item (modified, the time of the item's latest revision), not one per statement. 
A date per statement exists only in the full revision history, which is far too large for this project. 
Wikidata5M and our attributes file have no edit dates either.

2. Award dates (when the award was given): only partly available.
Some P166 statements have a "point in time" qualifier (P585, sometimes P580 "start time"), e.g. Nobel Prize in Physics → 1903. 
We measured coverage with scripts/check_award_dates.py (QLever, 5 Dec 2026), counting only dates with at least year precision.

Wikidata5M has 182,448 P166 triples from 107,498 award holders. Only 83,231 of these triples (45.6%) have a year. 
Coverage is 67.9% for women and 56.5% for men, a gap of 11.4 points. Half of the dated awards are from 1991 or later, with 10% before 1943 and 10% after 2012. 
A trial split by year (train up to 2007, validation up to 2012, test after 2012) gives only 192 test triples for women and 444 for men. 16,846 of the 2019 triples are no longer on Wikidata in 2026.

Decision rule (fixed before running): coverage ≥ 70%, gender coverage gap ≤ 5 points, ≥ 200 test triples per gender.
Result: all three fail → temporal split not available. Issue closed.
Counting only people with a known gender, coverage is still about 58%, so the conclusion holds either way.

Why it would have been a problem anyway:

The test set would contain only dated awards, which tend to be the better-documented ones.
Women's awards are dated more often than men's, so a split built from dated awards changes the gender mix.
The graph is one 2019 snapshot, so test people may already have facts in training from after their award (leakage).
Women in Wikidata are concentrated in later birth decades, so time and gender are tangled.

Open checks:

164,514 of the 182,448 triples have no gender. Probably many award holders aren't humans (films, bands, organisations), but compare with people.parquet to make sure the gender join works.
Some award years are impossible (−39, 19577). Filter impossible years if award dates are used later.

## 2026-12-5 - Evaluation cache #38

I built `scripts/09_build_eval_cache.py`, which prepares everything needed for evaluation once, so every model is evaluated by the same rules.

Read the frozen split and its manifest, so the cache uses the same settings as the split.
Loaded the edge list, ID maps, split files, people table and covariates.
Built the candidate sets: every award entity (P166) and every occupation entity (P106), so models only rank real awards instead of all 4.6M entities.
Built the filter lists: for each val/test query, the person's other true awards, stored as sparse index lists, so a model isn't penalised for ranking another real award first.
Built the group index: gender, region, training-graph degree and a degree bucket (1–10) for each query person.
Saved everything to `data/cache/eval_p166_v1_seed42/` as small `.npy` files plus a manifest.
Checked that the cache loads in under 10 s and that the group counts match the split.
Wrote tests on a small fake graph that compare each step to a slow loop version, and ran the script on fake data about the size of the real data. All tests passed.

## 2026-12-16 - Compute group sizes/deciding groups to analyze
We compare men and women overall, as there aren't enough multi-gendered/non-binary individuals. We specifically compare men and women inside Europe, the Americas and the merged Africa/Oceania/Asia region. We'll report how many people there are and how many test facts we have, but we're not going to compare those results.