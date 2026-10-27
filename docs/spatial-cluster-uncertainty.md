# Frozen cached grouping uncertainty — October15,2026

Status: protocol saved after the full-validation point estimates and before any interval outcome. Astra-reviewed bounded next work; implementation/affected E2E/interval computation pending. Explicitly post-hoc exploratory uncertainty, not independent confirmation. Preserve all existing caches/results/finals. No new model calls, AP bootstrap or setting selection.

Use all548paired full640/full960 validation images and exact filename.split('_',1)[0] grouping, lexicographically sorted76prefix proxies. Keep allimages, duplicateGTannotations, bothconditions and allthreepipeline timingrepetitions within each resampledgroup. Prefixes are unverified scene proxies, not authenticated independent scenes.

Reproduce confidence≥0.25, same-classIoU≥0.5, descendingconfidence/highestIoU unmatchedGT matching, preserving original ties. Originalpixelarea small<1024, large≥9216. Aggregate eachprefix into imagecount, small/largeGTsupport, matchedsmall/large percondition, FPcount percondition and sum of per-image mean of3pipeline times.

Before any interval publication, exactly reproduce original point totals: small6199→8478/26586; large886→867/1068; FP7631→9197; meanlatencyratio1.9888766678 (numericaltolerance1e−9). On disagreement stop and preserve evidence. No adjustment to force agreement.

Statistics are pooledsmall/large recall differences (sumTP960−sumTP640)/sumGT, pooled FP-per-image difference (sumFP960−sumFP640)/sumImages and latencyratio sumTime960/sumTime640. Never average per-image latencyratios or prefixrecalls with equalweight.

Bootstrap10000replicates, np.random.default_rng(422). Each draws76lexicographically indexedprefixes uniformly with replacement; the same paired draw supplies bothconditions/allstatistics. Preserve duplicate sampledgroups. Two-sided percentile2.5/97.5intervals. A zeroGTdenominator is undefined, counted explicitly and never redrawn. Also retain descriptive leave-one-prefix-out range and extremegroups for each statistic. The original−0.02large-recall tolerance and4×latency line are contextual frozenengineering thresholds, not a newly powered noninferiority test.

Intervals concern composition of this exposed validation set, conditional on the fixedcheckpoint/caches/recordedtimes. They do not estimate independentout-of-domain confirmation, official VisDronechallenge metrics, run-to-run timinguncertainty or formalnoninferiority. No retuning follows.

Write meaningful E2E before implementation: unequal group/image/GTsupports exposes macro-average errors; pairedduplicatecluster draws, zerosupport, roworderinvariance, exactseedreproduction and changed-cache rejection. Freeze inputs/analysis/tests/protocol hashes before production. Use unchanged shared14400ledger, at most300s CPU2/sampled3GB for scientificanalysis, oneactiveworker; no capreset, modelinference or paidcompute. QA is separately supervised/charged. On failure preserve receipts, no automatic scientificrestart. After this cachedanalysis, consolidatephase2reports, video4–6pagedoublecolumnpaper/three-minutepresentation and reproduction instructions.
