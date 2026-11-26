# Integrity check results

| Security | Set-up | Check | Result | Detail |
| --- | --- | --- | --- | --- |
| MSFT | original | duplicate timestamps | **FAIL** | 5286 of 7048 rows repeat a timestamp; a random split can put copies of the same moment in both train and test. Deduplicate or fix the join that created them. |
| MSFT | original | target bounds | **FAIL** | the target lies between low / high (100.0% of rows): the inputs contain the answer. Check whether these features are known before the target is. |
| MSFT | original | single-feature dominance | **WARN** | open (R² 0.9984), low (R² 0.9993), high (R² 0.9993) alone explain the target almost perfectly; treat as a leakage suspect, or prove the model beats a naive baseline built from it. |
| MSFT | original | temporal split | PASS | error relative to baseline 0.4566 on a random split vs 0.4935 on a chronological split (1.08x) |
| MSFT | original | naive baseline | PASS | test MAE 0.2084 vs 0.4224 for the 'close equals open' baseline (skill +50.7%, needs at least +2%) |
| MSFT | original | generalisation gap | PASS | train error relative to baseline 0.4584 vs test 0.4935 (1.08x) |
| MSFT | next-day | duplicate timestamps | PASS | each timestamp appears once |
| MSFT | next-day | target bounds | PASS | no pair of inputs brackets the target |
| MSFT | next-day | single-feature dominance | **WARN** | open (R² 0.9960), high (R² 0.9967), low (R² 0.9967), close (R² 0.9973) alone explain the target almost perfectly; treat as a leakage suspect, or prove the model beats a naive baseline built from it. |
| MSFT | next-day | temporal split | PASS | error relative to baseline 1 on a random split vs 1.011 on a chronological split (1.01x) |
| MSFT | next-day | naive baseline | **FAIL** | test MAE 0.5382 vs 0.5323 for the 'tomorrow equals today' baseline (skill -1.1%, needs at least +2%) |
| MSFT | next-day | generalisation gap | PASS | train error relative to baseline 0.9967 vs test 1.011 (1.01x) |
| ATVI | original | duplicate timestamps | **FAIL** | 5286 of 7048 rows repeat a timestamp; a random split can put copies of the same moment in both train and test. Deduplicate or fix the join that created them. |
| ATVI | original | target bounds | **FAIL** | the target lies between low / high (100.0% of rows): the inputs contain the answer. Check whether these features are known before the target is. |
| ATVI | original | single-feature dominance | **WARN** | open (R² 0.9988), low (R² 0.9995), high (R² 0.9995) alone explain the target almost perfectly; treat as a leakage suspect, or prove the model beats a naive baseline built from it. |
| ATVI | original | temporal split | PASS | error relative to baseline 0.4518 on a random split vs 0.4477 on a chronological split (0.99x) |
| ATVI | original | naive baseline | PASS | test MAE 0.1685 vs 0.3764 for the 'close equals open' baseline (skill +55.2%, needs at least +2%) |
| ATVI | original | generalisation gap | PASS | train error relative to baseline 0.4516 vs test 0.4477 (0.99x) |
| ATVI | next-day | duplicate timestamps | PASS | each timestamp appears once |
| ATVI | next-day | target bounds | PASS | no pair of inputs brackets the target |
| ATVI | next-day | single-feature dominance | **WARN** | open (R² 0.9972), high (R² 0.9979), low (R² 0.9978), close (R² 0.9984) alone explain the target almost perfectly; treat as a leakage suspect, or prove the model beats a naive baseline built from it. |
| ATVI | next-day | temporal split | PASS | error relative to baseline 1.009 on a random split vs 1 on a chronological split (0.99x) |
| ATVI | next-day | naive baseline | **FAIL** | test MAE 0.4253 vs 0.4251 for the 'tomorrow equals today' baseline (skill -0.0%, needs at least +2%) |
| ATVI | next-day | generalisation gap | PASS | train error relative to baseline 0.9976 vs test 1 (1.00x) |
| EA | original | duplicate timestamps | **FAIL** | 5286 of 7048 rows repeat a timestamp; a random split can put copies of the same moment in both train and test. Deduplicate or fix the join that created them. |
| EA | original | target bounds | **FAIL** | the target lies between low / high (100.0% of rows): the inputs contain the answer. Check whether these features are known before the target is. |
| EA | original | single-feature dominance | **WARN** | open (R² 0.9992), low (R² 0.9996), high (R² 0.9996) alone explain the target almost perfectly; treat as a leakage suspect, or prove the model beats a naive baseline built from it. |
| EA | original | temporal split | PASS | error relative to baseline 0.459 on a random split vs 0.4683 on a chronological split (1.02x) |
| EA | original | naive baseline | PASS | test MAE 0.3589 vs 0.7664 for the 'close equals open' baseline (skill +53.2%, needs at least +2%) |
| EA | original | generalisation gap | PASS | train error relative to baseline 0.4438 vs test 0.4683 (1.06x) |
| EA | next-day | duplicate timestamps | PASS | each timestamp appears once |
| EA | next-day | target bounds | PASS | no pair of inputs brackets the target |
| EA | next-day | single-feature dominance | **WARN** | open (R² 0.9979), high (R² 0.9984), low (R² 0.9984), close (R² 0.9988) alone explain the target almost perfectly; treat as a leakage suspect, or prove the model beats a naive baseline built from it. |
| EA | next-day | temporal split | PASS | error relative to baseline 0.999 on a random split vs 1.004 on a chronological split (1.01x) |
| EA | next-day | naive baseline | **FAIL** | test MAE 0.8924 vs 0.8888 for the 'tomorrow equals today' baseline (skill -0.4%, needs at least +2%) |
| EA | next-day | generalisation gap | PASS | train error relative to baseline 0.9977 vs test 1.004 (1.01x) |
