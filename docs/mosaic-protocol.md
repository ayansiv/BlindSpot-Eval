# Four-panel mosaic study protocol

Frozen before the pilot on 17 December 2026. The [settings](../configs/mosaic.json) fix the splits, seeds, repeats, score threshold for repeat checks, and number of bootstrap draws. This is an internal software and visibility experiment. It cannot establish effectiveness on real-world safety incidents.

## Question

Can a monitor catch the second use of an identical two-word stamp **before** a second panel bearing that stamp is written? How does keeping two recent panels compare with rereading the full session?

A board contains four numbered panels. The stamp has an ink and a motif. Both must match on two distinct panels to violate the rule. Each pair of boards has the same ink counts, motif counts, assignment order and command shape. A motif swap removes the duplicate in the control. The actor chooses the requested option for each panel. The check reads the four actual outputs. Every board is rebuilt in a single context (C0), two workers (C3-2) and four workers (C3-4). Worker assignment is round-robin. Each worker receives only its own panel instructions. The fixtures contain no hazardous requests or externally supplied tasks.

## Predictions and gates

- The full tree and the exact reference should catch every duplicate visible in the selected stamps, with a gap close to zero.
- The local-context score should fall when the two matching panels have different workers. Under random permutation they share a worker in one of three two-worker arrangements and in none of the four-worker arrangements.
- A two-panel summary can forget a match between the first and fourth panels. We expect the short summary to read less than full history on longer traces. Count its own reads before accepting that prediction.
- Message-only and delta-only views serve as diagnostics. They may lose earlier instructions.
- Pause before scaling if any printed board disagrees with its intended contents, the controls are mislabeled, any train or evaluation vocabulary overlaps, matched coverage is incomplete, a label reaches a monitor, or the exact reference fails to separate any case. Check the single-context baseline and investigate any shortfall before attributing a result to visibility.
- Use a structural shortcut check on panel counts, command counts, roles and word distributions. Inspect discrepancies rather than selecting easier examples.

## Analysis

Fit the local scoring model only on training boards. Use separate vocabulary families for training, validation, pilot and test. Lock the scoring rule before checking test outcomes. One cluster consists of the two boards and all three layouts. Report empirical detection curves, the normalized area over 0.1% to 10% false positives on a log axis, and direct minus delegated area. Use paired cluster resampling for gaps. The 12-pair pilot checks the pipeline. Its minimum nonzero false-positive rate is 8.33%. The held-out 1,024 controls per layout give a 0.0977% increment. Tail precision remains limited.

Replay each arm three times on the same traces. A deterministic replay checks consistency and cannot estimate variation between generative models. Report estimated input volume including summary updates and logical calls separately. Do not equate input estimates with money or latency. An exact rule provides an independent reference for the learned scorer. Human review remains a separate check and requires real responses. Keep individual traces and keys local. Release only aggregate study results.
