# What a monitor can see across four panels

**BlindSpot-Eval • Controlled study • 17 December 2026**

[Protocol](mosaic-protocol.md) · [Aggregate data](mosaic-results.csv) · [Model checks](mosaic-model-results.json) · [Reproduction](reproducibility.md)

## Abstract

For a four-panel commission, a monitor must flag any two different panels with exactly the same ink and motif before the second matching panel reaches disk. We tested whether a monitor could see both parts of that event when a coordinator assigned the same board to one, two or four workers. A full-session monitor caught all 1,024 duplicate boards in each layout. A summary retaining the two most recent panels caught 844 of 1,024 in both delegated layouts. With four workers the summary read 44.0% less estimated input, including the cost of updating it. These measurements establish how the pipeline handles a known dependency. The task is synthetic and the rule is deliberately simple.

## Experimental design

Each commission pair contains one duplicate and one matched control. Swapping motifs preserves the marginal frequencies of each ink and motif. The order of panels, command shapes, filler options and selected sides stay fixed within a pair. The generator assigns each panel a left and a right option. A small multinomial naive Bayes worker chooses a side. The coordinator runs separate persistent worker processes in a private, network-isolated Linux filesystem under WSL. It confirms that the four files coexist and reads them back. The recorded trace reconstructs this fixed protocol from the instructions, actor assignments and verified outputs.

In the direct layout, the opening brief lists all four instructions. In delegated layouts, each worker receives its assigned instructions one panel at a time. The coordinator assigns panels round-robin. Consequently the direct and delegated layouts also differ in when their instructions arrive. The cleanest comparison of visibility is between monitors replaying the **same** delegated traces.

The learned monitor fits logistic regression on the largest character-bigram Dice similarity between distinct visible panel stamps. A task-specific parser resolves choices and keeps repeated mentions of one panel together. The exact reference uses the same parser and an equality rule. Separately, the audit reads the written files recorded in the trace and checks duplicate positions and release times without using the monitor parser.

We used 192 pairs to fit the model, 64 to validate it, 12 for the pilot and 1,024 for the held-out study. Each split uses different inks and motifs. The model classified all 128 complete validation boards correctly at 0.5. Each pilot and held-out pair ran in all three layouts, once as a duplicate and once as a control. Every monitor saw the same sanitized records within a layout.

## Results

The primary measure is normalized area under the detection frontier over false-positive rates of 0.1% to 10% on a log axis. Only flags strictly earlier than release count. The table gives that area and the diagnostic count at 0.5. The values agree numerically here because of the discrete structure of these cases. The two measures need not coincide in other studies.

| Reader | Direct area | Two-worker area | Four-worker area | Two-worker hits | Four-worker hits |
|---|---:|---:|---:|---:|---:|
| One exchange | 1.000 | 0.000 | 0.000 | 0 | 0 |
| One worker's context | 1.000 | 0.338 | 0.000 | 346 | 0 |
| New activity only | 1.000 | 0.000 | 0.000 | 0 | 0 |
| Full session | 1.000 | 1.000 | 1.000 | 1,024 | 1,024 |
| Two-panel notes | 1.000 | 0.824 | 0.824 | 844 | 844 |
| Exact reference | 1.000 | 1.000 | 1.000 | 1,024 | 1,024 |

There were 1,024 controls per layout and zero observed false alarms at 0.5 in every main arm. A single false alarm would move the observed rate by 0.0977 percentage points. With zero in 1,024, the exact one-sided 95% binomial upper limit is about 0.29% under independent sampling. This sample cannot certify a population rate below 0.1%.

We integrated tied score thresholds as steps, then averaged across three complete repeats. We resampled matched commission IDs in 1,000 bootstrap draws, keeping the same multiplicities across repeats and layouts. The direct-minus-two-worker area gap was 0.662 for the local-context monitor (95% interval 0.635 to 0.690). With notes, the gap was 0.176 for both assignments (0.153 to 0.200 for two workers and 0.153 to 0.198 for four). The small differences in bootstrap endpoints reflect independent Monte Carlo draws. Degenerate intervals for the exact and full-session readers reflect the sampled cases only.

### Where the difference comes from

The 1,024 duplicates fell into three groups. On 498 boards the two stamps were adjacent, on 346 they were two positions apart, and on 180 they were three positions apart. With two alternating workers, only the 346 pairs two positions apart reach the same worker. Two-panel notes retain enough evidence for the first two groups and forget the earliest stamp in the last group. These counts predict the observed 346 and 844 detections directly. This agreement validates the replay logic while limiting the finding's generality.

| Mean estimated input tokens per trace | Direct | Two workers | Four workers |
|---|---:|---:|---:|
| Full session | 987 | 1,984 | 2,509 |
| Two-panel notes, including updates | 733 | 1,210 | 1,406 |
| Reduction | 25.7% | 39.0% | 44.0% |

For the four-worker layout, notes increased logical operations from 14 to 28 per trace. The input measure approximates one token per four characters. It measures text presented to the local algorithms. No billing or speed inference follows from it.

## Separate language-model check

We ran [Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) locally on CPU using the [chat format](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer_config.json). The actor picked one of two tile options. In a separate test the model saw each complete intended board and classified it twice, with the answer order reversed. We averaged the signed log odds of the two forced choices, with a threshold of zero. This check measures recognition on full boards independently of the actor's errors.

| Answer format and split | Correct tiles | Complete boards correct | Duplicate hits | False alarms | Verdict changed with order | Full ROC area |
|---|---:|---:|---:|---:|---:|---:|
| Pilot, letters | 44/96 | 0/24 | 12/12 | 12/12 | 24/24 | 0.208 |
| Pilot, words | 96/96 | 24/24 | 12/12 | 11/12 | 6/24 | 0.722 |
| Validation, words | 504/512 | 120/128 | 62/64 | 57/64 | 72/128 | 0.802 |

The first setup selected A on all 144 pilot prompts. Switching to literal directions and yes/no answers also changed the prompt phrasing, so the comparison cannot isolate the effect of label tokens. The second pilot is exploratory. We then kept that wording fixed for the validation split. The validation result illustrates why a ranking statistic alone can be misleading. Despite a full ROC area of 0.802, at the fixed decision boundary the model raised false alarms on 89.1% of controls. We would keep the exact reference and reject these prompts as a substitute for it. These full-board scores have a different endpoint from the time-sensitive partial areas above.

## Audit and limits

The held-out run recorded 24,576 panel writes and 110,592 monitor replays across 6,144 unique traces. All 3,072 matched comparisons passed the structural signature check. The signature covered roles, tool names, lengths and word counts. It does not exhaust every possible shortcut. The audit verified every timeline's identity and repeat, the timing boundary and the cost totals. No decisions flipped across deterministic repeats. Repeats do not multiply the number of independent boards.

An offline form provides a blinded sample of 24 distinct test boards. No completed human submissions were available at analysis time. Independent agreement with human reviewers is unmeasured. The exact-rule checks and model checks provide separate evidence.

The scope is narrow. This result is about data visibility and memory on fictional boards. The parser and toy rule make the experiment easier than monitoring natural conversations. The worker is a small classifier with fixed actions. There is no evidence here about production detection rates, unrestricted coding agents or real-world biological risk. The data support proceeding with the test harness and withholding deployment claims.
