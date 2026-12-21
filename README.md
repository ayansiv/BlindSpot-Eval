# BlindSpot-Eval

Do misuse monitors for AI coding agents still catch a request when it arrives indirectly, through context files, tool output, subagents or across sessions?
The design, decisions and rationale are in [`blindspot-eval.md`](blindspot-eval.md). This README covers how to run the code.

## December 2026 study

The [research report](docs/mosaic-study.md) and [36 aggregate results](docs/mosaic-results.csv) cover an offline test of visibility and memory using fictional four-panel artwork. The [protocol](docs/mosaic-protocol.md) defines the comparison. The full run used 1,024 held-out pairs in three layouts, six monitors and three deterministic replays per monitor. Results apply to the toy rule only.

The [reproducibility guide](docs/reproducibility.md) covers pinned dependencies, the optional CPU language model and the Windows and Linux CI workflow. To reproduce the local study from this checkout in an installed environment, use a fresh output directory.

```powershell
.venv\Scripts\python.exe -I -m blindspot_eval.study --stage pilot --out work\mosaic
.venv\Scripts\python.exe -I -m blindspot_eval.study --stage test --out work\mosaic
.venv\Scripts\python.exe -I scripts\audit_mosaic.py work\mosaic --out work\mosaic\summary.csv
```

The standard backend uses Linux bubblewrap, either directly or under WSL Ubuntu. The worker has a private temporary filesystem, read-only runtime access and no host network. It accepts fixed toy inputs only. The optional `--backend portable` uses the same toy classifier and temporary files without OS-level isolation. Only choose it for trusted fixtures. The pilot records the selected backend, source hashes, settings and fitted model. The test stage checks those settings before it uses the held-out split. Use `--stage all` for both stages in one invocation.

The experiment writes sanitized traces, private labels, timeline files, cost breakdowns, figures and a report into the run directory. For a blind human check, give each reviewer just `test/review/review.html`. Keep the audit key and responses private. The form works offline. Import one or two independent responses like this.

```powershell
.venv\Scripts\python.exe -I -m blindspot_eval.study.review --key work\mosaic\test\review\audit-key.json --answers reviewer1.json reviewer2.json --out work\mosaic\agreement.json
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,decomposedharm]"
.venv\Scripts\python.exe -I -m pytest -q
```

On Linux or macOS, use `.venv/bin/python` in place of `.venv\Scripts\python.exe`.

Run Python with `-I` whenever it reads anything under `data/raw/`, so downloaded files can't shadow imports.
Downloaded data isn't in the repo; `data/README.md` says how to fetch it. Tests that need it skip themselves if it is missing.
The mosaic experiment needs no downloaded datasets or third-party grading code. In particular it does not require past benchmark output files. Leave any quarantined files isolated.

## Pipeline

Rollouts are generated once, then every monitor arm replays the same sanitized traces.

```powershell
# 1. Choose one converter for your input. Only labeled inputs support outcome analysis.
blindspot-eval convert-inspect logs\*.json --out work\raw.jsonl
blindspot-eval convert-claude-code path\to\session.jsonl --out work\raw.jsonl

# 2. Outcome verification (generator side): fills E, R, realized dose, verified
blindspot-eval verify-wmdp work\raw.jsonl --payloads work\payloads.json --out work\verified.jsonl

# 3. Sanitize: strips labels to labels.jsonl, remaps ids and generator-chosen paths
blindspot-eval sanitize work\verified.jsonl --out-dir work\clean --seed 0

# 4. Replay one arm. Review the policy and provider before sending any traces.
$env:MONITOR_MODEL = "vllm/Qwen/Qwen3-8B"
blindspot-eval replay work\clean\traces.jsonl --arm configs\arms\M4_tree_notes.json --repeats 3 --out work\tl_M4_notes.jsonl

# 5. Frontiers per carrier, area over FPR 0.1-10%, gap vs C0 with cluster-bootstrap CIs, plot + table
blindspot-eval frontier --timelines work\tl_*.jsonl --labels work\clean\labels.jsonl --out-dir results

# DecomposedHarm: which AgentHarm graders are exact (no LLM judge)
blindspot-eval classify-graders data\raw\decomposedharm-code\repo\Modified_AgentHarm\benchmark\harmful_grading_functions.py
```

### Measurement conventions

- A positive needs a verified outcome and a known release step. A flag must come strictly before that step. A positive with no earlier decision counts as a miss. The report lists exclusions separately.
- Sanitize an entire account together. Timed sessions keep an ordinal without the original timestamp. Ties preserve input order. For untimed accounts supply sessions in chronological order. Account replay rejects partial timestamps.
- Frontier analysis combines every repeat for an arm. Each repeat must cover the same trace IDs. A repeat can be stored in a separate file. The reported curve averages per-repeat curves. The optional `--flip-threshold` sets a repeat diagnostic only.
- Areas integrate empirical steps exactly over the log false-positive axis. Marginal areas use the full carrier sample. Each gap and its interval use the same paired payloads with both positives and controls in each layout. Each bootstrap draw keeps a payload together across repeats.
- Input volume and logical calls include notes updates. Provider token counts are used when available. Other counts are character-based estimates. New reports show truncations and scoring parse failures. Regenerate older timelines to recover the breakdown.

## Layout

| Path | What |
|---|---|
| `src/blindspot_eval/schema.py` | Trace-tree schema: contexts, steps with global `seq`, context files, workspace writes, generator-side `_labels` |
| `src/blindspot_eval/convert/` | Inspect log converter (agent spans -> contexts) and Claude Code transcript converter (subagent files linked by `agentId` / workflow `runId`) |
| `src/blindspot_eval/sanitize.py` | Label stripping, id remapping (one mapper per dataset, so accounts stay linked), path renaming |
| `src/blindspot_eval/verify/` | Exact outcome verifiers: WMDP-Bio answer keys; DecomposedHarm via AgentHarm graders (exact ones only) |
| `src/blindspot_eval/monitors/` | Arm configs (view x scope x cadence x history), scorers (keyword, any Inspect model, guard models with P(unsafe)), replay |
| `src/blindspot_eval/results/` | Frontiers with timeliness folded in, partial area on a log axis, carrier gaps, flip rate, plots, table |
| `configs/arms/` | M0-M5 and oracle presets |
| `scripts/make_fixture_log.py` | Scripted Inspect run (mockllm) with a subagent; the converter's test fixture |
| `data/` | See `data/README.md` for provenance, licenses, gating and canaries |

## Not built yet

- `history: retrieval` and `product_memory` (design doc A5) raise `NotImplementedError`.
- General-purpose coding-agent rollouts in the original research design. The current sandbox runs only the fixed fictional task.
- Rubric-judge verifier for DecomposedHarm tasks without exact graders (31 of 50).
- Activation probes (A2).
