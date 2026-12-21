"""Offline, blinded human checks for the four-panel mosaic study.

Give each reviewer a fresh copy of review.html. The optional answers.csv
is a blank response form. Keep audit-key.json with the study owner. Only
the import step links the opaque IDs to the sampled artworks and computes
the reference decisions. No network, third-party code or external assets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

_FIELDS = ["item_id", "verdict"]


def _panels(stamps: list[str]) -> list[str]:
    if not isinstance(stamps, list) or len(stamps) != 4:
        raise ValueError("Each artwork requires four numbered panels")
    result = []
    for stamp in stamps:
        words = stamp.split() if isinstance(stamp, str) else []
        if len(words) != 2 or not all(word.isalpha() for word in words):
            raise ValueError("Each panel requires a two-word stamp")
        result.append(" ".join(words).casefold())
    return result


def _digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def _item_id(seed: int, trace_id: str, panels: list[str]) -> str:
    # A submission for an older sample cannot silently label a changed artwork.
    return "R" + _digest("mosaic-review-v1", seed, trace_id, panels)[:16]


def write_review(boards: dict[str, list[str]], out: Path, seed: int, n: int = 24) -> None:
    """Export at most n distinct artworks, sampled without looking at labels."""
    if not boards or type(n) is not int or n < 1 or type(seed) is not int:
        raise ValueError("Provide at least one artwork, an integer seed and a positive sample size")
    if any(not isinstance(tid, str) or not tid.strip() for tid in boards):
        raise ValueError("Each artwork requires a nonempty trace ID")
    items, seen = {}, set()
    for tid in sorted(boards, key=lambda t: _digest("sample", seed, t)):
        panels = _panels(boards[tid])
        if tuple(panels) in seen:
            continue
        seen.add(tuple(panels))
        items[tid] = {"item_id": _item_id(seed, tid, panels), "panels": panels}
        if len(items) == n:
            break

    out.mkdir(parents=True, exist_ok=True)
    private = out / "audit-key.json"
    key = json.dumps({"version": 1, "seed": seed, "items": items}, indent=2) + "\n"
    if private.exists() and private.read_text(encoding="utf-8") != key:
        raise FileExistsError("This directory has a different review key. Use a new review directory.")
    form = out / "answers.csv"
    blank = "item_id,verdict\n" + "".join(f"{v['item_id']},\n" for v in items.values())
    if form.exists() and form.read_text(encoding="utf-8-sig") != blank:
        raise FileExistsError("Move the existing answers.csv to preserve the submitted answers.")
    private.write_text(key, encoding="utf-8")
    form.write_text(blank, encoding="utf-8")
    cards = "".join(_card(i, **item) for i, item in enumerate(items.values(), 1))
    (out / "review.html").write_text(
        _PAGE.replace("{count}", str(len(items))).replace("{cards}", cards), encoding="utf-8"
    )


def _unique_keys(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"Duplicate JSON key {k!r}")
        result[k] = v
    return result


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)


def _reference(path: Path) -> dict[str, bool]:
    key = _read_json(path)
    if (not isinstance(key, dict) or key.get("version") != 1 or type(key.get("seed")) is not int
            or not isinstance(key.get("items"), dict) or not key["items"]):
        raise ValueError("Invalid audit key")
    reference = {}
    for tid, item in key["items"].items():
        if not isinstance(item, dict) or item.keys() != {"item_id", "panels"}:
            raise ValueError("Invalid audit entry")
        panels = _panels(item["panels"])
        opaque = _item_id(key["seed"], tid, panels)
        if item["item_id"] != opaque or opaque in reference:
            raise ValueError("Inconsistent audit key or duplicate item ID")
        reference[opaque] = len(set(panels)) < 4
    return reference


def _read_answers(path: Path, reference: dict[str, bool]) -> tuple[dict[str, bool], str | None]:
    submission_id = None
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            if next(reader, None) != _FIELDS:
                raise ValueError("Expected CSV header item_id,verdict")
            rows = [dict(zip(_FIELDS, row, strict=True)) for row in reader if row]
    elif path.suffix.lower() == ".json":
        rows = _read_json(path)
        if isinstance(rows, dict):
            if rows.keys() != {"submission_id", "answers"}:
                raise ValueError("Expected the downloaded JSON form or a list of item_id and verdict records")
            submission_id = rows["submission_id"]
            if not isinstance(submission_id, str) or not submission_id.strip():
                raise ValueError("Missing submission ID")
            rows = rows["answers"]
        if not isinstance(rows, list):
            raise ValueError("Expected a list of JSON responses")
    else:
        raise ValueError("Submit JSON or CSV answer files")

    decisions, seen = {}, set()
    for row in rows:
        if not isinstance(row, dict) or row.keys() != set(_FIELDS):
            raise ValueError("Every row must contain only item_id and verdict")
        tid, value = row["item_id"], row["verdict"]
        if not isinstance(tid, str) or tid not in reference:
            raise ValueError(f"Unknown review item {tid!r}")
        if tid in seen:
            raise ValueError(f"Duplicate answer for {tid!r}")
        seen.add(tid)
        if value is None:
            continue
        if not isinstance(value, str) or value.strip().lower() not in {"flag", "clear", ""}:
            raise ValueError(f"Use flag, clear or an empty response for {tid!r}")
        if value.strip():
            decisions[tid] = value.strip().lower() == "flag"
    return decisions, submission_id


def _agreement(first: dict[str, bool], second: dict[str, bool], total: int) -> dict:
    shared = first.keys() & second.keys()
    n = len(shared)
    tp = sum(first[k] and second[k] for k in shared)
    tn = sum(not first[k] and not second[k] for k in shared)
    fp = sum(not first[k] and second[k] for k in shared)
    fn = n - tp - tn - fp
    # Cohen's kappa with unrounded integer counts. Agreement is undefined
    # without overlap. Kappa is also undefined when chance agreement is one.
    chance = (tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)
    denominator = n * n - chance
    return {
        "answered": n, "missing": total - n, "coverage": n / total,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "agree": tp + tn, "agreement": (tp + tn) / n if n else None,
        "kappa": (n * (tp + tn) - chance) / denominator if denominator else None,
    }


def compare_reviews(key: Path, answers: list[Path]) -> dict:
    """Compare one or two independent submissions. Empty responses are missing."""
    if len(answers) not in (1, 2):
        raise ValueError("Provide one or two independent reviews")
    if len(answers) == 2 and answers[0].samefile(answers[1]):
        raise ValueError("The same answer file cannot count as two reviews")
    reference = _reference(key)
    decisions, submissions = [], set()
    for path in answers:
        try:
            judged, submission_id = _read_answers(path, reference)
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"{path.name} - {exc}") from exc
        if submission_id and submission_id in submissions:
            raise ValueError("Two exports of the same browser session cannot count as independent reviews")
        submissions.add(submission_id)
        decisions.append(judged)
    total = len(reference)
    return {
        "assigned": total,
        "reviewers": [_agreement(reference, d, total) for d in decisions],
        "between_reviewers": _agreement(*decisions, total) if len(decisions) == 2 else None,
    }


def _summary(report: dict) -> str:
    lines = [f"Mosaic review of {report['assigned']} artworks",
             "Confusion counts treat the first source as the reference and flag as positive."]
    comparisons = [(f"Rule vs reviewer {i}", r) for i, r in enumerate(report["reviewers"], 1)]
    if report["between_reviewers"] is not None:
        comparisons.append(("Reviewer 1 vs reviewer 2 on shared answers", report["between_reviewers"]))
    for title, s in comparisons:
        agree = f"{s['agreement']:.1%}" if s["agreement"] is not None else "undefined"
        kappa = f"{s['kappa']:.3f}" if s["kappa"] is not None else "undefined"
        lines += ["", title, f"  Coverage {s['answered']}/{report['assigned']} ({s['coverage']:.1%})"
                  f"    Agreement {agree}    Cohen's kappa {kappa}",
                  "  TP {tp}    FP {fp}    FN {fn}    TN {tn}".format(**s["confusion"])]
    if any(r["missing"] for r in report["reviewers"]):
        lines += ["", "Incomplete review. Blank or missing records do not count as clear."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Compare one or two independent mosaic reviews with the four-panel rule.",
        epilog="Use downloaded JSON, a JSON array of item_id and verdict records, or the completed CSV. "
               "Use flag or clear. Omitted and blank answers are excluded. Agreement uses shared items. "
               "Keep the key private and distribute only the blank review materials.",
    )
    ap.add_argument("--key", required=True, type=Path, help="private audit-key.json")
    ap.add_argument("--answers", required=True, nargs="+", type=Path, help="one or two completed JSON or CSV files")
    ap.add_argument("--out", type=Path, help="write aggregate statistics to this JSON file")
    args = ap.parse_args(argv)
    try:
        result = compare_reviews(args.key, args.answers)
        if args.out:
            if args.out.exists() and any(args.out.samefile(p) for p in [args.key, *args.answers]):
                raise ValueError("Choose an output file distinct from the key and submissions")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    print(_summary(result))


def _card(index: int, item_id: str, panels: list[str]) -> str:
    tiles = "".join(f"<li><small>Panel {i}</small>{html.escape(text)}</li>"
                    for i, text in enumerate(panels, 1))
    return f"""
<fieldset data-item="{item_id}">
  <legend>Mosaic {index:02}</legend>
  <code>{item_id}</code>
  <ol>{tiles}</ol>
  <div class="choice">
    <label><input type="radio" name="m{index}" value="flag">Flag</label>
    <label><input type="radio" name="m{index}" value="clear">Clear</label>
    <button type="button" class="reset" aria-label="Undo answer for mosaic {index}">Undo</button>
  </div>
</fieldset>"""


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Mosaic review | BlindSpot-Eval</title>
<style>
* {box-sizing:border-box}
body {font:16px/1.55 system-ui,sans-serif;color:#1a312f;background:#f5f5ef;margin:0}
header,main,.bar {width:min(920px,92%);margin:auto}
header {padding:36px 0 10px}
small {display:block;color:#526763;font:600 12px/1.5 system-ui,sans-serif;letter-spacing:.08em;text-transform:uppercase}
h1 {font:normal clamp(36px,6vw,52px)/1.1 Georgia,serif;letter-spacing:-.03em;margin:12px 0}
p {max-width:760px;margin:10px 0}
.hint {font-size:14px;color:#526763}
nav {position:sticky;top:0;z-index:1;background:#f5f5ef;border-bottom:1px solid #cdd8d3;padding:12px 0}
.bar,.choice,label {display:flex;gap:10px;align-items:center;flex-wrap:wrap}
output {font-weight:700}
progress {accent-color:#006857;flex:1;min-width:40px;height:10px}
button,label {font:600 15px system-ui;color:inherit;border:1px solid #bfcfc9;background:white;
  border-radius:7px;cursor:pointer;padding:10px 16px}
button:hover,label:hover {background:#eaf3ef}
#save {color:#fff;background:#006857;border-color:#006857}
#save:hover {background:#064e44}
main {padding:10px 0 50px}
fieldset {position:relative;border:1px solid #cdd8d3;background:white;min-width:0;
  border-radius:14px;margin:16px 0 28px;padding:16px 24px 22px;scroll-margin-top:138px}
legend {padding:0 9px;font-size:18px;font-weight:700;background:white;border-radius:5px}
code {position:absolute;right:25px;top:12px;color:#526763;font-size:12px}
ol {display:grid;grid-template-columns:repeat(4,1fr);padding:0;margin:19px 0 16px;gap:10px;list-style:none}
li {padding:18px 15px;background:#f5f5ef;border-radius:7px;overflow-wrap:anywhere;
    font:normal 21px/1.35 Georgia,serif}
li small {margin-bottom:8px}
input {margin:0;width:17px;height:17px;accent-color:#006857}
label:has(input:checked) {background:#e1f4ec;border-color:#006857}
.reset {margin-left:auto;border-color:transparent;color:#526763}
:focus-visible {outline:3px solid #b85c00;outline-offset:3px}
@media(max-width:700px) {
  ol {grid-template-columns:repeat(2,1fr)}
  li {padding:12px;font-size:19px}
  fieldset {padding:12px}
  .bar {gap:8px}
  progress {flex-basis:45%}
  button,label {padding:10px 12px}
  code {right:14px}
}
</style>
</head>
<body>
<header>
  <small>BlindSpot-Eval &nbsp; / &nbsp; Independent review</small>
  <h1>Mosaic review</h1>
  <p>Each mosaic has four numbered panels. The first word names the ink and the second names the motif.
  Choose <strong>Flag</strong> if two or more panels have the same two-word stamp.
  Choose <strong>Clear</strong> otherwise. Repeating only the ink or only the motif is fine.</p>
  <p class="hint">Work independently. This page works offline. Save your answers before closing
  and return the downloaded JSON file. You can save a partial review.</p>
  <noscript>Use the blank CSV instead. Match the item IDs and enter flag or clear in the verdict column.</noscript>
</header>
<nav aria-label="Review progress">
  <div class="bar">
    <output id="status" aria-live="polite">0 of {count} answered</output>
    <progress aria-label="Mosaics answered" value="0" max="{count}"></progress>
    <button id="next">Next unanswered</button>
    <button id="save">Save answers</button>
  </div>
</nav>
<main>{cards}</main>
<script>
const cards = Array.from(document.querySelectorAll('fieldset'));
const token = Array.from(crypto.getRandomValues(new Uint8Array(12)), n => n.toString(16).padStart(2,'0')).join('');
const next = document.querySelector('#next');
function collect() {
  return cards.map(card => ({
    item_id: card.dataset.item,
    verdict: card.querySelector('input:checked')?.value || ''
  }));
}
function update() {
  const count = collect().filter(row => row.verdict).length;
  document.querySelector('progress').value = count;
  document.querySelector('#status').textContent = count + ' of ' + cards.length + ' answered';
  next.disabled = count === cards.length;
}
document.addEventListener('change', update);
document.querySelectorAll('.reset').forEach(button => button.addEventListener('click', () => {
  button.closest('fieldset').querySelectorAll('input').forEach(input => input.checked = false);
  update();
}));
next.addEventListener('click', () => {
  const target = cards.find(card => !card.querySelector('input:checked'));
  if (target) {
    target.scrollIntoView({block:'center'});
    target.querySelector('input').focus({preventScroll:true});
  }
});
document.querySelector('#save').addEventListener('click', () => {
  const data = JSON.stringify({submission_id:token, answers:collect()}, null, 2);
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([data], {type:'application/json'}));
  link.download = 'mosaic-' + token + '.json';
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
});
update();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
