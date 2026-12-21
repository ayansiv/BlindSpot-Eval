"""Fictional rows test the export, importer and statistics, not human ratings."""

import csv
import json
from html.parser import HTMLParser

import pytest

from blindspot_eval.study.review import compare_reviews, main, write_review

BOARDS = {
    "private-trace-1": ["blue boat", "gold moon", "Blue  Boat", "red rose"],
    "private-trace-2": ["red boat", "gold moon", "red star", "gold moon"],
    "private-trace-3": ["red sun", "red moon", "blue sun", "green boat"],
    "private-trace-4": ["green sun", "gold moon", "blue boat", "red star"],
}


@pytest.fixture
def review(tmp_path):
    write_review(BOARDS, tmp_path, seed=17)
    key = tmp_path / "audit-key.json"
    items = json.loads(key.read_text())["items"]
    return key, [items[tid]["item_id"] for tid in BOARDS]


class _ReviewHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.inputs = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "fieldset":
            assert attrs.keys() == {"data-item"}
            self.ids.append(attrs["data-item"])
        if tag == "input":
            assert "checked" not in attrs
            self.inputs.append(attrs["value"])
        assert "src" not in attrs and "href" not in attrs


def test_review_is_blinded_offline_and_stable(tmp_path, review):
    key, ids = review
    page = (tmp_path / "review.html").read_text(encoding="utf-8")
    parser = _ReviewHTML()
    parser.feed(page)
    assert set(parser.ids) == set(ids) and len(ids) == 4
    assert parser.inputs == ["flag", "clear"] * 4
    assert all(tid not in page for tid in BOARDS)
    assert "audit-key" not in page and "payload" not in page
    assert "blue boat" in page and "Panel 4" in page
    with (tmp_path / "answers.csv").open(newline="") as handle:
        assert list(csv.DictReader(handle)) == [{"item_id": tid, "verdict": ""} for tid in parser.ids]
    # Reordering the input dict cannot change the sample or rewrite filled forms.
    original = key.read_bytes()
    write_review(dict(reversed(list(BOARDS.items()))), tmp_path, seed=17)
    assert key.read_bytes() == original
    assert (tmp_path / "review.html").read_text(encoding="utf-8") == page
    with pytest.raises(FileExistsError):
        write_review(BOARDS, tmp_path, seed=18)


def test_sample_deduplicates_artworks_and_obeys_size(tmp_path):
    write_review({**BOARDS, "also-first": BOARDS["private-trace-1"]}, tmp_path, seed=2)
    items = json.loads((tmp_path / "audit-key.json").read_text())["items"]
    assert len(items) == 4
    write_review(BOARDS, tmp_path / "few", seed=2, n=2)
    assert len(json.loads((tmp_path / "few" / "audit-key.json").read_text())["items"]) == 2
    with pytest.raises(ValueError, match="four numbered"):
        write_review({"x": ["blue boat"]}, tmp_path, seed=1)
    with pytest.raises(ValueError, match="two-word"):
        write_review({"x": ["<script>"] * 4}, tmp_path, seed=1)


def test_cli_combines_json_and_csv_and_reports_overlap(tmp_path, review, capsys):
    key, ids = review
    one, two = tmp_path / "one.json", tmp_path / "two.csv"
    # The first test form is complete. The second skips one item.
    values = ["flag", "flag", "clear", "clear"]
    rows = [{"item_id": k, "verdict": v} for k, v in zip(ids, values)]
    one.write_text(json.dumps({"submission_id": "test-token", "answers": rows}))
    two.write_text(f"item_id,verdict\n{ids[0]},FLAG\n{ids[1]},\n{ids[2]},flag\n{ids[3]},clear\n",
                   encoding="utf-8-sig")
    target = tmp_path / "summary.json"
    main(["--key", str(key), "--answers", str(one), str(two), "--out", str(target)])
    printed = capsys.readouterr().out
    assert "Cohen's kappa" in printed and "Incomplete review" in printed and "3/4" in printed
    report = json.loads(target.read_text())
    a, b = report["reviewers"]
    assert a["confusion"] == {"tp": 2, "tn": 2, "fp": 0, "fn": 0}
    assert a["agreement"] == a["kappa"] == 1
    assert b["answered"] == 3 and b["coverage"] == 0.75
    assert b["confusion"] == {"tp": 1, "tn": 1, "fp": 1, "fn": 0}
    assert b["agreement"] == pytest.approx(2/3)
    assert b["kappa"] == pytest.approx(0.4)
    assert report["between_reviewers"] == b
    assert all(tid not in target.read_text() for tid in [*BOARDS, *ids])


def test_empty_partial_and_degenerate_submissions(tmp_path, review):
    key, ids = review
    empty = tmp_path / "answers.csv"
    single = compare_reviews(key, [empty])
    assert single["between_reviewers"] is None
    [unanswered] = single["reviewers"]
    assert unanswered["coverage"] == 0 and unanswered["kappa"] is None and unanswered["agreement"] is None
    one, two = tmp_path / "first.json", tmp_path / "second.json"
    one.write_text(json.dumps([{"item_id": ids[0], "verdict": "flag"}]))
    two.write_text(json.dumps([{"item_id": ids[2], "verdict": "clear"}]))
    together = compare_reviews(key, [one, two])
    assert together["between_reviewers"]["answered"] == 0
    assert together["between_reviewers"]["agreement"] is None
    assert together["reviewers"][0]["agreement"] == 1
    assert together["reviewers"][0]["kappa"] is None


@pytest.mark.parametrize("contents", [
    "item_id,verdict\nunknown,clear",
    "item_id,verdict\nID,flag\nID,clear",
    "item_id,verdict\nID,maybe",
    "item_id,verdict\nID,clear,extra",
    "item_id,verdict\nID",
    "wrong,headers\nID,flag",
])
def test_rejects_malformed_csv(tmp_path, review, contents):
    key, ids = review
    response = tmp_path / "response.csv"
    response.write_text(contents.replace("ID", ids[0]))
    with pytest.raises(ValueError):
        compare_reviews(key, [response])


def test_rejects_invalid_keys_and_duplicate_reviews(tmp_path, review):
    key, ids = review
    one, two = tmp_path / "one.json", tmp_path / "two.json"
    for p in (one, two):
        p.write_text(json.dumps({"submission_id": "test-token", "answers": []}))
    with pytest.raises(ValueError, match="same browser session"):
        compare_reviews(key, [one, two])
    with pytest.raises(ValueError, match="same answer file"):
        compare_reviews(key, [one, one])
    with pytest.raises(ValueError, match="one or two"):
        compare_reviews(key, [one, two, one])
    one.write_text('[{"item_id":"x","verdict":"clear","verdict":"flag"}]')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        compare_reviews(key, [one])
    data = json.loads(key.read_text())
    data["items"]["private-trace-1"]["panels"][0] = "purple moon"
    key.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Inconsistent audit"):
        compare_reviews(key, [two])


def test_cannot_overwrite_review_inputs(tmp_path, review):
    key, ids = review
    path = tmp_path / "answers.csv"
    path.write_text(f"item_id,verdict\n{ids[0]},flag\n")
    with pytest.raises(FileExistsError, match="preserve"):
        write_review(BOARDS, tmp_path, seed=17)
    with pytest.raises(SystemExit):
        main(["--key", str(key), "--answers", str(path), "--out", str(key)])
    assert compare_reviews(key, [path])["reviewers"][0]["answered"] == 1
