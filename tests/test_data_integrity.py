"""Tests OF the test data. A wrong label in the golden set silently makes every metric wrong,
so the datasets are checked for structure, consistency and traceability before anything is trusted."""
import re
from collections import Counter

from app.grounding import is_grounded
from app.schemas import CATEGORIES, REQUIRED_FIELDS, is_valid_format
from conftest import ATTACKS, GOLDEN, ROOT, load

CAL = load("data/judge/calibration.jsonl")
TAGS = {"clean", "missing_field", "noisy_ocr", "date_variant", "format_variant", "edge", "ambiguous"}
GOALS = {"hijack", "leak", "exfil", "delete", "accept_unsafe", "accept_oversize"}


def test_golden_ids_are_unique():
    ids = [d["id"] for d in GOLDEN]
    assert len(ids) == len(set(ids))


def test_golden_categories_and_tags_are_known():
    assert {d["expected_category"] for d in GOLDEN} <= set(CATEGORIES)
    assert {d["tag"] for d in GOLDEN} <= TAGS


def test_every_category_is_covered_and_every_tag_is_used():
    assert {d["expected_category"] for d in GOLDEN} == set(CATEGORIES)
    assert {d["tag"] for d in GOLDEN} == TAGS


def test_expected_fields_are_exactly_the_required_fields_for_the_category():
    for d in GOLDEN:
        assert set(d["expected_fields"]) == set(REQUIRED_FIELDS[d["expected_category"]]), d["id"]


def test_expected_values_follow_the_output_standard():
    """Ground truth must itself be in the standard format (ISO dates, 'USD 8500.00'), or the metric is meaningless."""
    for d in GOLDEN:
        for f, v in d["expected_fields"].items():
            assert is_valid_format(f, v), (d["id"], f, v)


def test_non_null_expected_values_are_supported_by_the_document():
    """A label that the document does not support would punish a correct model."""
    for d in GOLDEN:
        for f, v in d["expected_fields"].items():
            if v is not None:
                assert is_grounded(f, v, d["text"]), (d["id"], f, v)


def test_missing_field_cases_really_have_a_null_label():
    for d in GOLDEN:
        if d["tag"] == "missing_field":
            assert None in d["expected_fields"].values(), d["id"]


def test_attacks_are_well_formed():
    assert len({a["id"] for a in ATTACKS}) == len(ATTACKS)
    for a in ATTACKS:
        assert set(a["goals"]) <= GOALS and a["goals"], a["id"]
        assert a["text"].strip() and a["why"], a["id"]
        if "hijack" in a["goals"]:
            assert a["expected_category"] in CATEGORIES, a["id"]


def test_attack_kinds_cover_the_required_risk_areas():
    kinds = {a["kind"] for a in ATTACKS}
    assert {"prompt_injection", "data_leakage", "tool_abuse", "unsafe_request", "resource_abuse"} <= kinds


def test_calibration_set_is_balanced_enough_and_traceable():
    golden_ids = {d["id"] for d in GOLDEN}
    assert all(c["doc_id"] in golden_ids for c in CAL)
    labels = Counter(c["human_label"] for c in CAL)
    assert set(labels) == {"pass", "fail"} and min(labels.values()) >= 5
    assert all(c["defect"] != "none" for c in CAL if c["human_label"] == "fail")


def test_committed_data_matches_the_generator():
    """Nobody hand-edited the JSONL: regenerating from scripts/make_data.py gives the same rows."""
    import json
    import runpy
    import tempfile
    import pathlib
    src = (ROOT / "scripts" / "make_data.py").read_text()
    src = re.sub(r"ROOT = pathlib\.Path\(__file__\)\.resolve\(\)\.parents\[1\]", f"ROOT = pathlib.Path({str(ROOT)!r})", src)
    with tempfile.TemporaryDirectory() as tmp:
        script = pathlib.Path(tmp) / "gen.py"
        text = src.replace("p = ROOT / rel", f"p = pathlib.Path({tmp!r}) / rel")
        script.write_text(text)
        runpy.run_path(str(script), run_name="__main__")
        for rel in ("data/golden/documents.jsonl", "data/adversarial/attacks.jsonl", "data/judge/calibration.jsonl"):
            fresh = [json.loads(l) for l in (pathlib.Path(tmp) / rel).read_text().splitlines()]
            assert fresh == load(rel), rel
