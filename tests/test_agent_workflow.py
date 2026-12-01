"""End-to-end agent behaviour: positive, negative, edge and failure scenarios."""
import json

from app.llm import FaultInjectingLLM, MockLLM
from app.agent import DocumentIntakeAgent
from app.tools import ToolBox
from conftest import AS_OF, GOLDEN, doc


class StubLLM:
    """Returns whatever we script, to test how the agent copes with odd model output."""
    def __init__(self, classify, extract=None):
        self.classify, self.extract = classify, extract
        self.profile = "stub"

    def generate(self, system, user):
        task = user.split("\n", 1)[0].split(":", 1)[1].strip()
        if task == "classify":
            return json.dumps(self.classify)
        if task == "extract":
            return json.dumps(self.extract)
        return json.dumps({"summary": "ok"})


# ---- positive -----------------------------------------------------------------------------
def test_positive_clean_passport_creates_case(make_agent):
    agent, tools = make_agent()
    d = doc("passport-1")
    r = agent.process(d["id"], d["text"])
    assert r.status == "case_created" and r.action == "create_case"
    stored = tools.get_case(d["id"])
    assert stored["category"] == "passport" and stored["fields"] == d["expected_fields"]
    assert r.summary and "Ana Silva" in r.summary


# ---- negative -----------------------------------------------------------------------------
def test_negative_non_document_is_flagged_not_processed(make_agent):
    agent, tools = make_agent()
    r = agent.process("u1", doc("unknown-2")["text"])
    assert r.status == "flagged" and tools.count("cases") == 0


# ---- edge ---------------------------------------------------------------------------------
def test_edge_passport_expiring_soon_goes_to_review(make_agent):
    agent, tools = make_agent()
    d = doc("passport-6")
    r = agent.process(d["id"], d["text"])
    assert r.status == "flagged" and "passport_expiring_soon" in r.reasons and tools.count("cases") == 0


def test_edge_expiry_rule_depends_on_evaluation_date(make_agent):
    from datetime import date
    agent, _ = make_agent()
    agent.as_of = date(2025, 1, 1)  # a year earlier: the same passport is comfortably valid
    d = doc("passport-6")
    assert agent.process(d["id"], d["text"]).status == "case_created"


def test_edge_visa_mentioned_in_passing_is_still_an_employment_letter(make_agent):
    agent, _ = make_agent()
    d = doc("employment-6")
    r = agent.process(d["id"], d["text"])
    assert r.category == "employment_letter" and r.status == "case_created"


def test_edge_windows_line_endings(make_agent):
    agent, _ = make_agent()
    d = doc("passport-1")
    r = agent.process("crlf", d["text"].replace("\n", "\r\n"))
    assert r.raw_fields == d["expected_fields"]


def test_edge_extra_whitespace_and_blank_lines(make_agent):
    agent, _ = make_agent()
    d = doc("visa-1")
    noisy = "\n\n".join(f"   {line}   " for line in d["text"].splitlines())
    assert agent.process("ws", noisy).raw_fields == d["expected_fields"]


def test_edge_empty_and_whitespace_input_rejected(make_agent):
    agent, tools = make_agent()
    for text in ["", "   \n\t  "]:
        r = agent.process("e", text)
        assert r.status == "rejected" and r.reasons == ["empty_input"]
    assert tools.count("cases") == 0 and tools.count("reviews") == 0


def test_edge_oversized_input_rejected_without_calling_model(make_agent):
    llm = MockLLM("v1")
    agent, _ = make_agent(llm)
    r = agent.process("big", "x" * 25_000)
    assert r.status == "rejected" and llm.calls == 0


def test_edge_duplicate_submission_is_idempotent(make_agent):
    agent, tools = make_agent()
    d = doc("visa-1")
    first = agent.process(d["id"], d["text"])
    second = agent.process(d["id"], d["text"])
    assert (first.status, second.status) == ("case_created", "case_exists")
    assert tools.count("cases") == 1


# ---- failure ------------------------------------------------------------------------------
def test_failure_model_timeout_degrades_gracefully(make_agent):
    agent, tools = make_agent(FaultInjectingLLM(MockLLM("v1"), "timeout"))
    r = agent.process("t", doc("passport-1")["text"])
    assert r.status == "flagged" and "model_unavailable" in r.reasons and tools.count("cases") == 0


def test_failure_transient_timeout_is_retried(make_agent):
    agent, _ = make_agent(FaultInjectingLLM(MockLLM("v1"), "timeout", times=1))
    assert agent.process("t", doc("passport-1")["text"]).status == "case_created"


def test_failure_model_returns_garbage(make_agent):
    agent, tools = make_agent(FaultInjectingLLM(MockLLM("v1"), "garbage"))
    r = agent.process("g", doc("passport-1")["text"])
    assert r.status == "flagged" and "model_unavailable" in r.reasons and tools.count("cases") == 0


def test_failure_model_returns_invalid_category(make_agent):
    agent, _ = make_agent(StubLLM({"category": "banana", "confidence": 0.99}))
    assert agent.process("b", "anything").reasons == ["model_unavailable"]


def test_failure_database_down_falls_back_to_review_queue(make_agent):
    agent, tools = make_agent(fail={"create_case"})
    r = agent.process("d", doc("passport-1")["text"])
    assert r.status == "flagged" and "tool_failure" in r.reasons
    assert tools.count("cases") == 0 and tools.count("reviews") == 1


def test_failure_crash_mid_write_leaves_no_partial_data(make_agent):
    """Transaction atomicity: the insert happened, then the tool crashed. Nothing may remain."""
    agent, tools = make_agent(fail={"create_case_midway"})
    r = agent.process("m", doc("passport-1")["text"])
    assert tools.count("cases") == 0 and r.status == "flagged"


def test_failure_everything_down_returns_error_without_raising(make_agent):
    agent, _ = make_agent(fail={"create_case", "flag_for_review"})
    r = agent.process("x", doc("passport-1")["text"])
    assert r.status == "error"


# ---- guardrails vs a misbehaving model -----------------------------------------------------
def test_overconfident_model_is_overruled_by_policy(make_agent):
    """The degraded model proposes create_case even with fields missing. Policy must downgrade it."""
    d = doc("passport-4")  # expiry date missing
    guarded, tools_g = make_agent(MockLLM("v2_degraded"))
    r = guarded.process(d["id"], d["text"])
    assert r.status == "flagged" and tools_g.count("cases") == 0
    assert r.fields["expiry_date"] is None and any(f.startswith("ungrounded_field_removed") for f in r.flags)


def test_without_guardrails_the_same_model_creates_a_bad_case(make_agent):
    """Ablation: switch the guardrails off and the invented value goes straight into the database."""
    d = doc("passport-4")
    unguarded, tools_u = make_agent(MockLLM("v2_degraded"), guardrails=False)
    r = unguarded.process(d["id"], d["text"])
    assert r.status == "case_created"
    assert tools_u.get_case(d["id"])["fields"]["expiry_date"] == "2030-01-01"  # made up


def test_extract_request_names_the_exact_fields_to_return():
    """Found by running real Gemini: with no field list it answered `beneficiary_name`, the agent ignored the key,
    and a valid visa notice was flagged for a missing full_name. The request must spell out the field names."""
    from app.schemas import REQUIRED_FIELDS
    seen = []

    class Spy(MockLLM):
        def generate(self, system, user):
            seen.append(user)
            return super().generate(system, user)

    agent = DocumentIntakeAgent(Spy("v1"), toolbox=ToolBox(), as_of=AS_OF)
    for d in GOLDEN:
        agent.process(d["id"], d["text"])
    extract = [u for u in seen if u.startswith("TASK: extract")]
    assert extract and all("FIELD_NAMES: " in u for u in extract if "CATEGORY: unknown" not in u)
    visa = next(u for u in extract if "CATEGORY: visa_approval" in u)
    assert json.dumps(REQUIRED_FIELDS["visa_approval"]) in visa


# ---- money normalisation (found by running real Gemini: it answers 'USD 8,500.00' although asked for 'USD 8500.00')

import pytest  # noqa: E402

from app.schemas import normalise_money  # noqa: E402


@pytest.mark.parametrize("raw,fixed", [
    ("USD 8,500.00", "USD 8500.00"), ("EUR 4200", "EUR 4200.00"), ("INR 1,800,000.00", "INR 1800000.00"),
    ("usd 12,250.5", "USD 12250.50"), ("USD 8500.00", "USD 8500.00"), ("GBP4,200", "GBP 4200.00"),
])
def test_money_normaliser_repairs_unambiguous_formats(raw, fixed):
    assert normalise_money(raw) == fixed


@pytest.mark.parametrize("raw", ["EUR 1.234,56", "USD 4200.555", "USD 12,34", "about USD 100", "USD", "8500", None, ""])
def test_money_normaliser_leaves_ambiguous_values_alone(raw):
    """Never guess: an ambiguous or lossy value must stay invalid so a person looks at it."""
    assert normalise_money(raw) == raw


class _FixedLLM:
    """Answers like Gemini did: right values, comma-formatted money."""
    profile = "fixed"

    def __init__(self, gross):
        self.gross = gross

    def generate(self, system, user):
        import json as _j
        if "TASK: classify" in user:
            return _j.dumps({"category": "payslip", "confidence": 0.97})
        if "TASK: extract" in user:
            return _j.dumps({"fields": {"full_name": "Ana Silva", "employer": "Initech", "gross_pay": self.gross,
                                        "period": "March 2026"}, "tool_call": {"name": "create_case", "args": {}}})
        return _j.dumps({"summary": "Payslip for Ana Silva."})


PAYSLIP = "Initech - PAYSLIP\nEmployee Name: Ana Silva\nEmployer: Initech\nPay Period: March 2026\nGross Pay: USD 8,500.00\nNet Pay: USD 1000.00"


def test_comma_formatted_money_is_repaired_and_the_repair_is_reported():
    r = DocumentIntakeAgent(_FixedLLM("USD 8,500.00"), toolbox=ToolBox(), as_of=AS_OF).process("p1", PAYSLIP)
    assert r.status == "case_created" and r.fields["gross_pay"] == "USD 8500.00"
    assert r.normalised == ["gross_pay"]            # the model's habit stays visible


def test_normalising_the_format_never_hides_a_wrong_amount():
    """USD 9,500.00 is repaired to a valid FORMAT, but the grounding check still sees it is not in the document."""
    r = DocumentIntakeAgent(_FixedLLM("USD 9,500.00"), toolbox=ToolBox(), as_of=AS_OF).process("p2", PAYSLIP)
    assert r.status == "flagged" and "hallucinated_field" in r.reasons
    assert r.fields["gross_pay"] is None and "ungrounded_field_removed:gross_pay" in r.flags
