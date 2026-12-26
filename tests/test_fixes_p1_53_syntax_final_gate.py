"""P1-53: syntax-error final hard rejection + metadata acceptance blocking.

Locks in:
  - analyze_file / hc_ifc_run report compile() SyntaxError with exact line;
  - hard cap / exhausted nudge / low time with unresolved syntax returns stop
    and writes syntax_final_rejected=1 (never plan_only_final_accepted);
  - cleared hc_pass and BIT_HC on rejection;
  - contract.json / truth_check.json / hardchecks.json carry the syntax
    defect/blocked flag and hc_gate cannot set hc_pass while syntax is broken;
  - generic non-IFC final syntax gate gives bounded nudges then rejects.
"""
import asyncio
import json
import os
import sys
import types

os.environ.setdefault("MODEL_NAME", "deepseek-ai/DeepSeek-V3.2")
os.environ.setdefault("MODEL_BASE_URL", "https://example.invalid/v1")
os.environ.setdefault("MODEL_API_KEY", "dummy")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import serve  # noqa: E402

_probe_ns = {"__name__": "p1_53_probe_test", "__file__": os.path.join(ROOT, "probe.py")}
exec(compile(serve.HC_PROBE_PY, "hc_probe.py", "exec"), _probe_ns)  # noqa: S102
analyze_file = _probe_ns["analyze_file"]

PLAN = "Good progress! Let me fix the remaining items."
BAD = "def main():\n    x = 1\n      y = 2\n"


def _agent(syntax_text=BAD, *, left=600, ifc=True):
    a = serve.Agent.__new__(serve.Agent)
    a.messages = []
    a.finish_margin = 60
    a.hc_snapshot = None
    a.hc_probe = None
    a.hc_last = None
    a.hc_round = 1
    a.hc_pass = False
    a.hc_log = []
    a.hc_last_round = None
    a.hc_defer_repair = False
    a.hc_defer_waiting_model = False
    a.hc_defer_digest = ""
    a.conv_cap = 30
    a.conv_rounds = 0
    a.conv_trigger = "soft"
    a.conv_hard_trigger = ""
    a.convergence = True
    a.verify_fails = 0
    a.cum_prompt_tokens = 0
    a.cum_completion_tokens = 0
    a.total_tokens = 0
    a.bits = 0
    a.ledger = None
    a._da_cache = {}
    a.hc_corpus = {}
    a.hc_corpus_done = True
    a._ifc_selfstop_nudges = 0
    a._ifc_selfstop_digest = ""
    a._ifc_selfstop_digest_prev = ""
    a._ifc_selfstop_digest_now = ""
    a._ifc_selfstop_digest_changed = None
    a._ifc_selfstop_outcome = ""
    a._ifc_selfstop_issues = []
    a._ifc_selfstop_probe = {}
    a._incomplete_final_nudges = 0
    a._cap_finish_nudges = 0
    a._plan_only_final_accepted = False
    a._plan_only_final_accepted_probe = {}
    a._syntax_final_nudges = 0
    a.deliverables = (["submission/model.ifc", "output/solution.py"]
                      if ifc else ["script.py"])
    try:
      a.path = lambda p: p
    except Exception:
      pass
    logs, state = [], {}

    async def log(msg):
      logs.append(msg)

    async def write_state(name, text):
      state[name] = json.loads(text)

    async def read_file(path):
      return syntax_text

    a.session = types.SimpleNamespace(
        time_left=lambda: left, log=log, read_file=read_file,
        final_message="",
        instruction="Model IFC with solution.py; sys.argv[1]; clash and connectivity")
    async def read_state(name):
      if name in state:
        return json.dumps(state[name])
      return None

    a.write_state = write_state
    a.read_state = read_state
    a.hc_candidate_roots = lambda: ["."]
    a.state_line = lambda: "[state] bits=deliverable"
    a.logs = logs
    a.state = state
    return a


def test_analyze_file_records_exact_compile_line():
    rec = analyze_file("solution.py", BAD.encode(), "loose:solution.py")
    err = rec.get("py_syntax_error")
    assert isinstance(err, dict) and err["line"] == 3, rec
    assert "IndentationError" in err["error"], err
    assert err["path"] == "solution.py"


def test_ifc_run_defect_emits_c_py_syntax_exact_line():
    ir = {
        "script": "output/solution.py", "rc": 1, "sec": 0.0,
        "py_syntax_error": {
            "path": "output/solution.py", "line": 119,
            "error": "IndentationError: unexpected indent",
            "text": "head_idx += 1",
        },
    }
    defs = serve._hc_ifc_run_defects(ir)
    assert len(defs) == 1 and defs[0].startswith("C_PY_SYNTAX:"), defs
    assert "line 119" in defs[0] and "IndentationError" in defs[0], defs


def test_hard_cap_syntax_final_rejected_not_plan_only_accepted():
    a = _agent()
    a.conv_hard_trigger = "cost"
    a.hc_pass = True
    a.bits = serve.BIT_HC
    a._ifc_selfstop_nudges = 0
    # P1-56: syntax bounce budget is independent; this test asserts the
    # terminal state once both bounces are spent.
    a._syntax_bounces = serve.SYNTAX_BOUNCE_MAX
    status = asyncio.run(a.gate_ifc_unresolved_final(PLAN, 600))
    assert status == "stop", (status, a.logs)
    hc = a.state[serve.HC_STATE_FILE]
    assert hc["syntax_final_rejected"] is True, hc
    assert hc["syntax_final_rejected_probe"]["line"] == "3", hc
    assert hc["plan_only_final_accepted"] is False, hc
    assert hc["pass"] is False and (a.bits & serve.BIT_HC) == 0, hc
    assert any("syntax_final_rejected=1" in x for x in a.logs), a.logs
    assert any(d.startswith("C_PY_SYNTAX:") for d in hc["last"]["defects"]), hc
    assert hc["last"]["defects"][0].startswith("C_PY_SYNTAX:"), hc


def test_exhausted_nudges_syntax_rejects_instead_of_plan_only_accept():
    a = _agent()
    a._ifc_selfstop_nudges = 2
    a.hc_snapshot = {"files": {"output/solution.py": {
        "base": "solution.py", "ext": ".py", "size": 99,
        "sha256": "a" * 64, "from": "loose:output/solution.py",
        "py_syntax_error": {
            "path": "solution.py", "line": 3,
            "error": "IndentationError: unexpected indent", "text": "y = 2",
        },
    }}}
    status = asyncio.run(a.gate_ifc_unresolved_final(PLAN, 600))
    assert status == "stop", (status, a.logs)
    hc = a.state[serve.HC_STATE_FILE]
    assert hc["syntax_final_rejected"] is True, hc
    assert hc["plan_only_final_accepted"] is False, hc
    assert hc["ifc_selfstop"]["outcome"] == "stop_budget_exhausted", hc
    assert any("syntax_final_rejected=1" in x for x in a.logs), a.logs


def test_contract_and_truth_metadata_block_acceptance_on_syntax():
    a = _agent()
    spec = {"archive": None, "files": []}
    snap = {"files": {"output/solution.py": {
        "base": "solution.py", "ext": ".py", "size": 99,
        "sha256": "a" * 64, "from": "loose:output/solution.py",
    }}}
    asyncio.run(a.hc_save_contract(spec, snap, ["C_PY_SYNTAX: x"]))
    c = a.state[serve.HC_CONTRACT_FILE]
    assert c["acceptance_blocked"] is True and c["syntax_final_rejected"] is False, c
    defs, _ctx = asyncio.run(a.hc_truth_check(spec, snap))
    assert defs and defs[0].startswith("C_PY_SYNTAX:"), defs
    t = a.state[serve.HC_TRUTH_FILE]
    assert t["acceptance_blocked"] is True and t["syntax_error"]["line"] == "3", t
    assert any(d.startswith("C_PY_SYNTAX:") for d in t["defects"]), t


def test_hc_gate_cannot_pass_while_syntax_broken():
    a = _agent()
    a.hc_standalone_ifc_mode = lambda: False

    async def contract_check():
      return [], {"files": 1}

    async def register_check(spec):
      return [], {}

    async def truth_check(spec, snap):
      return [], {}

    async def conflict_check():
      return [], {}
    a.hc_contract_check = contract_check
    a.hc_register_check = register_check
    a.hc_truth_check = truth_check
    a.hc_conflict_check = conflict_check
    verdict = asyncio.run(a.hc_gate())
    assert verdict == "bounce", (verdict, a.logs, a.messages)
    assert a.hc_pass is False, a.hc_pass
    assert any(d.startswith("C_PY_SYNTAX:") for d in a.hc_last["defects"])
    assert "line 3" in a.messages[-1]["content"] or any(
        "line 3" in m["content"] for m in a.messages)


def test_generic_syntax_final_gate_bounded_then_rejected():
    a = _agent(ifc=False)
    a._ifc_selfstop_possible = lambda: False
    statuses = []
    for _ in range(3):
      statuses.append(asyncio.run(a.gate_python_syntax_final(PLAN, 600)))
    assert statuses == ["nudge", "nudge", "stop"], (statuses, a.logs)
    msgs = [m["content"] for m in a.messages]
    assert len(msgs) == 2 and all("SYNTAX ERROR FIRST" in m for m in msgs), msgs
    assert "line 3" in msgs[0], msgs[0]
    hc = a.state[serve.HC_STATE_FILE]
    assert hc["syntax_final_rejected"] is True, hc
    assert hc["syntax_final_rejected_probe"]["source"] == "final_syntax_gate"


def test_finish_wrapper_syntax_reject_never_marks_plan_only():
    """QA B1-2: plan-like summary + broken syntax must NOT set both
    syntax_final_rejected=1 and plan_only_final_accepted=1."""
    a = _agent()

    async def fake_finish(_why):
      return PLAN

    a.finish = fake_finish
    out = asyncio.run(a.finish_with_plan_only_marker(
        "Time is almost up.", "run_finish_time_low"))
    assert out == PLAN, out
    hc = a.state[serve.HC_STATE_FILE]
    assert hc["syntax_final_rejected"] is True, hc
    assert hc["plan_only_final_accepted"] is False, hc
    assert hc["syntax_final_rejected_probe"]["source"] == "run_finish_time_low", hc
    assert hc["acceptance_blocked"] is True, hc
    assert hc["syntax_error"]["line"] == "3", hc
    assert not any("plan_only_final_accepted=1" in x for x in a.logs), a.logs


def test_terminal_syntax_rejection_refreshes_all_metadata():
    """QA B1-3: after earlier clean contract/truth metadata, a terminal
    syntax rejection must populate syntax_error / acceptance_blocked in
    contract.json, truth_check.json and hardchecks.json together."""
    good = "print('ok')\n"
    a = _agent(syntax_text=good, ifc=False)
    spec = {"archive": None, "files": []}
    snap = {"files": {"script.py": {
        "base": "script.py", "ext": ".py", "size": len(good),
        "sha256": "b" * 64, "from": "loose:script.py",
    }}}
    asyncio.run(a.hc_save_contract(spec, snap, []))
    defs, _ctx = asyncio.run(a.hc_truth_check(spec, snap))
    assert defs == [], defs
    c0 = a.state[serve.HC_CONTRACT_FILE]
    t0 = a.state[serve.HC_TRUTH_FILE]
    assert c0["acceptance_blocked"] is False, c0
    assert t0["acceptance_blocked"] is False, t0

    async def bad_read(_p):
      return BAD

    a.session.read_file = bad_read
    info = asyncio.run(a._latest_python_syntax_error())
    assert isinstance(info, dict) and str(info.get("line")) == "3", info
    asyncio.run(a._mark_syntax_final_rejected(
        "final_gate", info, "syntax_rejected_finish"))
    c = a.state[serve.HC_CONTRACT_FILE]
    t = a.state[serve.HC_TRUTH_FILE]
    h = a.state[serve.HC_STATE_FILE]
    for label, obj in (("contract", c), ("truth", t), ("hardchecks", h)):
      assert obj.get("acceptance_blocked") is True, (label, obj)
      assert obj.get("syntax_final_rejected") is True, (label, obj)
      assert obj.get("syntax_error", {}).get("line") == "3", (label, obj)
    assert any(str(d).startswith("C_PY_SYNTAX:") for d in c["defects"]), c
    assert any(str(d).startswith("C_PY_SYNTAX:") for d in t["defects"]), t
    assert any(str(d).startswith("C_PY_SYNTAX:") for d in h["last"]["defects"]), h


if __name__ == "__main__":
    for _n, _f in sorted(list(globals().items())):
        if _n.startswith("test_") and callable(_f):
            _f()
    print("P1-53 standalone tests OK")
