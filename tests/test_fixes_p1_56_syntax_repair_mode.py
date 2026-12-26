"""P1-56: syntax repair mode, syntax bounce budget, helper dedup/dedup reads.

Locks in lead's P0-1 / P0-2 / P1-1 contract:
  - a compile() failure immediately enters syntax_repair_mode;
  - metadata/helper writes and hc helper reruns are blocked two-line;
  - direct edit/write of the failing script, py_compile, bounded reads allowed;
  - 3 unchanged-digest rounds -> syntax_forced_repair, then 3 more -> reject;
  - independent syntax bounce budget (max 2) under hard cap, not consuming
    fatal_bounce_count;
  - helper scripts prewritten/announced and identical rewrites short-circuited
    with helper_rewrite_count/helper_write_bytes;
  - unchanged full-file rereads return digest/unchanged notice;
  - wrap-up logs explicit acceptance_blocked=syntax_final_rejected + compile.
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

CANARY_606 = (
    "def build():\n"
    "    chw_axis_c = m.create_entity('IfcAxis2Placement3D',\n"
    "                  Location=mcart(m, side_d_x, side_b_y, 3.0),\n"
    "                  mcdir(m, (0.0, 0.0, 1.0)),\n"
    "                  mcdir(m, (-1.0, 0.0, 0.0)))  # -X direction\n"
)
GOOD = "print('clean')\n"


class _FakeSession:
    def __init__(self, files=None, left=600):
        self.files = dict(files or {})
        self.workdir = "/app"
        self.final_message = ""
        self.instruction = "IFC task with solution.py and sys.argv[1]"
        self.logs = []
        self._left = left
        self.limits = {"exec_timeout_sec": 600}

    def time_left(self):
        return self._left

    async def log(self, msg):
        self.logs.append(msg)

    async def read_file(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        v = self.files[path]
        return v.encode() if isinstance(v, str) else v

    async def write_file(self, path, content, append=False):
        data = content.encode() if isinstance(content, str) else content
        if append and path in self.files:
            prev = self.files[path]
            prev = prev.encode() if isinstance(prev, str) else prev
            data = prev + data
        self.files[path] = data
        return len(data)

    async def exec(self, cmd, timeout_sec=120):
        return {"exit_code": 0, "output": ""}


def _agent(files=None, *, ifc=True, conv_cap=10):
    a = serve.Agent.__new__(serve.Agent)
    a.session = _FakeSession(files or {"/app/output/solution.py": CANARY_606})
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
    a.conv_cap = conv_cap
    a.conv_rounds = 2
    a.conv_trigger = "prompt"
    a.conv_hard_trigger = ""
    a.convergence = True
    a.verify_fails = 0
    a.verify_rounds = 0
    a.cum_prompt_tokens = 0
    a.cum_completion_tokens = 0
    a.total_tokens = 0
    a.bits = 0
    a.ledger = None
    a._da_cache = {"cc_rows": 0}
    a.gate_attempts = 0
    a.compactions = 0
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
    a._syntax_final_rejected = False
    a._syntax_final_rejected_probe = {}
    a._syntax_final_nudges = 0
    a._hc_syntax_error = None
    a._syntax_repair_mode = False
    a._syntax_repair_rounds = 0
    a._syntax_repair_stall_rounds = 0
    a._syntax_forced_repair = False
    a._syntax_forced_rounds = 0
    a._syntax_repair_digest = ""
    a._syntax_repair_error_sig = ""
    a._syntax_bounces = 0
    a._helper_rewrite_count = 0
    a._helper_write_bytes = 0
    a._helper_rewrite_blocked_count = 0
    a._read_digest_cache = {}
    a._read_unchanged_hits = 0
    a.finish_margin = 60
    a.deliverables = (["submission/model.ifc", "output/solution.py"]
                      if ifc else ["script.py"])
    a.path = (lambda p: p if p.startswith("/") else "/app/" + p)
    a.state = {}
    logs = a.session.logs

    async def write_state(name, text):
        a.session.files[a.state_path(name)] = (
            text.encode() if isinstance(text, str) else text)
        try:
            a.state[name] = json.loads(text)
        except Exception:
            a.state[name] = text

    async def read_state(name):
        raw = a.session.files.get(a.state_path(name))
        if raw is not None:
            return (raw.decode() if isinstance(raw, (bytes, bytearray))
                    else str(raw))
        if name in a.state:
            obj = a.state[name]
            return obj if isinstance(obj, str) else json.dumps(obj)
        return None

    a.write_state = write_state
    a.read_state = read_state
    a.hc_candidate_roots = lambda: ["/app"]
    return a


def test_syntax_repair_mode_blocks_metadata_helper_and_hc_rerun():
    a = _agent()
    blocks = [
        ("write_file", {"path": "/tmp/ple-x/hardchecks.json", "content": "{}"}),
        ("write_file", {"path": "/tmp/ple-x/contract.json", "content": "{}"}),
        ("write_file", {"path": "/tmp/ple-x/truth_check.json", "content": "{}"}),
        ("write_file", {"path": "/tmp/ple-x/hc_probe.py", "content": "x"}),
        ("bash", {"command": "python3 /tmp/ple-x/hc_ifc_run.py"}),
        ("read_file", {"path": "/app/output/other.txt"}),
    ]
    for name, args in blocks:
        out = asyncio.run(a._syntax_pre_tool_gate(name, args))
        assert out and "syntax_repair_mode active" in out, (name, out)
        assert "line 5" in out, out
    for name, args in [
        ("write_file", {"path": "/app/output/solution.py", "content": GOOD}),
        ("bash", {"command": "cd /app && python3 -m py_compile output/solution.py"}),
        ("read_file", {"path": "/app/output/solution.py"}),
        ("bash", {"command": "sed -n '590,610p' output/solution.py"}),
    ]:
        assert asyncio.run(a._syntax_pre_tool_gate(name, args)) is None, (name, args)


def test_canary_606_replay_edit_within_4_rounds_no_metadata_write():
    """Deterministic replay of canary 51928463902 line 606: after detection,
    three helper/metadata attempts are blocked (0 writes); on the 4th tool
    round a direct edit of solution.py is allowed and resolves the mode."""
    bad = CANARY_606
    a = _agent({"/app/output/solution.py": bad})
    # tool round at which py_compile output is observed
    assert asyncio.run(a.syntax_repair_after_tool_round()) == "nudge"
    assert a._syntax_repair_mode is True
    # rounds 1-3: model tries helper/materialize instead of editing; blocked
    for i in range(1, 4):
        g = asyncio.run(a._syntax_pre_tool_gate(
            "write_file", {"path": "/tmp/ple-x/hc_probe.py", "content": "x"}))
        assert g and "syntax_repair_mode active" in g, (i, g)
        assert not a.session.files.get("/tmp/ple-x/hc_probe.py")
        assert asyncio.run(a.syntax_repair_after_tool_round()) in ("nudge", "reject")
    assert a._syntax_forced_repair is True
    # forced phase allows only direct edit/write of the failing script
    g_read = asyncio.run(a._syntax_pre_tool_gate(
        "read_file", {"path": "/app/output/solution.py"}))
    assert g_read and "syntax_repair_mode active" in g_read, g_read
    # round 4: direct edit fixes the line; gate allows and compile clears mode
    out = asyncio.run(a.write_file("output/solution.py", GOOD))
    assert "now holds" in out, out
    assert asyncio.run(a.syntax_repair_after_tool_round()) == "ok"
    assert a._syntax_repair_mode is False
    assert a._helper_rewrite_count == 0
    assert a._syntax_final_rejected is False


def test_syntax_forced_repair_exhaustion_rejects_early():
    a = _agent()
    statuses = [asyncio.run(a.syntax_repair_after_tool_round())]
    for _ in range(6):
        statuses.append(asyncio.run(a.syntax_repair_after_tool_round()))
    assert statuses[:4] == ["nudge", "nudge", "nudge", "nudge"], statuses
    assert statuses[-1] == "reject", statuses
    assert a._syntax_forced_repair is True
    assert any("SYNTAX FORCED REPAIR" in m["content"] for m in a.messages)


def test_syntax_bounce_budget_under_prompt_hard_cap():
    a = _agent()
    a.conv_hard_trigger = "prompt"
    a.hc_pass = False
    a.bits = 0
    a.conv_rounds = 3
    a.conv_cap = 10
    st1 = asyncio.run(a.gate_ifc_unresolved_final(
        "Now let me create the solution script.", 600))
    st2 = asyncio.run(a.gate_ifc_unresolved_final(
        "Now let me create the solution script.", 600))
    st3 = asyncio.run(a.gate_ifc_unresolved_final(
        "Now let me create the solution script.", 600))
    assert (st1, st2, st3) == ("nudge", "nudge", "stop"), (
        st1, st2, st3, a.session.logs)
    assert a._syntax_bounces == serve.SYNTAX_BOUNCE_MAX
    assert getattr(a, "fatal_bounce_count", 0) in (0, None)
    hc = a.state[serve.HC_STATE_FILE]
    assert hc["syntax_bounces"] == serve.SYNTAX_BOUNCE_MAX, hc
    assert hc["syntax_final_rejected"] is True, hc
    assert hc["plan_only_final_accepted"] is False, hc
    assert any("SYNTAX BOUNCE 1/2" in m["content"] for m in a.messages)
    assert any("SYNTAX BOUNCE 2/2" in m["content"] for m in a.messages)
    assert any("syntax_bounce #2/2" in x for x in a.session.logs)


def test_helper_scripts_prewritten_announced_and_rewrite_short_circuited():
    a = _agent()
    asyncio.run(a.ensure_hc_helpers())
    assert serve.HC_PROBE_SCRIPT in a.state
    assert serve.HC_IFC_RUN_SCRIPT in a.state
    assert serve.HC_MEP_SCRIPT in a.state
    line = a.state_line()
    assert "HELPERS READY" in line and "DO NOT rewrite" in line, line
    helper_path = a.state_path(serve.HC_PROBE_SCRIPT)
    assert helper_path in a.session.files
    out = asyncio.run(a.write_file(
        helper_path, serve.HC_PROBE_PY))
    assert "already exists with identical content" in out, out
    assert a._helper_rewrite_count == 0
    assert a._helper_write_bytes == 0
    assert a._helper_rewrite_blocked_count == 1


def test_unchanged_whole_file_read_returns_digest_notice():
    a = _agent()
    a.session.files["/app/output/large.txt"] = "A" * 2000
    first = asyncio.run(a.read_file("output/large.txt"))
    second = asyncio.run(a.read_file("output/large.txt"))
    assert len(first) == 2000
    assert "unchanged since last read" in second and "sha256=" in second, second
    assert a._read_unchanged_hits == 1


def test_wrap_up_logs_syntax_acceptance_blocked():
    a = _agent()
    a._hc_cap_gate_ran = True
    a.rubric_layer = False
    a.verify_rounds = 0
    a.verify_fails = 0
    a.session._left = 900

    async def hc_gate(force=False):
        return "pass"
    a.hc_gate = hc_gate
    asyncio.run(a.wrap_up_gates())
    logs = "\n".join(a.session.logs)
    assert "verifier: skipped (acceptance_blocked=syntax_final_rejected)" in logs, logs
    assert "deterministic compile" in logs and "solution.py:5" in logs, logs


if __name__ == "__main__":
    for _n, _f in sorted(list(globals().items())):
        if _n.startswith("test_") and callable(_f):
            _f()
    print("P1-56 syntax repair mode tests OK")
