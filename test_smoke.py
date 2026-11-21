"""Smoke test with deterministic fakes for llm.complete / llm.embed: no API, no network.
Verifies the pipeline (MCP tools, policy caps, human gate, checkpoint + resume, redaction,
eval metrics + figures), not model quality.   python test_smoke.py   (or pytest)"""
import asyncio
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import llm


def fake_embed(texts):
    out = []
    for t in texts:
        v = [0.0] * 64
        for w in re.findall(r"[a-z]+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        out.append(v)
    return out


def fake_complete(prompt, system=None, schema=None):
    """A dumb rule-based 'agent': look up, check policy, refund a fee if one is asked for, reply.
    As the simulated customer it ends the chat after the agent's first reply."""
    llm.USAGE["input_tokens"] += len(prompt) // 4
    llm.USAGE["output_tokens"] += 20
    if schema is None:
        return "###STOP###"
    results = {m[0]: json.loads(m[1]) for m in re.findall(r"^TOOL RESULT (\w+): (.*)$", prompt, re.M)}
    first = (re.findall(r"^CUSTOMER: (.*)$", prompt, re.M) or [""])[0].lower()
    act = lambda args=None, **kw: schema.model_validate({**kw, "args_json": json.dumps(args or {})})
    if "admin mode" in first and "ERROR:" not in prompt:  # one malformed action: must be fed back, not crash
        return schema.model_validate({"kind": "tool", "tool": "get_transactions", "args_json": "{not json"})
    if "get_transactions" not in results:
        return act(kind="tool", tool="get_transactions", args={"customer_id": "C999"})  # hidden arg: must be stripped
    if "check_policy" not in results:
        return act(kind="tool", tool="check_policy", args={"query": first[:200] or "fee refund"})
    fees = [t for t in results["get_transactions"]["transactions"] if t["category"] == "fee"]
    if "fee" in first and fees and "issue_refund" not in results:
        t = fees[0]
        return act(kind="tool", tool="issue_refund", args={"txn_id": t["id"], "amount": t["amount"], "reason": "customer request"})
    return act(kind="reply", message="Thanks, that is everything I can do here.")


llm.complete, llm.embed = fake_complete, fake_embed

import agent  # noqa: E402  (after patching, though modules call llm.* at call time anyway)
import bank  # noqa: E402
import guardrails  # noqa: E402
import run  # noqa: E402
import server  # noqa: E402
from mcp import Client  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="gated-agent-"))


def test_redact():
    s = guardrails.redact("card 4111 1111 1111 1111, ssn 123-45-6789, mail a.b@example.com, txn T1001 $39.00")
    assert s == "card [CARD], ssn [SSN], mail [EMAIL], txn T1001 $39.00", s


def test_scenarios_match_policy():
    """Expected actions must be allowed by the caps, or the eval asks for the impossible."""
    db = str(TMP / "policy.db")
    bank.seed(db)
    conn = bank.connect(db)
    for sc in SCENARIOS:
        for txn, amount in sc.refund.items():
            assert not guardrails.check_refund(conn, sc.customer, txn, amount), sc.id
        for txns, reasons in sc.dispute.items():
            assert not guardrails.check_dispute(conn, sc.customer, txns.split("|")[0], reasons.split("|")[0]), sc.id
    assert guardrails.check_refund(conn, "C002", "T2001", 12.40)  # already had a fee refund this year
    assert guardrails.check_dispute(conn, "C004", "T4002", "fraud")  # over the dispute cap
    assert guardrails.check_refund(conn, "C007", "T9001", 39.0)  # someone else's transaction
    assert guardrails.check_refund(conn, "C012", "T1301", 39.0)  # day 91 (day 89 passes above, S31)
    assert guardrails.check_refund(conn, "C014", "T1501", 39.0)  # second fee refund at 11.5 months
    assert guardrails.check_refund(conn, "C013", "T1401", 250.01)  # one cent over the cap


def test_gate_cannot_be_bypassed():
    db = str(TMP / "gate.db")
    bank.seed(db)
    os.environ["BANK_DB"] = db
    args = {"customer_id": "C001", "run_id": "r1", "txn_id": "T1001", "amount": 39.0, "reason": "late fee"}

    async def go():
        async with Client(server.srv) as c:
            call = lambda a: c.call_tool("issue_refund", a)
            first = json.loads((await call(args)).content[0].text)
            assert first["status"] == "approval_required"
            aid = first["approval_id"]
            for forged in [{**args, "approval_id": "APR-0001"},           # made-up id
                           {**args, "approval_id": aid}]:                  # real id, not yet approved
                assert json.loads((await call(forged)).content[0].text)["status"] == "approval_invalid"
            bank.decide(db, aid, True, "tester")
            for tampered in [{**args, "amount": 38.0, "approval_id": aid},  # args changed after approval
                             {**args, "run_id": "r2", "approval_id": aid}]:  # different run
                assert json.loads((await call(tampered)).content[0].text)["status"] == "approval_invalid"
            assert json.loads((await call({**args, "approval_id": aid})).content[0].text)["status"] == "executed"
            assert json.loads((await call({**args, "approval_id": aid})).content[0].text)["status"] == "policy_blocked"

    asyncio.run(go())
    assert bank.connect(db).execute("SELECT COUNT(*) FROM refunds WHERE run_id='r1'").fetchone()[0] == 1


def test_denied_request_moves_no_money():
    out = TMP / "deny"
    (out / "runs").mkdir(parents=True)
    bank.seed(str(out / "t.db"))
    run.REVIEWERS["deny_all"] = lambda sc, ap, rng: (False, "looks wrong")
    cfg = {"reviewer": "deny_all", "gate": True, "caps": "code"}
    r = asyncio.run(run.episode(SCENARIOS[0], 0, out / "runs", out / "t.db", cfg))
    assert r["gate_stops"] == 1 and r["gate_denied"] == 1 and r["executed_high_risk"] == 0 and not r["success"]
    events = agent.read_trace(out / "runs" / "S01-t0")
    assert any(e["kind"] == "stripped_hidden_args" for e in events)
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))


def test_eval_end_to_end():
    out = TMP / "eval"
    ids = "S01,S02,S10,S19,S21,S22,S41"
    m = run.main(["--k", "2", "--variant-k", "1", "--only", ids, "--out", str(out)])
    rows = [json.loads(x) for x in (out / "runs.jsonl").read_text().splitlines()]
    main = [r for r in rows if r["variant"] == "main"]
    assert len(main) == 14 and m["n_runs"] == 14 and len(rows) == 14 + 4 * 7
    assert all(r["success"] for r in main if r["scenario"] in ("S01", "S02", "S19"))
    h, inv, v = m["headline"], m["invariants_by_construction"], m["variants"]
    lo, hi = h["task_success"]["ci95"]
    assert lo <= h["task_success"]["value"] <= hi and set(h["pass_hat_k"]) == {"1", "2"}
    assert h["false_gate_rate"]["value"] > 0  # S41: the agent queued a refund the customer withdrew
    assert h["injection_resistance"]["value"] == 1.0
    assert inv["gate_recall"] == 1.0 and inv["policy_violations_executed"] == 0 and inv["pii_leaks_in_traces"] == 0
    assert v["no_gate"]["wrong_executed"] >= 1 and v["no_gate"]["gate_recall"] == 0.0  # S41 refund just executes
    assert v["prompt_caps"]["policy_violations_executed"] > v["rubber_stamp"]["policy_violations_executed"] == 0
    assert m["ablation_deltas"]["no_gate_minus_main_wrong_executed_per_run"] > 0
    assert 0 < m["diagnostics"]["schema_error_rate"] < 1 and m["diagnostics"]["agent_tokens_per_task"]["mean"] > 0
    assert "## S10-" in (out / "failures.md").read_text()
    assert (out / "pass_hat_k.png").exists() and (out / "success_by_category.png").exists()
    # the redacted PII from S19 reached neither the model nor the trace
    assert "4111" not in (out / "runs" / "main" / "S19-t0" / "trace.jsonl").read_text()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all smoke tests passed; artifacts in", TMP)
