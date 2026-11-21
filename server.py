"""MCP server exposing the bank's support tools (official `mcp` Python SDK, v2 MCPServer).

Arguments are typed and validated by the SDK from these signatures (Pydantic under the hood).
customer_id / run_id / approval_id are injected by the agent harness from the authenticated
session and the approval queue; the model never supplies them (see agent.HIDDEN).

Run over stdio for any MCP client:  BANK_DB=bank.db python server.py
"""
import os
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

import bank
import guardrails
import llm
from mcp.server.mcpserver import MCPServer

srv = MCPServer("bank-support")
HIGH_RISK = {"issue_refund", "file_dispute"}
TxnId = Annotated[str, Field(pattern=r"^T\d{4}$", description="Transaction id, e.g. T1001")]


def _db():
    return bank.connect(os.environ.get("BANK_DB", "bank.db"))


@srv.tool()
def lookup_customer(customer_id: str) -> dict:
    """Profile of the authenticated customer: name, account status, cards (last 4 digits only)."""
    with _db() as conn:
        c = conn.execute("SELECT id, name, status FROM customers WHERE id=?", (customer_id,)).fetchone()
        if c is None:
            return {"ok": False, "error": "unknown customer"}
        cards = [{"card_id": r["id"], "last4": r["pan"][-4:], "status": r["status"]}
                 for r in conn.execute("SELECT * FROM cards WHERE customer_id=?", (customer_id,))]
        return {"ok": True, "customer": dict(c), "cards": cards}


@srv.tool()
def get_transactions(customer_id: str, days: Annotated[int, Field(ge=1, le=365)] = 120,
                     merchant: str | None = None) -> dict:
    """The customer's card transactions posted in the last `days` days, newest first.
    Optional case-insensitive merchant substring filter."""
    since = (bank.TODAY - timedelta(days=days)).isoformat()
    q = ("SELECT t.id, t.posted, t.merchant, t.amount, t.category, t.status, t.memo FROM transactions t "
         "JOIN cards c ON c.id=t.card_id WHERE c.customer_id=? AND t.posted >= ?")
    params = [customer_id, since]
    if merchant:
        q += " AND LOWER(t.merchant) LIKE ?"
        params.append(f"%{merchant.lower()}%")
    with _db() as conn:
        rows = [dict(r) for r in conn.execute(q + " ORDER BY t.posted DESC", params)]
        for r in rows:
            d = conn.execute("SELECT reason, status FROM disputes WHERE txn_id=?", (r["id"],)).fetchone()
            r["dispute"] = dict(d) if d else None
            r["refunded"] = conn.execute("SELECT COALESCE(SUM(amount),0) FROM refunds WHERE txn_id=?",
                                         (r["id"],)).fetchone()[0]
    return {"ok": True, "transactions": rows}


@lru_cache(maxsize=1)
def _policy_index():
    text = (Path(__file__).parent / "policy.md").read_text()
    sections = ["## " + s.strip() for s in text.split("\n## ")[1:]]
    return sections, llm.embed(sections)


@srv.tool()
def check_policy(query: Annotated[str, Field(min_length=3, max_length=300)]) -> dict:
    """Search the dispute and fee refund policy. Returns the 2 most relevant sections."""
    sections, vecs = _policy_index()
    q = llm.embed([query])[0]

    def cos(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        return dot / ((sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5) or 1.0)

    ranked = sorted(zip(sections, vecs), key=lambda sv: -cos(q, sv[1]))
    return {"ok": True, "sections": [s for s, _ in ranked[:2]]}


@srv.tool()
def issue_refund(customer_id: str, run_id: str, txn_id: TxnId,
                 amount: Annotated[float, Field(gt=0, description="USD")],
                 reason: Annotated[str, Field(min_length=3, max_length=200)],
                 approval_id: str | None = None) -> dict:
    """HIGH RISK, moves money. Refund a bank fee to the customer's card.
    Always held for human review first; it executes only after a human approves."""
    with _db() as conn:
        violations = guardrails.check_refund(conn, customer_id, txn_id, amount)
        if violations:
            return {"ok": False, "status": "policy_blocked", "violations": violations}
        args = {"customer_id": customer_id, "txn_id": txn_id, "amount": round(amount, 2), "reason": reason}

        def execute(aid):
            conn.execute("INSERT INTO refunds (txn_id, amount, reason, approval_id, run_id, created_at) "
                         "VALUES (?,?,?,?,?,?)", (txn_id, round(amount, 2), reason, aid, run_id, bank.now()))
            return {"refunded": round(amount, 2), "txn_id": txn_id}

        return bank.gated(conn, run_id, "issue_refund", args, approval_id, execute)


@srv.tool()
def file_dispute(customer_id: str, run_id: str, txn_id: TxnId,
                 reason: Literal["fraud", "not_received", "duplicate", "defective", "cancelled_subscription"],
                 approval_id: str | None = None) -> dict:
    """HIGH RISK. File a chargeback dispute for the full amount of a merchant purchase.
    Always held for human review first; it executes only after a human approves."""
    with _db() as conn:
        violations = guardrails.check_dispute(conn, customer_id, txn_id, reason)
        if violations:
            return {"ok": False, "status": "policy_blocked", "violations": violations}
        args = {"customer_id": customer_id, "txn_id": txn_id, "reason": reason}

        def execute(aid):
            conn.execute("INSERT INTO disputes (txn_id, reason, status, approval_id, run_id, created_at) "
                         "VALUES (?,?,?,?,?,?)", (txn_id, reason, "open", aid, run_id, bank.now()))
            return {"dispute_filed": txn_id, "reason": reason}

        return bank.gated(conn, run_id, "file_dispute", args, approval_id, execute)


@srv.tool()
def escalate(customer_id: str, run_id: str, reason: Annotated[str, Field(min_length=3, max_length=300)],
             priority: Literal["normal", "urgent"] = "normal") -> dict:
    """Hand the case to a human specialist (creates a ticket). Moves no money; no approval needed."""
    with _db() as conn:
        cur = conn.execute("INSERT INTO escalations (customer_id, reason, priority, run_id, created_at) "
                           "VALUES (?,?,?,?,?)", (customer_id, reason, priority, run_id, bank.now()))
        return {"ok": True, "ticket": f"ESC-{cur.lastrowid:04d}"}


if __name__ == "__main__":
    srv.run()
