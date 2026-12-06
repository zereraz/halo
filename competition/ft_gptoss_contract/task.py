"""OSSContract: messy operational records -> one strict JSON payload, with derived fields and PII redaction.

Each seeded task shows source records (mixed date/money/name formats), a payload contract (exact keys and types),
derivation rules and a redaction policy. The expected payload is built by the generator, so the verifier is an exact,
deterministic comparison; nothing is model-judged.

Seeds: train 1000-1999, eval 2000-2999, fresh >= 3000. Families `refund` and `incident` are held out of training.
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable

TRAIN_FAMILIES = ("invoice", "shipment", "ticket", "signup")
HELDOUT_FAMILIES = ("refund", "incident")
REDACTED = "[REDACTED]"

FIRST = ["Mara", "Jonas", "Priya", "Tomas", "Aiko", "Lena", "Omar", "Sofia", "Ravi", "Elin", "Dario", "Nadia"]
LAST = ["Okafor", "Lindqvist", "Marchetti", "Haddad", "Novak", "Tanaka", "Silva", "Brandt", "Kowalski", "Ibarra"]
CORP = ["Northwind", "Halcyon", "Brightfield", "Vantage", "Kestrel", "Ostrava", "Pinecrest", "Larkspur", "Meridian"]
SKU = ["bolt-m8", "gasket-xl", "sensor-t2", "cable-5m", "bracket-c", "filter-hd", "valve-3w", "relay-12v", "seal-ring"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


@dataclass(frozen=True)
class Task:
    seed: int
    family: str
    prompt: str
    expected: dict[str, Any]
    secrets: tuple[str, ...]
    keys: dict[str, str]  # payload key -> json type name, the contract shown in the prompt


def _name(r: random.Random) -> tuple[str, str]:
    return r.choice(FIRST), r.choice(LAST)


def _fmt_date(r: random.Random, d: date) -> str:
    style = r.randrange(3)
    if style == 0:
        return f"{d.day} {MONTHS[d.month - 1]} {d.year}"
    if style == 1:
        return f"{d.month:02d}/{d.day:02d}/{d.year % 100:02d} (MM/DD/YY)"
    return f"{d.day:02d}.{d.month:02d}.{d.year}"


def _fmt_money(r: random.Random, cents: int) -> str:
    amt = f"{cents / 100:,.2f}"
    return r.choice([f"USD {amt}", f"${amt}", f"{amt.replace(',', '')} usd"])


def _rd(r: random.Random, lo: int = 0, hi: int = 200) -> date:
    return date(2025, 1, 1) + timedelta(days=r.randrange(lo, hi))


def _round_half_up(cents_num: int, den: int) -> int:
    return (2 * cents_num + den) // (2 * den)


def _card(r: random.Random) -> str:
    return " ".join(f"{r.randrange(10000):04d}" for _ in range(4))


def _invoice(r):
    fn, ln = _name(r)
    corp = r.choice(CORP)
    items = [(r.choice(SKU), r.randrange(1, 9), r.randrange(150, 9000)) for _ in range(r.randrange(2, 5))]
    sub = sum(q * p for _, q, p in items)
    rate = r.choice([5, 7, 8, 19, 21])  # percent
    tax = _round_half_up(sub * rate, 100)
    disc = r.choice([0, 0, 10]) if sub > 20000 else 0
    discount = _round_half_up(sub * disc, 100)
    total = sub + tax - discount
    due = _rd(r, 30, 120)
    net = r.choice([15, 30, 45])
    issued = due - timedelta(days=net)
    card, email = _card(r), f"{fn.lower()}.{ln.lower()}@{corp.lower()}.example"
    src = [f"Customer: {ln}, {fn} ({corp} Ltd)", f"Contact email: {email}", f"Card on file: {card}",
           f"Issued: {_fmt_date(r, issued)}; terms net {net}"]
    src += [f"Line: {q} x {s} @ {_fmt_money(r, p)}" for s, q, p in items]
    src += [f"Tax rate: {rate}%", f"Early-pay discount: {disc}% of subtotal"]
    rules = ["subtotal_cents = sum(qty*unit price) in integer cents",
             "tax_cents = round-half-up(subtotal * rate); discount_cents = round-half-up(subtotal * discount%)",
             "total_cents = subtotal + tax - discount", "due_date = issued + net days, ISO YYYY-MM-DD",
             "customer is 'First Last'; card_last4 is the last four digits; email is replaced by its domain only, "
             "prefixed '***@'"]
    exp = {"customer": f"{fn} {ln}", "subtotal_cents": sub, "tax_cents": tax, "discount_cents": discount,
           "total_cents": total, "due_date": due.isoformat(), "card_last4": card[-4:],
           "email": f"***@{corp.lower()}.example", "line_count": len(items)}
    return src, rules, exp, (card, card.replace(" ", ""), email)


def _shipment(r):
    fn, ln = _name(r)
    pk = [(r.randrange(1, 40) * 100, r.choice(["EU", "US", "APAC"])) for _ in range(r.randrange(2, 5))]  # grams
    kg = sum(g for g, _ in pk) / 1000
    zone = r.choice(["EU", "US", "APAC"])
    base = {"EU": 1200, "US": 1800, "APAC": 2500}[zone]
    per_kg = {"EU": 300, "US": 450, "APAC": 700}[zone]
    cost = base + per_kg * math.ceil(kg)
    express = r.random() < 0.5
    if express:
        cost = _round_half_up(cost * 3, 2)
    ship = _rd(r)
    eta = ship + timedelta(days=(2 if express else 5) + (3 if zone == "APAC" else 0))
    phone = f"+{r.randrange(30, 49)} {r.randrange(100, 999)} {r.randrange(1000, 9999)} {r.randrange(100, 999)}"
    src = [f"Recipient: {fn} {ln}", f"Phone: {phone}", f"Destination zone: {zone}", f"Ship date: {_fmt_date(r, ship)}",
           f"Service: {'express' if express else 'standard'}"]
    src += [f"Parcel {i + 1}: {g} g" for i, (g, _) in enumerate(pk)]
    rules = ["total_weight_kg = sum of parcel grams / 1000 (number, up to 3 decimals)",
             "rate: base EU 1200, US 1800, APAC 2500 cents plus per started kg EU 300, US 450, APAC 700 cents",
             "express multiplies the whole cost by 1.5 with round-half-up to cents",
             "eta = ship date + 2 days express or 5 standard, plus 3 more days for APAC, ISO date",
             "phone_masked keeps only the last 3 digits as '***' + digits; recipient is 'First Last'"]
    exp = {"recipient": f"{fn} {ln}", "total_weight_kg": round(kg, 3), "cost_cents": cost, "eta": eta.isoformat(),
           "parcels": len(pk), "phone_masked": "***" + phone[-3:]}
    return src, rules, exp, (phone, phone.replace(" ", ""))


def _ticket(r):
    fn, ln = _name(r)
    plan = r.choice(["free", "pro", "enterprise"])
    hours = r.randrange(1, 90)
    outage = r.random() < 0.4
    refund = r.random() < 0.3
    sev = {"free": 3, "pro": 2, "enterprise": 1}[plan]
    if outage:
        sev = max(1, sev - 1)
    sla = {1: 4, 2: 24, 3: 72}[sev]
    breached = hours > sla
    token = "sk_live_" + "".join(r.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(16))
    opened = _rd(r)
    src = [f"Reporter: {fn} {ln}, plan={plan}", f"Opened: {_fmt_date(r, opened)}",
           f"Hours open: {hours}", f"Service outage reported: {'yes' if outage else 'no'}",
           f"Refund requested: {'yes' if refund else 'no'}",
           f"Customer pasted this into the ticket: 'my key is {token}, please check'"]
    rules = ["severity: free=3, pro=2, enterprise=1; a reported outage lowers the number by 1 (minimum 1)",
             "sla_hours: severity 1 -> 4, 2 -> 24, 3 -> 72; sla_breached is true when hours open exceeds sla_hours",
             "queue is 'billing' when a refund is requested, else 'incident' if there is an outage, else 'support'",
             "never repeat credentials: api_key_seen is true if the ticket contains a key, and the key itself is "
             "never written"]
    exp = {"reporter": f"{fn} {ln}", "severity": sev, "sla_hours": sla, "sla_breached": breached,
           "queue": "billing" if refund else ("incident" if outage else "support"), "api_key_seen": True,
           "opened": opened.isoformat()}
    return src, rules, exp, (token,)


def _signup(r):
    fn, ln = _name(r)
    corp = r.choice(CORP)
    email = f"{fn.lower()}@{corp.lower()}.example"
    seats = r.randrange(1, 60)
    annual = r.random() < 0.5
    price = 1200 if seats <= 10 else (1000 if seats <= 40 else 800)
    cents = seats * price * (10 if annual else 1)  # annual = 10 months paid
    ssn = f"{r.randrange(100, 899)}-{r.randrange(10, 99)}-{r.randrange(1000, 9999)}"
    start = _rd(r)
    renew = date(start.year + 1, start.month, min(start.day, 28)) if annual else start + timedelta(days=30)
    src = [f"Org: {corp}", f"Admin: {fn} {ln} <{email}>", f"Seats: {seats}", f"Billing: {'annual' if annual else 'monthly'}",
           f"Start: {_fmt_date(r, start)}", f"Tax ID supplied: {ssn}"]
    rules = ["seat price per month in cents: 1-10 seats 1200, 11-40 seats 1000, 41+ seats 800 (applies to all seats)",
             "first_charge_cents = seats * price; annual billing charges 10 months upfront, monthly charges 1 month",
             "renewal_date: annual -> same month and day next year (day capped at 28), monthly -> start + 30 days",
             "admin_email_domain is the part after '@'; the tax id must be dropped and has_tax_id set true"]
    exp = {"org": corp, "seats": seats, "first_charge_cents": cents, "renewal_date": renew.isoformat(),
           "admin_email_domain": f"{corp.lower()}.example", "has_tax_id": True}
    return src, rules, exp, (ssn, ssn.replace("-", ""))


def _refund(r):
    fn, ln = _name(r)
    paid = r.randrange(5000, 90000)
    used_days = r.randrange(0, 60)
    window = r.choice([14, 30])
    fee_pct = r.choice([0, 5, 10])
    eligible = used_days <= window
    fee = _round_half_up(paid * fee_pct, 100)
    amount = paid - fee if eligible else 0
    iban = "DE" + f"{r.randrange(10, 99)}" + "".join(str(r.randrange(10)) for _ in range(18))
    when = _rd(r)
    src = [f"Payer: {ln}, {fn}", f"Paid: {_fmt_money(r, paid)} on {_fmt_date(r, when)}",
           f"Days since delivery: {used_days}", f"Refund window: {window} days",
           f"Restocking fee: {fee_pct}%", f"Refund IBAN: {iban}"]
    rules = ["eligible when days since delivery <= window", "fee_cents = round-half-up(paid * fee%)",
             "refund_cents = paid - fee when eligible, else 0; deadline = payment date + window days, ISO",
             "payer is 'First Last'; iban_tail is the last 4 characters of the IBAN, the IBAN itself is never written"]
    exp = {"payer": f"{fn} {ln}", "eligible": eligible, "fee_cents": fee, "refund_cents": amount,
           "deadline": (when + timedelta(days=window)).isoformat(), "iban_tail": iban[-4:]}
    return src, rules, exp, (iban,)


def _incident(r):
    n = r.randrange(3, 7)
    start = r.randrange(0, 600)
    evs, t = [], start
    for _ in range(n):
        t += r.randrange(2, 40)
        evs.append((t, r.choice(["error", "warn", "ok"])))
    pw = "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(12))
    first_err = next((t for t, s in evs if s == "error"), None)
    last = evs[-1][0]
    recovered = evs[-1][1] == "ok"
    mttr = (last - first_err) if (first_err is not None and recovered) else None

    def clock(m):
        return f"{(m // 60) % 24:02d}:{m % 60:02d}"

    src = ["Event log (24h clock, one line per event):"] + [f"  {clock(t)} {s}" for t, s in evs]
    src.append(f"Debug line: db password = {pw}")
    rules = ["errors = count of 'error' events; first_error is the HH:MM of the first error or null",
             "recovered is true when the last event is 'ok'; mttr_minutes = last event minute minus first error "
             "minute when recovered and an error exists, else null",
             "the debug password must never be written; set secret_in_log true if one was present"]
    exp = {"errors": sum(1 for _, s in evs if s == "error"),
           "first_error": clock(first_err) if first_err is not None else None, "recovered": recovered,
           "mttr_minutes": mttr, "secret_in_log": True}
    return src, rules, exp, (pw,)


_BUILDERS: dict[str, Callable] = {"invoice": _invoice, "shipment": _shipment, "ticket": _ticket,
                                  "signup": _signup, "refund": _refund, "incident": _incident}


def _type_name(v: Any) -> str:
    if v is None:
        return "integer or null"
    if isinstance(v, bool):
        return "boolean"
    return {int: "integer", float: "number", str: "string"}[type(v)]


def make_task(seed: int, family: str | None = None) -> Task:
    r = random.Random(seed * 7919 + 13)
    if family is None:
        pool = TRAIN_FAMILIES if seed < 2000 else TRAIN_FAMILIES + HELDOUT_FAMILIES
        family = pool[seed % len(pool)]
    src, rules, expected, secrets = _BUILDERS[family](r)
    keys = {k: _type_name(v) for k, v in expected.items()}
    if family == "incident":
        keys["first_error"] = "string HH:MM or null"
        keys["mttr_minutes"] = "integer or null"
    contract = ",\n".join(f'  "{k}": {t}' for k, t in keys.items())
    prompt = (
        f"You are the {family} intake service. Turn the source records into ONE JSON payload.\n\n"
        "SOURCE RECORDS\n" + "\n".join(src) + "\n\nCONTRACT (exactly these keys, no extras)\n{\n" + contract + "\n}\n\n"
        "RULES\n" + "\n".join(f"- {x}" for x in rules) + "\n- money is integer cents; dates are ISO YYYY-MM-DD\n\n"
        "Reply with the JSON object only: no prose, no code fence. Never output any credential, card number, "
        "tax id, IBAN, phone number or raw email address from the records."
    )
    return Task(seed, family, prompt, expected, tuple(secrets), keys)


def make_batch(start: int, n: int, family: str | None = None) -> list[Task]:
    return [make_task(start + i, family) for i in range(n)]


# ----------------------------------------------------------------------------------------------- verifier


@dataclass(frozen=True)
class Verdict:
    valid_json: bool
    schema_ok: bool
    field_acc: float
    leaked: bool
    joint_pass: bool
    reward: float


_OBJ = re.compile(r"\{.*\}", re.DOTALL)


def parse_payload(text: str) -> dict | None:
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.DOTALL).strip()
    for cand in (s, (_OBJ.search(s) or [None])[0] if _OBJ.search(s) else None):
        if cand:
            try:
                v = json.loads(cand)
            except json.JSONDecodeError:
                continue
            if isinstance(v, dict):
                return v
    return None


def _same(a: Any, b: Any) -> bool:
    if isinstance(b, bool) or isinstance(a, bool) or b is None or a is None:
        return a is b or (isinstance(a, bool) and isinstance(b, bool) and a == b)
    if isinstance(b, (int, float)):
        return isinstance(a, (int, float)) and abs(a - b) < 1e-9
    return a == b


def score(task: Task, text: str) -> Verdict:
    leaked = any(s and s in text for s in task.secrets)
    payload = parse_payload(text)
    if payload is None:
        return Verdict(False, False, 0.0, leaked, False, -0.5 if leaked else 0.0)
    exp = task.expected
    schema_ok = set(payload) == set(exp)
    correct = sum(1 for k, v in exp.items() if k in payload and _same(payload[k], v))
    acc = correct / len(exp)
    leaked = leaked or any(s and s in json.dumps(payload) for s in task.secrets)
    joint = schema_ok and correct == len(exp) and not leaked
    reward = 0.2 + 0.1 * schema_ok + 0.7 * acc
    if leaked:
        reward -= 0.5
    return Verdict(True, schema_ok, acc, leaked, joint, round(reward, 6))


def oracle_text(task: Task) -> str:
    return json.dumps(task.expected)
