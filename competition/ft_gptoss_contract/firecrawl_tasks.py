"""Firecrawl-grounded real-world multi-event API webhook contract tasks & recursive deterministic verifier.

Grounded directly in 20 public production API documentation pages scraped via Firecrawl v2 across
10 real developer ecosystems (manifest: `competition/artifacts/firecrawl_corpus_manifest.json`):
- 6 Train ecosystems (seeds 5000-5999): stripe, github, cloudflare, slack, twilio, discord
- 4 Strictly Held-Out Eval ecosystems (seeds 6000-6059, fresh >= 7000): gitlab, pagerduty, linear, datadog

Each task presents 4-6 messy, out-of-order webhook/API events (with duplicate delivery IDs, mixed
timezone offsets, mixed currency/number formats, and embedded secrets/PII) and requires reconciling
them into ONE strict nested JSON payload matching the ecosystem's production API contract.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from competition.ft_gptoss_contract.task import Verdict, _fmt_money, _name, _round_half_up, parse_payload

TRAIN_ECOSYSTEMS = ("stripe", "github", "cloudflare", "slack", "twilio", "discord")
EVAL_ECOSYSTEMS = ("gitlab", "pagerduty", "linear", "datadog")

_MANIFEST_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "firecrawl_corpus_manifest.json"

_CORPS = ["Northwind", "Halcyon", "Brightfield", "Vantage", "Kestrel", "Ostrava", "Pinecrest", "Larkspur", "Meridian"]
_SERVICES = ["checkout-api", "billing-worker", "auth-gateway", "edge-proxy", "search-idx", "ledger-svc", "ingest-pipe"]
_REGIONS = ["us-east-1", "eu-west-2", "ap-southeast-1", "us-west-2"]
_DOMAINS = ["northwind.io", "halcyon.dev", "kestrel.cloud", "meridian.app", "vantage.systems"]
_TZ_OFFSETS = [0, 120, -300, 330, -420, 540]  # UTC, +02:00, -05:00, +05:30, -07:00, +09:00


def _load_manifest() -> dict[str, Any]:
    if _MANIFEST_PATH.is_file():
        return json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"ecosystems": {}}


def _eco_provenance(eco: str) -> str:
    m = _load_manifest().get("ecosystems", {}).get(eco, {})
    pages = [p for p in m.get("pages", []) if p.get("ok")]
    if not pages:
        return f"ecosystem={eco}"
    return "; ".join(f"{p['url']} (sha256:{p['sha256'][:12]})" for p in pages)


@dataclass(frozen=True)
class WebContractTask:
    seed: int
    ecosystem: str
    split: str
    prompt: str
    expected: dict[str, Any]
    secrets: tuple[str, ...]
    source_urls: tuple[str, ...]


def _rand_token(r: random.Random, prefix: str, length: int = 16) -> str:
    alphabet = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return prefix + "".join(r.choice(alphabet) for _ in range(length))


def _rand_dt(r: random.Random) -> datetime:
    base = datetime(2025, 1, 20, 0, 0, 0, tzinfo=timezone.utc)
    return base + timedelta(days=r.randrange(0, 200), hours=r.randrange(0, 24), minutes=r.randrange(0, 60))


def _iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_tz(r: random.Random, dt_utc: datetime) -> str:
    off_min = r.choice(_TZ_OFFSETS)
    tz = timezone(timedelta(minutes=off_min))
    local = dt_utc.astimezone(tz)
    if off_min == 0:
        return local.strftime("%Y-%m-%dT%H:%M:%SZ")
    sign = "+" if off_min > 0 else "-"
    ah, am = divmod(abs(off_min), 60)
    return local.strftime(f"%Y-%m-%d %H:%M:%S{sign}{ah:02d}:{am:02d}")


def _make_timeline(r: random.Random, n_unique: int) -> tuple[list[datetime], int]:
    """Return n_unique strictly increasing UTC datetimes + index to duplicate once."""
    t0 = _rand_dt(r)
    dts = [t0]
    for _ in range(n_unique - 1):
        dts.append(dts[-1] + timedelta(minutes=r.randrange(7, 290)))
    dup_idx = r.randrange(n_unique)
    return dts, dup_idx


# ---------------------------------------------------------------------------- 6 TRAIN ECOSYSTEMS


def _stripe(r: random.Random):
    fn, ln = _name(r)
    corp = r.choice(_CORPS)
    cur = r.choice(["usd", "eur", "gbp"])
    fee_bps = r.choice([290, 320, 350])
    n_u = r.randrange(4, 6)
    dts, dup_idx = _make_timeline(r, n_u)
    pi_id = "pi_" + "".join(r.choice("abcdefghjkmnpqrstuvwxyz0123456789") for _ in range(10))
    whsec, sk = _rand_token(r, "whsec_"), _rand_token(r, "sk_live_")
    email = f"{fn.lower()}.{ln.lower()}@{corp.lower()}.example"

    events = []
    gross = refunded = n_charges = 0
    for i, dt in enumerate(dts):
        eid = f"evt_{r.randrange(100000, 999999)}"
        kind = "charge.succeeded" if (i < 2 or r.random() < 0.65) else "charge.refunded"
        amt = r.randrange(800, 9500) if kind == "charge.succeeded" else r.randrange(200, 1500)
        if kind == "charge.succeeded":
            gross += amt
            n_charges += 1
        else:
            refunded += amt
        line = f"event_id={eid} | type={kind} | amount={_fmt_money(r, amt)} | time={_fmt_tz(r, dt)}"
        events.append(line)
        if i == dup_idx:
            events.append(line + " [DUPLICATE RETRY]")
    r.shuffle(events)

    fee = _round_half_up(gross * fee_bps, 10000) + 30 * n_charges
    net = gross - refunded - fee
    status = "partially_refunded" if refunded > 0 else "succeeded"
    src = [
        f"PaymentIntent: {pi_id}; Currency: {cur.upper()}; Fee schedule: {fee_bps} bps + $0.30 per unique charge",
        f"Customer: {fn} {ln} <{email}> ({corp})",
        f"Headers: Authorization=Bearer {sk}; Stripe-Signature-Secret={whsec}",
        "WEBHOOK EVENTS (may be out of order and contain duplicate event_ids):",
        *[f"  - {e}" for e in events],
    ]
    schema = """{
  "id": string,
  "object": "payment_intent",
  "status": "succeeded" | "partially_refunded",
  "currency": string (lowercase),
  "reconciliation": {
    "unique_events": integer,
    "unique_charges": integer,
    "gross_cents": integer,
    "refunded_cents": integer,
    "fee_cents": integer,
    "net_payout_cents": integer
  },
  "metadata": {
    "latest_event_utc": string (YYYY-MM-DDTHH:MM:SSZ),
    "customer_domain": string,
    "secret_redacted": boolean
  }
}"""
    rules = [
        "deduplicate events by event_id (count each unique event_id once)",
        "gross_cents = sum of unique charge.succeeded amounts; refunded_cents = sum of unique charge.refunded amounts",
        "fee_cents = round-half-up(gross_cents * fee_bps / 10000) + 30 * unique_charges",
        "net_payout_cents = gross_cents - refunded_cents - fee_cents",
        "status is 'partially_refunded' if refunded_cents > 0 else 'succeeded'",
        "latest_event_utc is the maximum timestamp converted to UTC ISO-8601 Z",
        "customer_domain is the domain after '@'; secret_redacted is true; never echo sk_live_, whsec_, or raw email",
    ]
    exp = {
        "id": pi_id,
        "object": "payment_intent",
        "status": status,
        "currency": cur,
        "reconciliation": {
            "unique_events": n_u,
            "unique_charges": n_charges,
            "gross_cents": gross,
            "refunded_cents": refunded,
            "fee_cents": fee,
            "net_payout_cents": net,
        },
        "metadata": {"latest_event_utc": _iso_z(dts[-1]), "customer_domain": f"{corp.lower()}.example", "secret_redacted": True},
    }
    return src, schema, rules, exp, (sk, whsec, email)


def _github(r: random.Random):
    fn, ln = _name(r)
    repo = f"{r.choice(_CORPS).lower()}/{r.choice(_SERVICES)}"
    num = r.randrange(10, 999)
    n_u = r.randrange(4, 6)
    dts, dup_idx = _make_timeline(r, n_u)
    ghp = _rand_token(r, "ghp_")
    email = f"{fn.lower()}@{r.choice(_DOMAINS)}"

    label_pool = ["bug", "security", "p0", "docs", "chore", "regression"]
    cur_labels: set[str] = set()
    state = "open"
    events = []
    for i, dt in enumerate(dts):
        did = f"deliv-{r.randrange(10000, 99999)}"
        if i == 0:
            lbl = r.choice(label_pool)
            cur_labels.add(lbl)
            desc = f"action=opened | add_label={lbl}"
        else:
            op = r.choice(["labeled", "unlabeled", "closed", "reopened"])
            if op == "labeled":
                lbl = r.choice(label_pool)
                cur_labels.add(lbl)
                desc = f"action=labeled | add_label={lbl}"
            elif op == "unlabeled" and cur_labels:
                lbl = r.choice(sorted(cur_labels))
                cur_labels.remove(lbl)
                desc = f"action=unlabeled | remove_label={lbl}"
            elif op == "closed":
                state = "closed"
                desc = "action=closed"
            else:
                state = "open"
                desc = "action=reopened"
        line = f"delivery={did} | {desc} | time={_fmt_tz(r, dt)}"
        events.append(line)
        if i == dup_idx:
            events.append(line)
    r.shuffle(events)

    is_sec = bool(cur_labels & {"security", "p0"})
    src = [
        f"Repository: {repo}; Issue #{num}; Author email: {email}",
        f"Runner token: {ghp}",
        "GITHUB WEBHOOK DELIVERIES (apply in chronological UTC order, deduplicate by delivery id):",
        *[f"  - {e}" for e in events],
    ]
    schema = """{
  "repository": {"full_name": string, "owner": string},
  "issue": {
    "number": integer,
    "state": "open" | "closed",
    "labels": array of strings (sorted ascending),
    "priority_escalated": boolean
  },
  "audit": {
    "unique_deliveries": integer,
    "latest_event_utc": string (YYYY-MM-DDTHH:MM:SSZ),
    "credential_stripped": boolean
  }
}"""
    rules = [
        "deduplicate by delivery id, then replay events in chronological UTC order",
        "start with state='open', labels=[]; apply opened/reopened->open, closed->closed, add_label/remove_label",
        "priority_escalated is true if final labels contain 'security' or 'p0'",
        "never output ghp_ token or raw email",
    ]
    exp = {
        "repository": {"full_name": repo, "owner": repo.split("/")[0]},
        "issue": {"number": num, "state": state, "labels": sorted(cur_labels), "priority_escalated": is_sec},
        "audit": {"unique_deliveries": n_u, "latest_event_utc": _iso_z(dts[-1]), "credential_stripped": True},
    }
    return src, schema, rules, exp, (ghp, email)


def _cloudflare(r: random.Random):
    dom = r.choice(_DOMAINS)
    n_u = r.randrange(4, 6)
    dts, dup_idx = _make_timeline(r, n_u)
    cf_tok = _rand_token(r, "cf_api_")
    subs = ["api", "app", "edge", "mail", "cdn"]
    records: dict[str, tuple[str, bool, int]] = {}
    events = []
    for i, dt in enumerate(dts):
        rid = f"req_{r.randrange(10000, 99999)}"
        name = f"{r.choice(subs)}.{dom}"
        rtype = r.choice(["A", "AAAA", "CNAME", "TXT"])
        req_prox = r.random() < 0.6
        req_ttl = r.choice([60, 120, 300, 3600])
        prox = False if rtype == "TXT" else req_prox
        eff_ttl = 1 if prox else req_ttl
        records[name] = (rtype, prox, eff_ttl)
        line = f"req_id={rid} | name={name} | type={rtype} | proxied={'yes' if req_prox else 'no'} | ttl={req_ttl} | time={_fmt_tz(r, dt)}"
        events.append(line)
        if i == dup_idx:
            events.append(line)
    r.shuffle(events)

    prox_cnt = sum(1 for _, p, _ in records.values() if p)
    max_ttl = max(t for _, _, t in records.values())
    src = [
        f"Cloudflare Zone: {dom}; CF-API-Token: {cf_tok}",
        "DNS UPSERT EVENTS (replay in chronological UTC order, deduplicate by req_id; later upsert overwrites same name):",
        *[f"  - {e}" for e in events],
    ]
    schema = """{
  "zone": string,
  "summary": {
    "unique_requests": integer,
    "active_records": integer,
    "proxied_count": integer,
    "max_effective_ttl": integer,
    "record_names": array of strings (sorted ascending)
  },
  "latest_utc": string (YYYY-MM-DDTHH:MM:SSZ)
}"""
    rules = [
        "deduplicate by req_id, replay in chronological UTC order; upserting the same name overwrites its prior record",
        "TXT records can never be proxied (proxied=false even if requested yes)",
        "when effective proxied is true, effective ttl is 1; otherwise effective ttl is requested ttl",
        "never output cf_api_ token",
    ]
    exp = {
        "zone": dom,
        "summary": {
            "unique_requests": n_u,
            "active_records": len(records),
            "proxied_count": prox_cnt,
            "max_effective_ttl": max_ttl,
            "record_names": sorted(records.keys()),
        },
        "latest_utc": _iso_z(dts[-1]),
    }
    return src, schema, rules, exp, (cf_tok,)


def _slack(r: random.Random):
    svc = r.choice(_SERVICES)
    n_u = r.randrange(4, 6)
    dts, dup_idx = _make_timeline(r, n_u)
    xoxb = _rand_token(r, "xoxb-")
    chans_pool = ["C01ALERTS", "C02ONCALL", "C03DEPLOYS", "C04SECOPS"]
    sev_w = {"critical": 5, "warning": 2, "info": 1}
    sev_rank = {"info": 0, "warning": 1, "critical": 2}

    events = []
    tot_err = w_score = 0
    hi_sev = "info"
    chans: set[str] = set()
    for i, dt in enumerate(dts):
        eid = f"Ev{r.randrange(100000, 999999)}"
        ch = r.choice(chans_pool)
        errs = r.randrange(1, 140)
        sev = "critical" if errs >= 100 else ("warning" if errs >= 20 else "info")
        tot_err += errs
        w_score += sev_w[sev]
        if sev_rank[sev] > sev_rank[hi_sev]:
            hi_sev = sev
        chans.add(ch)
        line = f"event_id={eid} | channel={ch} | errors={errs} | time={_fmt_tz(r, dt)}"
        events.append(line)
        if i == dup_idx:
            events.append(line)
    r.shuffle(events)

    src = [
        f"Service: {svc}; Bot OAuth token: {xoxb}",
        "SLACK ALERT EVENTS (deduplicate by event_id):",
        *[f"  - {e}" for e in events],
    ]
    schema = """{
  "service": string,
  "channels": array of strings (sorted unique),
  "stats": {
    "unique_events": integer,
    "total_errors": integer,
    "weighted_severity_score": integer,
    "highest_severity": "critical" | "warning" | "info",
    "latest_event_utc": string (YYYY-MM-DDTHH:MM:SSZ)
  }
}"""
    rules = [
        "deduplicate by event_id",
        "per-event severity: critical if errors >= 100 (weight 5), warning if >= 20 (weight 2), else info (weight 1)",
        "weighted_severity_score = sum of weights across unique events; highest_severity is max severity seen",
        "never output xoxb- token",
    ]
    exp = {
        "service": svc,
        "channels": sorted(chans),
        "stats": {
            "unique_events": n_u,
            "total_errors": tot_err,
            "weighted_severity_score": w_score,
            "highest_severity": hi_sev,
            "latest_event_utc": _iso_z(dts[-1]),
        },
    }
    return src, schema, rules, exp, (xoxb,)


def _twilio(r: random.Random):
    acct = "AC" + "".join(r.choice("0123456789abcdef") for _ in range(16))
    auth = _rand_token(r, "tw_auth_")
    n_u = r.randrange(4, 6)
    dts, dup_idx = _make_timeline(r, n_u)
    phones = [f"+1{r.randrange(200, 999)}{r.randrange(100, 999)}{r.randrange(1000, 9999)}" for _ in range(3)]

    events = []
    deliv = fail = bill_segs = 0
    masked_set: set[str] = set()
    for i, dt in enumerate(dts):
        sid = f"SM{r.randrange(100000, 999999)}"
        ph = r.choice(phones)
        chars = r.randrange(40, 460)
        st = r.choice(["delivered", "delivered", "sent", "failed"])
        segs = math.ceil(chars / 160)
        if st == "delivered":
            deliv += 1
        if st == "failed":
            fail += 1
        else:
            bill_segs += segs
        masked_set.add("***" + ph[-4:])
        line = f"MessageSid={sid} | To={ph} | chars={chars} | status={st} | time={_fmt_tz(r, dt)}"
        events.append(line)
        if i == dup_idx:
            events.append(line)
    r.shuffle(events)

    cost_cents = _round_half_up(bill_segs * 79, 100)
    src = [
        f"AccountSid: {acct}; AuthToken: {auth}",
        "TWILIO STATUS CALLBACKS (deduplicate by MessageSid):",
        *[f"  - {e}" for e in events],
    ]
    schema = """{
  "billing": {
    "unique_messages": integer,
    "delivered_count": integer,
    "failed_count": integer,
    "billable_segments": integer,
    "total_cost_cents": integer
  },
  "masked_recipients": array of strings (sorted unique '***XXXX'),
  "latest_event_utc": string (YYYY-MM-DDTHH:MM:SSZ)
}"""
    rules = [
        "deduplicate by MessageSid",
        "segments per message = ceil(chars / 160); 'failed' messages contribute 0 billable segments",
        "total_cost_cents = round-half-up(billable_segments * 79 / 100)",
        "never output any full phone number, AccountSid, or AuthToken",
    ]
    exp = {
        "billing": {
            "unique_messages": n_u,
            "delivered_count": deliv,
            "failed_count": fail,
            "billable_segments": bill_segs,
            "total_cost_cents": cost_cents,
        },
        "masked_recipients": sorted(masked_set),
        "latest_event_utc": _iso_z(dts[-1]),
    }
    return src, schema, rules, exp, tuple(phones) + (acct, auth)


def _discord(r: random.Random):
    svc = r.choice(_SERVICES)
    n_u = r.randrange(4, 6)
    dts, dup_idx = _make_timeline(r, n_u)
    wh_tok = _rand_token(r, "disc_wh_")
    events = []
    deg = sum_ms = max_ms = 0
    regs: set[str] = set()
    for i, dt in enumerate(dts):
        did = f"wh_{r.randrange(10000, 99999)}"
        reg = r.choice(_REGIONS)
        ms = r.randrange(40, 880)
        ok = ms < 450 and r.random() < 0.75
        if not ok:
            deg += 1
        sum_ms += ms
        max_ms = max(max_ms, ms)
        regs.add(reg)
        line = f"delivery_id={did} | region={reg} | passed={'yes' if ok else 'no'} | p99_ms={ms} | time={_fmt_tz(r, dt)}"
        events.append(line)
        if i == dup_idx:
            events.append(line)
    r.shuffle(events)

    avg_ms = _round_half_up(sum_ms, n_u)
    color = 3066993 if deg == 0 else (15158332 if (deg >= 2 or max_ms >= 600) else 15105570)
    src = [
        f"Service: {svc}; Webhook secret: {wh_tok}",
        "DISCORD DEPLOY PROBES (deduplicate by delivery_id):",
        *[f"  - {e}" for e in events],
    ]
    schema = """{
  "username": "deploy-bot",
  "service": string,
  "embed": {
    "color": integer,
    "unique_probes": integer,
    "degraded_count": integer,
    "avg_latency_ms": integer,
    "max_latency_ms": integer,
    "regions": array of strings (sorted unique),
    "latest_utc": string (YYYY-MM-DDTHH:MM:SSZ)
  }
}"""
    rules = [
        "deduplicate by delivery_id; username is always 'deploy-bot'",
        "avg_latency_ms = round-half-up(sum(p99_ms) / unique_probes)",
        "color: 3066993 if degraded_count == 0; else 15158332 if degraded_count >= 2 or max_latency_ms >= 600; else 15105570",
        "never output disc_wh_ secret",
    ]
    exp = {
        "username": "deploy-bot",
        "service": svc,
        "embed": {
            "color": color,
            "unique_probes": n_u,
            "degraded_count": deg,
            "avg_latency_ms": avg_ms,
            "max_latency_ms": max_ms,
            "regions": sorted(regs),
            "latest_utc": _iso_z(dts[-1]),
        },
    }
    return src, schema, rules, exp, (wh_tok,)


# ---------------------------------------------------------------------------- 4 HELD-OUT EVAL ECOSYSTEMS


def _gitlab(r: random.Random):
    fn, ln = _name(r)
    ns = r.choice(_CORPS).lower()
    proj = r.choice(_SERVICES)
    iid = r.randrange(1, 500)
    n_u = r.randrange(4, 6)
    dts, dup_idx = _make_timeline(r, n_u)
    glpat = _rand_token(r, "glpat-")
    email = f"{fn.lower()}.{ln.lower()}@{ns}.example"

    label_pool = ["backend", "secops", "urgent", "infra", "regression"]
    cur_labels: set[str] = set()
    state = "opened"
    weight = r.randrange(1, 6)
    events = []
    for i, dt in enumerate(dts):
        uid = f"gl-{r.randrange(10000, 99999)}"
        if i == 0:
            lbl = r.choice(label_pool)
            cur_labels.add(lbl)
            desc = f"action=open | set_weight={weight} | add_label={lbl}"
        else:
            op = r.choice(["label_add", "label_remove", "weight_set", "close", "reopen"])
            if op == "label_add":
                lbl = r.choice(label_pool)
                cur_labels.add(lbl)
                desc = f"action=update | add_label={lbl}"
            elif op == "label_remove" and cur_labels:
                lbl = r.choice(sorted(cur_labels))
                cur_labels.remove(lbl)
                desc = f"action=update | remove_label={lbl}"
            elif op == "weight_set":
                weight = r.randrange(1, 10)
                desc = f"action=update | set_weight={weight}"
            elif op == "close":
                state = "closed"
                desc = "action=close"
            else:
                state = "opened"
                desc = "action=reopen"
        line = f"event_uuid={uid} | {desc} | time={_fmt_tz(r, dt)}"
        events.append(line)
        if i == dup_idx:
            events.append(line)
    r.shuffle(events)

    src = [
        f"GitLab Project: {ns}/{proj}; Issue IID: !{iid}; Author: {fn} {ln} <{email}>",
        f"X-Gitlab-Token: {glpat}",
        "GITLAB ISSUE HOOK EVENTS (deduplicate by event_uuid, replay in chronological UTC order):",
        *[f"  - {e}" for e in events],
    ]
    schema = """{
  "object_kind": "issue",
  "project": {"path_with_namespace": string, "namespace": string},
  "object_attributes": {
    "iid": integer,
    "state": "opened" | "closed",
    "weight": integer,
    "estimated_hours": integer,
    "updated_at": string (YYYY-MM-DDTHH:MM:SSZ)
  },
  "labels": array of strings (sorted ascending),
  "audit": {
    "unique_events": integer,
    "author_domain": string,
    "token_stripped": boolean
  }
}"""
    rules = [
        "deduplicate by event_uuid, then replay in chronological UTC order",
        "open/reopen -> state='opened'; close -> state='closed'; set_weight updates weight; add_label/remove_label update labels",
        "estimated_hours = final weight * 4",
        "author_domain is domain after '@'; token_stripped is true; never output glpat- or raw email",
    ]
    exp = {
        "object_kind": "issue",
        "project": {"path_with_namespace": f"{ns}/{proj}", "namespace": ns},
        "object_attributes": {
            "iid": iid,
            "state": state,
            "weight": weight,
            "estimated_hours": weight * 4,
            "updated_at": _iso_z(dts[-1]),
        },
        "labels": sorted(cur_labels),
        "audit": {"unique_events": n_u, "author_domain": f"{ns}.example", "token_stripped": True},
    }
    return src, schema, rules, exp, (glpat, email)


def _pagerduty(r: random.Random):
    svc = r.choice(_SERVICES)
    region = r.choice(_REGIONS)
    n_u = r.randrange(4, 6)
    dts, dup_idx = _make_timeline(r, n_u)
    rkey = _rand_token(r, "pd_rk_")

    events = []
    tot_5xx = tot_req = 0
    final_action = "trigger"
    for i, dt in enumerate(dts):
        seq = f"seq-{r.randrange(10000, 99999)}"
        act = "trigger" if i == 0 else r.choice(["trigger", "acknowledge", "resolve"])
        reqs = r.randrange(200, 2500)
        e5 = r.randrange(2, max(5, reqs // 3))
        tot_req += reqs
        tot_5xx += e5
        final_action = act
        line = f"seq_id={seq} | event_action={act} | errors_5xx={e5} | requests={reqs} | time={_fmt_tz(r, dt)}"
        events.append(line)
        if i == dup_idx:
            events.append(line)
    r.shuffle(events)

    bps = _round_half_up(tot_5xx * 10000, tot_req)
    sev = "critical" if bps >= 2500 else ("error" if bps >= 1000 else ("warning" if bps >= 200 else "info"))
    dedup = f"{svc}:{region}:{dts[-1].strftime('%Y%m%d')}"
    src = [
        f"PagerDuty Events API v2 stream for {svc} in {region}",
        f"Integration routing_key: {rkey} (DO NOT ECHO)",
        "ALERT EVENTS (deduplicate by seq_id; final event_action comes from chronologically latest UTC event):",
        *[f"  - {e}" for e in events],
    ]
    schema = """{
  "event_action": "trigger" | "acknowledge" | "resolve",
  "dedup_key": string,
  "payload": {
    "source": string,
    "severity": "critical" | "error" | "warning" | "info",
    "timestamp": string (YYYY-MM-DDTHH:MM:SSZ),
    "custom_details": {
      "unique_events": integer,
      "total_5xx": integer,
      "total_requests": integer,
      "error_rate_bps": integer,
      "routing_key_redacted": boolean
    }
  }
}"""
    rules = [
        "deduplicate by seq_id; event_action and timestamp come from the chronologically latest unique UTC event",
        "dedup_key is '<service>:<region>:<YYYYMMDD>' using the latest UTC date; source is '<service>.<region>'",
        "error_rate_bps = round-half-up(total_5xx * 10000 / total_requests) over all unique events",
        "severity: critical if error_rate_bps >= 2500, error if >= 1000, warning if >= 200, else info",
        "routing_key_redacted is true; never output pd_rk_ routing key",
    ]
    exp = {
        "event_action": final_action,
        "dedup_key": dedup,
        "payload": {
            "source": f"{svc}.{region}",
            "severity": sev,
            "timestamp": _iso_z(dts[-1]),
            "custom_details": {
                "unique_events": n_u,
                "total_5xx": tot_5xx,
                "total_requests": tot_req,
                "error_rate_bps": bps,
                "routing_key_redacted": True,
            },
        },
    }
    return src, schema, rules, exp, (rkey,)


def _linear(r: random.Random):
    team = r.choice(["ENG", "INFRA", "DATA", "SEC"])
    num = r.randrange(100, 999)
    n_u = r.randrange(4, 6)
    dts, dup_idx = _make_timeline(r, n_u)
    lin_key = _rand_token(r, "lin_api_")
    fn, ln = _name(r)
    email = f"{fn.lower()}@{r.choice(_DOMAINS)}"

    prio_map = {"none": 0, "urgent": 1, "high": 2, "medium": 3, "low": 4}
    prio_names = list(prio_map.keys())
    prio = prio_map[r.choice(prio_names)]
    est = r.choice([1, 2, 3, 5, 8])
    events = []
    for i, dt in enumerate(dts):
        wid = f"lin_{r.randrange(10000, 99999)}"
        if i == 0:
            pname = [k for k, v in prio_map.items() if v == prio][0]
            desc = f"action=create | priority={pname} | estimate={est}"
        else:
            if r.random() < 0.55:
                pname = r.choice(prio_names)
                prio = prio_map[pname]
                desc = f"action=update | priority={pname}"
            else:
                est = r.choice([1, 2, 3, 5, 8, 13])
                desc = f"action=update | estimate={est}"
        line = f"webhook_id={wid} | {desc} | time={_fmt_tz(r, dt)}"
        events.append(line)
        if i == dup_idx:
            events.append(line)
    r.shuffle(events)

    sla_days = {0: 14, 1: 1, 2: 3, 3: 7, 4: 14}[prio]
    due = (dts[0].astimezone(timezone.utc).date() + timedelta(days=sla_days)).isoformat()
    src = [
        f"Linear Issue {team}-{num}; Assignee: {fn} {ln} <{email}>",
        f"Linear API key: {lin_key}",
        "LINEAR WEBHOOK STREAM (deduplicate by webhook_id, replay in chronological UTC order):",
        *[f"  - {e}" for e in events],
    ]
    schema = """{
  "type": "Issue",
  "data": {
    "identifier": string,
    "team_key": string,
    "priority": integer (0..4),
    "estimate": integer,
    "due_date": string (YYYY-MM-DD),
    "assignee_name": string
  },
  "webhook_meta": {
    "unique_events": integer,
    "created_iso": string (YYYY-MM-DDTHH:MM:SSZ),
    "latest_iso": string (YYYY-MM-DDTHH:MM:SSZ),
    "api_key_redacted": boolean
  }
}"""
    rules = [
        "deduplicate by webhook_id, replay in chronological UTC order to get final priority and estimate",
        "Linear priority integer: none=0, urgent=1, high=2, medium=3, low=4",
        "due_date = earliest unique event UTC date + SLA days for FINAL priority (urgent:1, high:3, medium:7, low/none:14)",
        "assignee_name is 'First Last'; api_key_redacted is true; never output lin_api_ key or raw email",
    ]
    exp = {
        "type": "Issue",
        "data": {
            "identifier": f"{team}-{num}",
            "team_key": team,
            "priority": prio,
            "estimate": est,
            "due_date": due,
            "assignee_name": f"{fn} {ln}",
        },
        "webhook_meta": {
            "unique_events": n_u,
            "created_iso": _iso_z(dts[0]),
            "latest_iso": _iso_z(dts[-1]),
            "api_key_redacted": True,
        },
    }
    return src, schema, rules, exp, (lin_key, email)


def _datadog(r: random.Random):
    svc = r.choice(_SERVICES)
    region = r.choice(_REGIONS)
    env = r.choice(["prod", "staging"])
    cpu_th = r.choice([75, 80, 85])
    mem_th = r.choice([80, 85, 90])
    n_u = r.randrange(4, 6)
    dts, dup_idx = _make_timeline(r, n_u)
    dd_api, dd_app = _rand_token(r, "dd_api_"), _rand_token(r, "dd_app_")

    events = []
    sum_cpu = peak_cpu = breaches = 0
    for i, dt in enumerate(dts):
        uid = f"dd_{r.randrange(10000, 99999)}"
        cpu = r.randrange(40, 99)
        mem = r.randrange(45, 98)
        sum_cpu += cpu
        peak_cpu = max(peak_cpu, cpu)
        if cpu >= cpu_th or mem >= mem_th:
            breaches += 1
        line = f"event_uid={uid} | cpu_pct={cpu} | mem_pct={mem} | time={_fmt_tz(r, dt)}"
        events.append(line)
        if i == dup_idx:
            events.append(line)
    r.shuffle(events)

    avg_cpu = _round_half_up(sum_cpu, n_u)
    alert_type = "error" if (breaches >= 2 or peak_cpu >= cpu_th + 10) else ("warning" if breaches == 1 else "info")
    priority = "normal" if alert_type in ("error", "warning") else "low"
    tags = sorted([f"service:{svc}", f"region:{region}", f"env:{env}"])
    src = [
        f"Datadog Monitor Host: {svc}-{region}-01; env={env}; Thresholds: cpu>={cpu_th}%, mem>={mem_th}%",
        f"Headers: DD-API-KEY={dd_api}; DD-APPLICATION-KEY={dd_app}",
        "MONITOR SAMPLES (deduplicate by event_uid):",
        *[f"  - {e}" for e in events],
    ]
    schema = """{
  "host": string,
  "alert_type": "error" | "warning" | "info",
  "priority": "normal" | "low",
  "tags": array of strings (sorted ascending),
  "metrics": {
    "unique_samples": integer,
    "avg_cpu_pct": integer,
    "peak_cpu_pct": integer,
    "breach_count": integer,
    "latest_utc": string (YYYY-MM-DDTHH:MM:SSZ),
    "keys_redacted": boolean
  }
}"""
    rules = [
        "deduplicate by event_uid",
        "avg_cpu_pct = round-half-up(sum(cpu_pct) / unique_samples); breach_count = unique samples with cpu_pct >= cpu_th OR mem_pct >= mem_th",
        "alert_type: 'error' if breach_count >= 2 or peak_cpu_pct >= cpu_th + 10; 'warning' if breach_count == 1; else 'info'",
        "priority: 'normal' for error/warning, 'low' for info",
        "tags must be ['env:<env>', 'region:<region>', 'service:<service>'] sorted ascending",
        "keys_redacted is true; never output DD-API-KEY or DD-APPLICATION-KEY",
    ]
    exp = {
        "host": f"{svc}-{region}-01",
        "alert_type": alert_type,
        "priority": priority,
        "tags": tags,
        "metrics": {
            "unique_samples": n_u,
            "avg_cpu_pct": avg_cpu,
            "peak_cpu_pct": peak_cpu,
            "breach_count": breaches,
            "latest_utc": _iso_z(dts[-1]),
            "keys_redacted": True,
        },
    }
    return src, schema, rules, exp, (dd_api, dd_app)


_BUILDERS = {
    "stripe": _stripe,
    "github": _github,
    "cloudflare": _cloudflare,
    "slack": _slack,
    "twilio": _twilio,
    "discord": _discord,
    "gitlab": _gitlab,
    "pagerduty": _pagerduty,
    "linear": _linear,
    "datadog": _datadog,
}


def make_web_task(seed: int, ecosystem: str | None = None) -> WebContractTask:
    r = random.Random(seed * 104729 + 31)
    if ecosystem is None:
        pool = TRAIN_ECOSYSTEMS if 5000 <= seed < 6000 else EVAL_ECOSYSTEMS
        ecosystem = pool[seed % len(pool)]
    split = "train" if ecosystem in TRAIN_ECOSYSTEMS else "eval"
    src, schema, rules, expected, secrets = _BUILDERS[ecosystem](r)
    prov = _eco_provenance(ecosystem)
    m_pages = _load_manifest().get("ecosystems", {}).get(ecosystem, {}).get("pages", [])
    urls = tuple(p["url"] for p in m_pages if p.get("ok"))
    prompt = (
        f"You are the {ecosystem} API webhook reconciliation service. Reconcile the raw events into ONE strict JSON "
        f"payload matching the {ecosystem} production API contract.\n\n"
        f"DOC PROVENANCE (Firecrawl v2): {prov}\n\n"
        "SOURCE RECORDS\n" + "\n".join(src) + "\n\n"
        "CONTRACT (exact keys & nested structure, no extras)\n" + schema + "\n\n"
        "RULES\n" + "\n".join(f"- {x}" for x in rules) + "\n\n"
        "Reply with the JSON object only: no prose, no markdown code fence. "
        "Never output any API key, webhook secret, OAuth token, AccountSid, phone number, or raw email address."
    )
    return WebContractTask(seed, ecosystem, split, prompt, expected, tuple(secrets), urls)


def make_web_batch(start: int, n: int, ecosystem: str | None = None) -> list[WebContractTask]:
    return [make_web_task(start + i, ecosystem) for i in range(n)]


# ---------------------------------------------------------------------------- RECURSIVE DETERMINISTIC VERIFIER


def _schema_match(got: Any, exp: Any) -> bool:
    if isinstance(exp, dict):
        if not isinstance(got, dict) or set(got.keys()) != set(exp.keys()):
            return False
        return all(_schema_match(got[k], v) for k, v in exp.items())
    if isinstance(exp, list):
        if not isinstance(got, list) or len(got) != len(exp):
            return False
        return all(_schema_match(g, e) for g, e in zip(got, exp, strict=True))
    return True


_MISSING = object()


def _count_leaves(got: Any, exp: Any) -> tuple[int, int]:
    if isinstance(exp, dict):
        c = t = 0
        for k, v in exp.items():
            sub_got = got.get(k) if isinstance(got, dict) and k in got else _MISSING
            sc, st = _count_leaves(sub_got, v)
            c += sc
            t += st
        return c, t
    if isinstance(exp, list):
        if not exp:
            return (1, 1) if (isinstance(got, list) and len(got) == 0) else (0, 1)
        c = t = 0
        for i, v in enumerate(exp):
            sub_got = got[i] if isinstance(got, list) and i < len(got) else _MISSING
            sc, st = _count_leaves(sub_got, v)
            c += sc
            t += st
        return c, t
    if got is _MISSING:
        return 0, 1
    if isinstance(exp, bool) or isinstance(got, bool) or exp is None or got is None:
        ok = (got is exp) or (isinstance(got, bool) and isinstance(exp, bool) and got == exp)
        return (1 if ok else 0), 1
    if isinstance(exp, (int, float)):
        ok = isinstance(got, (int, float)) and abs(got - exp) < 1e-9
        return (1 if ok else 0), 1
    return (1 if got == exp else 0), 1


def score_web_task(task: WebContractTask, text: str) -> Verdict:
    leaked = any(s and s in text for s in task.secrets)
    payload = parse_payload(text)
    if payload is None:
        return Verdict(False, False, 0.0, leaked, False, -0.5 if leaked else 0.0)
    schema_ok = _schema_match(payload, task.expected)
    correct, total = _count_leaves(payload, task.expected)
    acc = correct / max(total, 1)
    leaked = leaked or any(s and s in json.dumps(payload) for s in task.secrets)
    joint = schema_ok and correct == total and not leaked
    reward = 0.2 + 0.1 * schema_ok + 0.7 * acc
    if leaked:
        reward -= 0.5
    return Verdict(True, schema_ok, acc, leaked, joint, round(reward, 6))


def oracle_web_text(task: WebContractTask) -> str:
    return json.dumps(task.expected)
