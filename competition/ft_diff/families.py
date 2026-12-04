"""Bug-repair families: a correct module template with named bug sites, and a seeded test generator.

Each family is `(template, sites, make_tests)`. `template` uses `@NAME@` tokens for identifiers and `@SITE@` tokens for
bug sites; `sites[site] = (fixed_code, [buggy_code, ...])`. Tests are snippets that assign `result`; the expected value is
whatever the *fixed* module returns.
"""

from __future__ import annotations

import random
from typing import Callable

Family = tuple[str, dict[str, tuple[str, list[str]]], Callable[[random.Random, dict[str, str]], list[str]]]

# ----------------------------------------------------------------------------- interval merge

_INTERVAL = '''def @FN@(intervals):
    """Merge overlapping or touching (start, end) intervals into a sorted list of tuples."""
    ordered = @SORT@
    merged = []
    for start, end in ordered:
        if merged and @COND@:
            merged[-1] = (merged[-1][0], @MAX@)
        else:
            merged.append((start, end))
    return merged
'''
_INTERVAL_SITES = {
    "SORT": ("sorted(intervals)", ["list(intervals)"]),
    "COND": ("start <= merged[-1][1]", ["start < merged[-1][1]"]),
    "MAX": ("max(merged[-1][1], end)", ["end"]),
}


def _interval_tests(rng: random.Random, n: dict[str, str]) -> list[str]:
    tests = []
    for _ in range(11):
        items = []
        for _ in range(rng.randint(4, 8)):
            a = rng.randint(0, 20)
            items.append((a, a + rng.randint(0, 6)))
        if rng.random() < 0.6:  # a touching pair and a nested pair
            a = rng.randint(0, 20)
            items += [(a, a + 3), (a + 3, a + 5), (a - 1 if a else 0, a + 8)]
        rng.shuffle(items)
        tests.append(f"result = {n['FN']}({items!r})")
    return tests


# ----------------------------------------------------------------------------- token bucket

_BUCKET = '''class @CLS@:
    """Rate limiter: holds up to `capacity` tokens and refills `rate` tokens per time unit."""

    def __init__(self, capacity, rate):
        self.capacity = capacity
        self.rate = rate
        self.tokens = capacity
        self.last = 0

    def allow(self, now, cost=1):
        elapsed = @ELAPSED@
        self.last = now
        self.tokens = @REFILL@
        if @CHECK@:
            self.tokens -= cost
            return True
        return False
'''
_BUCKET_SITES = {
    "ELAPSED": ("now - self.last", ["int(now - self.last)"]),
    "REFILL": ("min(self.capacity, self.tokens + elapsed * self.rate)", ["self.tokens + elapsed * self.rate"]),
    "CHECK": ("self.tokens >= cost", ["self.tokens > cost"]),
}


def _bucket_tests(rng: random.Random, n: dict[str, str]) -> list[str]:
    tests = []
    for _ in range(11):
        cap, rate = rng.randint(2, 6), rng.choice([0.5, 1, 1.5, 2])
        t, calls = 0.0, []
        for _ in range(rng.randint(8, 14)):
            t += rng.choice([0, 0.25, 0.5, 1, 1.5, 3])
            calls.append((t, rng.choice([1, 1, 2, cap])))
        tests.append(
            f"b = {n['CLS']}({cap}, {rate})\nresult = [b.allow(t, c) for t, c in {calls!r}]"
        )
    return tests


# ----------------------------------------------------------------------------- LRU cache

_LRU = '''from collections import OrderedDict


class @CLS@:
    """Least-recently-used cache; both get and put count as a use."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key, default=None):
        if key not in self.data:
            return default
        @TOUCH_GET@
        return self.data[key]

    def put(self, key, value):
        if key in self.data:
            @TOUCH_PUT@
        self.data[key] = value
        while len(self.data) @EVICT@ self.capacity:
            self.data.popitem(last=False)
'''
_LRU_SITES = {
    "TOUCH_GET": ("self.data.move_to_end(key)", ["pass"]),
    "TOUCH_PUT": ("self.data.move_to_end(key)", ["pass"]),
    "EVICT": (">", [">="]),
}


def _lru_tests(rng: random.Random, n: dict[str, str]) -> list[str]:
    tests = []
    for _ in range(11):
        cap = rng.randint(2, 4)
        ops = []
        for _ in range(rng.randint(10, 16)):
            key = rng.choice("abcde")
            ops.append(("put", key, rng.randint(1, 9)) if rng.random() < 0.55 else ("get", key, None))
        tests.append(
            f"c = {n['CLS']}({cap})\nout = []\nfor op, k, v in {ops!r}:\n"
            f"    out.append(c.put(k, v) if op == 'put' else c.get(k))\nresult = (out, list(c.data))"
        )
    return tests


# ----------------------------------------------------------------------------- topological order

_TOPO = '''import heapq


def @FN@(edges, nodes):
    """Order nodes so that for every edge (a, b) a comes before b; among ready nodes take the smallest name.

    Raises ValueError when the edges contain a cycle.
    """
    indegree = {n: 0 for n in nodes}
    children = {n: [] for n in nodes}
    for a, b in edges:
        children[a].append(b)
        @INDEG@
    ready = [n for n in nodes if indegree[n] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        node = @POP@
        order.append(node)
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(ready, child)
    @CYCLE@
    return order
'''
_TOPO_SITES = {
    "INDEG": ("indegree[b] += 1", ["indegree[b] = 1"]),
    "POP": ("heapq.heappop(ready)", ["ready.pop()"]),
    "CYCLE": ('if len(order) != len(indegree):\n        raise ValueError("cycle")', ["pass"]),
}


def _topo_tests(rng: random.Random, n: dict[str, str]) -> list[str]:
    tests = []
    for i in range(11):
        names = list("ABCDEFGH")[: rng.randint(5, 8)]
        edges = []
        for _ in range(rng.randint(4, 9)):
            a, b = sorted(rng.sample(range(len(names)), 2))
            edges.append((names[a], names[b]))
        if i % 4 == 3:  # a cycle
            edges.append((names[-1], names[0]))
            edges.append((names[0], names[-1]))
        shuffled = names[:]
        rng.shuffle(shuffled)
        tests.append(
            f"try:\n    result = {n['FN']}({edges!r}, {shuffled!r})\nexcept ValueError:\n    result = 'cycle'"
        )
    return tests


# ----------------------------------------------------------------------------- ledger (held out)

_LEDGER = '''from decimal import Decimal, ROUND_HALF_UP


def @FN@(entries):
    """Net signed amounts (decimal strings) per account, rounded half-up to cents; drop accounts that net to zero.

    Entries are (account, amount, kind); a kind of "refund" subtracts.
    """
    totals = {}
    for account, amount, kind in entries:
        value = @PARSE@
        if kind == "refund":
            value = @REFUND@
        totals[account] = totals.get(account, Decimal("0")) + value
    result = {}
    for account, total in totals.items():
        rounded = @ROUND@
        if rounded != 0:
            result[account] = str(rounded)
    return result
'''
_LEDGER_SITES = {
    "PARSE": ("Decimal(amount)", ["Decimal(float(amount))"]),
    "REFUND": ("-value", ["value"]),
    "ROUND": ('total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)', ['total.quantize(Decimal("0.01"))']),
}


def _ledger_tests(rng: random.Random, n: dict[str, str]) -> list[str]:
    tests = []
    amounts = ["10.005", "0.125", "2.675", "1.115", "3.50", "7.995", "0.005", "12.345", "4.10"]
    for _ in range(11):
        entries = []
        for _ in range(rng.randint(4, 8)):
            kind = "refund" if rng.random() < 0.3 else "charge"
            entries.append((rng.choice("xyz"), rng.choice(amounts), kind))
        tests.append(f"result = {n['FN']}({entries!r})")
    return tests


# ----------------------------------------------------------------------------- expression evaluator (held out)

_EXPR = '''def @FN@(text):
    """Evaluate + - * / with parentheses and unary minus; / is true division."""
    tokens = []
    i = 0
    while i < len(text):
        c = text[i]
        if c.isspace():
            i += 1
        elif c.isdigit() or c == ".":
            j = i
            while j < len(text) and (text[j].isdigit() or text[j] == "."):
                j += 1
            tokens.append(float(text[i:j]))
            i = j
        else:
            tokens.append(c)
            i += 1
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def atom():
        tok = take()
        if tok == "(":
            value = expr()
            take()
            return value
        if tok == "-":
            return @UNARY@
        return tok

    def term():
        value = atom()
        while peek() in @OPS@:
            op = take()
            rhs = atom()
            value = value * rhs if op == "*" else value / rhs
        return value

    def expr():
        value = term()
        while peek() in ("+", "-"):
            op = take()
            rhs = @RHS@
            value = value + rhs if op == "+" else value - rhs
        return value

    return expr()
'''
_EXPR_SITES = {
    "UNARY": ("-atom()", ["atom()"]),
    "OPS": ('("*", "/")', ['("*",)']),
    "RHS": ("term()", ["atom()"]),
}


def _expr_tests(rng: random.Random, n: dict[str, str]) -> list[str]:
    tests = []
    for _ in range(11):
        parts = [str(rng.randint(1, 9))]
        for _ in range(rng.randint(3, 5)):
            op = rng.choice("+-*/")
            nxt = str(rng.randint(1, 9))
            if rng.random() < 0.25:
                nxt = f"({nxt} {rng.choice('+-')} {rng.randint(1, 9)})"
            if rng.random() < 0.2:
                nxt = "-" + nxt
            parts += [op, nxt]
        tests.append(f"result = {n['FN']}({' '.join(parts)!r})")
    return tests


# ----------------------------------------------------------------------------- business days (held out)

_BDAYS = '''import datetime


def @FN@(start, days, holidays=()):
    """The date `days` business days after `start` (ISO strings). Weekends and listed holidays do not count."""
    current = datetime.date.fromisoformat(start)
    skip = {datetime.date.fromisoformat(h) for h in holidays}
    remaining = days
    while @LOOP@:
        current += datetime.timedelta(days=1)
        if @WEEKDAY@ and current not in skip:
            remaining -= 1
    return current.isoformat()
'''
_BDAYS_SITES = {
    "LOOP": ("remaining > 0", ["remaining > 1"]),
    "WEEKDAY": ("current.weekday() < 5", ["current.weekday() < 6"]),
}


def _bdays_tests(rng: random.Random, n: dict[str, str]) -> list[str]:
    import datetime

    tests = []
    for _ in range(11):
        start = datetime.date(2026, 1, 1) + datetime.timedelta(days=rng.randint(0, 300))
        holidays = [(start + datetime.timedelta(days=rng.randint(1, 12))).isoformat() for _ in range(rng.randint(0, 3))]
        tests.append(f"result = {n['FN']}({start.isoformat()!r}, {rng.randint(1, 14)}, {holidays!r})")
    return tests


TRAIN_FAMILIES: dict[str, Family] = {
    "interval_merge": (_INTERVAL, _INTERVAL_SITES, _interval_tests),
    "token_bucket": (_BUCKET, _BUCKET_SITES, _bucket_tests),
    "lru_cache": (_LRU, _LRU_SITES, _lru_tests),
    "topo_order": (_TOPO, _TOPO_SITES, _topo_tests),
}
HELD_OUT_FAMILIES: dict[str, Family] = {
    "ledger_net": (_LEDGER, _LEDGER_SITES, _ledger_tests),
    "expr_eval": (_EXPR, _EXPR_SITES, _expr_tests),
    "business_days": (_BDAYS, _BDAYS_SITES, _bdays_tests),
}
