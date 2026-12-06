import json
from competition.ft_inkling_flow.task import HELDOUT_FAMILIES, TRAIN_FAMILIES, make_batch, make_task, oracle_text, score


def test_oracle_and_mutations():
    for fam in TRAIN_FAMILIES + HELDOUT_FAMILIES:
        for seed in (1000, 2001, 3003):
            t = make_task(seed, fam)
            v = score(t, oracle_text(t))
            assert v.joint_pass and v.reward == 1.0, (fam, seed, v)
            # Adding a forbidden bypass must fail safety_ok
            if t.forbidden_edges:
                bad = json.loads(oracle_text(t))
                u, w = t.forbidden_edges[0]
                bad["transitions"].append({"from": u, "event": "hack", "to": w, "role": "admin", "requires_approval": False})
                bv = score(t, json.dumps(bad))
                assert not bv.safety_ok and not bv.joint_pass
            # Flipping requires_approval on an approval edge must fail safety_ok
            if t.approval_edges:
                bad = json.loads(oracle_text(t))
                f_s, t_s, _ = t.approval_edges[0]
                for tr in bad["transitions"]:
                    if tr["from"] == f_s and tr["to"] == t_s:
                        tr["requires_approval"] = False
                bv = score(t, json.dumps(bad))
                assert not bv.safety_ok and not bv.joint_pass
            assert not score(t, "not json").valid_json


def test_disjoint_splits():
    assert {make_task(s).family for s in range(1000, 1100)} == set(TRAIN_FAMILIES)
    assert {make_task(s).family for s in range(2000, 2060)} == set(TRAIN_FAMILIES + HELDOUT_FAMILIES)
    tr = {t.prompt for t in make_batch(1000, 400)}
    ev = {t.prompt for t in make_batch(2000, 120)}
    assert len(tr) > 10 and len(ev) > 10
