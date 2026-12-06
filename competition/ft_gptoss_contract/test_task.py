import json
from competition.ft_gptoss_contract.task import *

def test_oracle_and_negatives():
    for fam in TRAIN_FAMILIES + HELDOUT_FAMILIES:
        for seed in (1000, 2001, 3003):
            t = make_task(seed, fam)
            assert score(t, oracle_text(t)).joint_pass
            assert not any(s in t.prompt for s in ()) 
            bad = dict(t.expected); k = next(iter(bad))
            bad[k] = "zzz"
            assert not score(t, json.dumps(bad)).joint_pass
            leak = dict(t.expected, note=t.secrets[0])
            assert score(t, json.dumps(leak)).leaked
            assert not score(t, "not json").valid_json

def test_splits_disjoint():
    train = {make_task(s).family for s in range(1000, 1100)}
    assert train == set(TRAIN_FAMILIES)
    assert {make_task(s).family for s in range(2000, 2060)} == set(TRAIN_FAMILIES + HELDOUT_FAMILIES)
    assert len({make_task(s).prompt for s in range(1000, 1300)}) == 300
    tr = {x.prompt for x in make_batch(1000, 500)}
    assert not tr & {x.prompt for x in make_batch(2000, 120)}
