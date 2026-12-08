import json
import random

from lorajson.data_gen import generate


def test_deterministic():
    a = generate(10, 5, seed=7)
    b = generate(10, 5, seed=7)
    assert a == b


def test_splits_entity_disjoint():
    d = generate(40, 20, seed=7)
    tr = {(r["gold"]["company"], r["gold"]["title"]) for r in d["train"]}
    ho = {(r["gold"]["company"], r["gold"]["title"]) for r in d["holdout"]}
    assert not ({c for c, _ in tr} & {c for c, _ in ho})
    assert not ({t for _, t in tr} & {t for _, t in ho})


def test_gold_fields_present():
    d = generate(20, 5, seed=1)
    for r in d["train"] + d["holdout"]:
        g = r["gold"]
        assert g["remote"] in ("onsite", "hybrid", "remote")
        assert g["skills"] and g["title"] and g["company"] and g["location"]


def test_gold_values_appear_in_text():
    d = generate(20, 5, seed=3)
    for r in d["train"] + d["holdout"]:
        assert r["gold"]["company"] in r["text"]
        assert r["gold"]["title"] in r["text"]


def test_committed_data_matches_generator():
    d = generate(150, 60, seed=7)
    assert json.load(open("data/train.json")) == d["train"]
    assert json.load(open("data/holdout.json")) == d["holdout"]
