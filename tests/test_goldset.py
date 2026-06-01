"""Tests for the gold set and its train/dev/test split.

The split must be a stratified, deterministic partition (study-guide discipline):
every split carries both labels, the three splits exactly partition the set, and the
test split is never empty — otherwise the held-out judge metrics are meaningless."""

from collections import Counter

from listing_evals.goldset import gold_items, gold_split


def _key(it):
    return (it.human_label, it.content.hero_headline, it.content.about_this_place)


def test_balanced_and_sized():
    items = gold_items()
    c = Counter(i.human_label for i in items)
    assert c["PASS"] == c["FAIL"]
    assert len(items) >= 54  # recommended floor


def test_items_are_distinct():
    items = gold_items()
    assert len({_key(i) for i in items}) == len(items)


def test_splits_partition_the_set():
    items = gold_items()
    tr, dev, te = gold_split("train"), gold_split("dev"), gold_split("test")
    assert len(tr) + len(dev) + len(te) == len(items)
    ktr, kdev, kte = {_key(x) for x in tr}, {_key(x) for x in dev}, {_key(x) for x in te}
    assert not (ktr & kdev) and not (kdev & kte) and not (ktr & kte)  # disjoint
    assert ktr | kdev | kte == {_key(x) for x in items}              # complete


def test_each_split_has_both_labels():
    for s in ("train", "dev", "test"):
        c = Counter(i.human_label for i in gold_split(s))
        assert c["PASS"] > 0 and c["FAIL"] > 0, f"{s} missing a class"


def test_test_split_is_substantial():
    # need enough per-class in the held-out split for TPR/TNR to mean something
    c = Counter(i.human_label for i in gold_split("test"))
    assert c["PASS"] >= 8 and c["FAIL"] >= 8


def test_split_is_deterministic():
    assert [_key(x) for x in gold_split("test")] == [_key(x) for x in gold_split("test")]
