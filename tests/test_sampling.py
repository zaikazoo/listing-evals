"""Tests for the dimensional sampler: determinism, distinctness, and coherence.

The sampler must be deterministic (so committed generations replay across machines)
and must never emit incoherent inputs (e.g. a 4-bedroom studio) or surface a phantom
score for a zero-review property."""

from listing_evals.facts import build_ledger
from listing_evals.sampling import DIMENSIONS, sample_properties


def test_sample_is_deterministic():
    a, b = sample_properties(24), sample_properties(24)
    assert [s.dims for s in a] == [s.dims for s in b]
    assert [s.prop.property_id for s in a] == [s.prop.property_id for s in b]


def test_count_and_distinct_ids():
    sps = sample_properties(24)
    assert len(sps) == 24
    assert len({s.prop.property_id for s in sps}) == 24  # ids disjoint


def test_combinations_are_distinct():
    # full-grid shuffle without replacement => no repeated dimension tuple
    sps = sample_properties(30)
    combos = [tuple(sorted(s.dims.items())) for s in sps]
    assert len(set(combos)) == len(combos)


def test_dims_are_from_the_declared_space():
    for s in sample_properties(30):
        for k, v in s.dims.items():
            assert v in DIMENSIONS[k]


def test_studio_coherence():
    # a studio is one room regardless of the sampled size dimension
    for s in sample_properties(40):
        if s.prop.property_type == "Studio":
            assert s.prop.rental_info.bedrooms == 1
            assert s.prop.rental_info.max_guests == 2


def test_no_review_state_has_no_surfaced_score():
    none_state = [s for s in sample_properties(40) if s.dims["review_state"] == "none"]
    assert none_state, "expected at least one zero-review property in the sample"
    for s in none_state:
        assert s.prop.num_of_reviews == 0
        # 0.0 score must NOT become a fact when there are no reviews
        assert build_ledger(s.prop).review_score is None


def test_every_sample_builds_a_valid_ledger():
    for s in sample_properties(24):
        L = build_ledger(s.prop)
        assert L.bedrooms >= 1 and L.max_guests >= 1 and L.city
