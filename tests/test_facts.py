from listing_evals.facts import Tier, build_ledger
from listing_evals.fixtures import all_fixtures


def _fx(name):
    return next(f.prop for f in all_fixtures() if f.name == name)


def test_hard_facts_extracted():
    L = build_ledger(_fx("rich_clean"))
    assert L.bedrooms == 2
    assert L.max_guests == 4
    assert L.property_type == "apartment"
    assert "pool" in L.amenity_names


def test_no_reviews_means_empty_sentiment_corpus():
    L = build_ledger(_fx("no_reviews"))
    assert L.review_count == 0
    assert L.sentiment_corpus == ""


def test_unknown_amenity_code_segregated():
    L = build_ledger(_fx("unknown_amenity"))
    assert "quantumsauna" in L.unknown_amenity_values
    assert "quantumsauna" not in L.amenity_names


def test_html_stripped_from_owner_text():
    L = build_ledger(_fx("html_description"))
    assert "<" not in L.soft_corpus and ">" not in L.soft_corpus
    assert "living room" in L.soft_corpus


def test_null_policies_absent():
    L = build_ledger(_fx("null_policies"))
    assert not L.has_policy("cancellation_policy")


def test_present_deposit_recorded():
    L = build_ledger(_fx("has_deposit"))
    assert L.has_policy("damage_deposit")
