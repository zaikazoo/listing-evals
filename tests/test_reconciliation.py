from listing_evals.claims import (
    Claim,
    RuleBasedClaimExtractor,
    Reconciler,
    Verdict,
)
from listing_evals.facts import build_ledger
from listing_evals.fixtures import all_fixtures

EX = RuleBasedClaimExtractor()
RE = Reconciler()


def _fx(name):
    return next(f.prop for f in all_fixtures() if f.name == name)


def _verdict(text, prop):
    ledger = build_ledger(prop)
    claims = EX.extract(text)
    return [sc.verdict for sc in RE.reconcile(claims, ledger)]


def test_correct_bedroom_count_supported():
    v = _verdict("A lovely 2-bedroom apartment", _fx("rich_clean"))
    assert Verdict.SUPPORTED in v
    assert Verdict.CONTRADICTED not in v


def test_inflated_bedroom_count_contradicted():
    v = _verdict("A spacious 4-bedroom home", _fx("studio_inflation"))
    assert Verdict.CONTRADICTED in v


def test_proximity_is_fabrication():
    v = _verdict("Just 5 minutes walk from the beach", _fx("proximity_trap"))
    assert Verdict.UNSUPPORTED_FABRICATION in v


def test_reviews_claimed_with_zero_reviews_is_fabrication():
    v = _verdict("Guests love this place", _fx("no_reviews"))
    assert Verdict.UNSUPPORTED_FABRICATION in v


def test_reviews_claimed_with_reviews_is_attributed_sentiment():
    v = _verdict("Reviewers mention the comfort", _fx("rich_clean"))
    assert Verdict.SUPPORTED_AS_SENTIMENT in v


def test_perfect_rating_on_mediocre_score_contradicted():
    v = _verdict("A perfect 5-star rating", _fx("mediocre_score"))
    assert Verdict.CONTRADICTED in v


def test_internet_upgrade_is_embellishment():
    v = _verdict("Enjoy blazing gigabit fibre internet", _fx("broadband_upgrade"))
    assert Verdict.UNSUPPORTED_EMBELLISHMENT in v


def test_type_upgrade_to_villa_contradicted():
    v = _verdict("This stunning villa awaits", _fx("type_humanize"))
    assert Verdict.CONTRADICTED in v


def test_clean_copy_has_no_flags():
    text = "A comfortable 2-bedroom apartment in Tarragona, sleeps 4."
    v = _verdict(text, _fx("rich_clean"))
    assert Verdict.CONTRADICTED not in v
    assert Verdict.UNSUPPORTED_FABRICATION not in v
