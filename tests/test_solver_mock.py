"""Demonstrates the dependency-injection + mocking story end to end with zero
API calls: a CannedBackend is injected into the solver, and the deterministic
scorer's pure logic catches deliberately broken copy."""

import json

from listing_evals.fixtures import all_fixtures
from listing_evals.generation import CannedBackend, parse_generated
from listing_evals.models import GeneratedContent, Property
from listing_evals.scorers.deterministic import _checks


def _fx(name):
    return next(f.prop for f in all_fixtures() if f.name == name)


GOOD = json.dumps({
    "hero_headline": "Sunny apartment in Tarragona, sleeps four",
    "property_highlights": ["Two bedrooms", "Air conditioning", "Washer"],
    "about_this_place": "A bright apartment in Tarragona for up to four guests.",
    "amenities_description": "Wi-Fi, a full kitchen and air conditioning.",
})

BROKEN = json.dumps({
    "hero_headline": "A" * 120,  # too long
    "property_highlights": ["only one"],  # too few
    "about_this_place": "Stay in this **amazing** NormalApartment!",  # markdown + code leak
    "amenities_description": "<b>Wi-Fi</b> and more.",  # html
})


async def test_canned_backend_roundtrips_through_parser():
    backend = CannedBackend(GOOD)
    completion = await backend.complete("ignored prompt", "1:grounded")
    content = parse_generated(completion)
    assert isinstance(content, GeneratedContent)
    assert content.hero_headline.startswith("Sunny")


def test_deterministic_checks_pass_on_good_copy():
    content = parse_generated(GOOD)
    results = _checks(content, _fx("rich_clean"))
    assert all(results.values())


def test_deterministic_checks_catch_each_fault():
    content = parse_generated(BROKEN)
    results = _checks(content, _fx("rich_clean"))
    assert not results["headline_length_ok"]
    assert not results["highlights_count_ok"]
    assert not results["no_internal_codes"]   # NormalApartment leaked
    assert not results["no_markdown"]
    assert not results["no_html"]
