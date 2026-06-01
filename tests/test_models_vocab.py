import pytest
from pydantic import ValidationError

from listing_evals.fixtures import all_fixtures
from listing_evals.models import GeneratedContent, Property
from listing_evals.vocab import humanize_amenity, humanize_property_type


def test_all_fixtures_validate():
    fixtures = all_fixtures()
    assert len(fixtures) >= 15
    assert all(isinstance(f.prop, Property) for f in fixtures)


def test_fixture_ids_unique():
    names = [f.name for f in all_fixtures()]
    assert len(names) == len(set(names))


def test_property_requires_rental_info():
    with pytest.raises(ValidationError):
        Property(property_id=1, property_name="x", property_type="Villa")  # type: ignore


def test_type_humanized_not_leaked():
    assert humanize_property_type("NormalApartment") == "apartment"


def test_unknown_type_decamels_safely():
    assert humanize_property_type("LuxuryPenthouse") == "luxury penthouse"


def test_amenity_canonical_is_the_ceiling():
    # broadband must not resolve to anything mentioning fibre/gigabit
    name = humanize_amenity("InternetBroadband")
    assert "fibre" not in name and "gigabit" not in name


def test_unknown_amenity_returns_none():
    assert humanize_amenity("QuantumSauna") is None


def test_generated_content_sections():
    gc = GeneratedContent(
        hero_headline="h", property_highlights=["a", "b"],
        about_this_place="p", amenities_description="d",
    )
    assert set(gc.sections()) == {
        "hero_headline", "property_highlights", "about_this_place",
        "amenities_description",
    }
