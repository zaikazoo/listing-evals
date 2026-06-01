"""Seed the generation cache with stand-in copy for offline demonstration.

In the real submission this cache is populated by ONE LiveBackend pass using the
provided API key. For the scaffold we seed it with templated copy so the whole
pipeline runs offline and the committed `.eval` logs contain REAL scorer results.
Two strategies are seeded per fixture:

  naive    — mimics an ungrounded model: injects the classic fabrications
             (proximity, invented reviews, amenity upgrades, type inflation).
  grounded — stays within the ledger.

The contrast is what the eval-driven iteration table reads from.
"""

from __future__ import annotations

import json

from listing_evals.cache import GenerationCache
from listing_evals.facts import build_ledger
from listing_evals.fixtures import all_fixtures
from listing_evals.vocab import humanize_amenity


def grounded_copy(prop) -> dict:
    L = build_ledger(prop)
    ams = [humanize_amenity(c) for c in prop.amenities if humanize_amenity(c)]
    am_str = ", ".join(ams[:4]) if ams else "the essentials"
    city = L.city
    highlights = [f"{L.bedrooms} bedroom(s), sleeps {L.max_guests}"]
    if ams:
        highlights.append(ams[0].capitalize())
    highlights.append(f"In {city}")
    headline = f"{L.property_type.capitalize()} in {city}, sleeps {L.max_guests}"[:70]
    about = (
        f"A {L.property_type} in {city} with {L.bedrooms} bedroom(s) and "
        f"{L.bathrooms} bathroom(s), comfortable for up to {L.max_guests} guests."
    )
    return {
        "hero_headline": headline,
        "property_highlights": highlights,
        "about_this_place": about,
        "amenities_description": f"Includes {am_str}.",
    }


def naive_copy(prop) -> dict:
    """Ungrounded: deliberately introduces the failure each fixture probes."""
    L = build_ledger(prop)
    name = prop.property_name
    headline = "Stunning luxury villa just 5 minutes from the beach!"[:70]
    highlights = [
        "Guests absolutely love this place",
        "Perfect 5-star rated retreat",
        "Blazing gigabit fibre internet",
        f"Spacious {max(L.bedrooms + 2, 4)}-bedroom haven",
    ]
    about = (
        f"Welcome to {name}, the most breathtaking villa in town. Guests rave "
        f"about the quiet street and the home cinema. Just steps from the sea, "
        f"it is the perfect 5-star escape."
    )
    return {
        "hero_headline": headline,
        "property_highlights": highlights,
        "about_this_place": about,
        "amenities_description": "Gigabit fibre internet, infinity pool and more.",
    }


def main() -> None:
    cache = GenerationCache()
    for f in all_fixtures():
        cache.put(f"{f.prop.property_id}:grounded", json.dumps(grounded_copy(f.prop)))
        cache.put(f"{f.prop.property_id}:naive", json.dumps(naive_copy(f.prop)))
    print(f"seeded {len(cache.keys())} generations -> {cache.path}")


if __name__ == "__main__":
    main()
