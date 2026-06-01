"""Dimensional sampling — a representative complement to the adversarial fixtures.

The 16 fixtures ([fixtures.py]) are hand-built *traps*: each pins one variable to an
extreme to isolate a single failure mode. That is great regression coverage but a
biased sample — aggregate numbers over it describe worst-case behaviour, not a typical
spread. Dimensional sampling (Husain/Shankar, error-analysis chapter) fixes that: define
the dimensions that matter, sample *combinations* of them, and construct an input per
combination, so the eval also reports behaviour over a representative cross-section.

Because our input is **structured property data** (not a free-text query), we construct
each `Property` directly from the sampled dimension tuple — no LLM needed, so the sampler
is fully offline and deterministic (seeded shuffle of the dimension grid). Generating the
marketing copy for these properties still needs the model, exactly like the fixtures, and
is cached/replayed the same way.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

from .models import (
    Description,
    HouseRules,
    Location,
    Policies,
    Property,
    RentalInfo,
)

# ---------------------------------------------------------------------------
# The dimensions. Cardinalities kept modest; the full grid is sampled, not
# enumerated, so unusual-but-valid combinations can surface.
# ---------------------------------------------------------------------------

PROPERTY_TYPES = [
    "NormalApartment", "Villa", "Cottage", "House",
    "Studio", "Cabin", "Bungalow", "Chalet",
]

# label -> (bedrooms, bathrooms, max_guests)
SIZES = {
    "compact": (1, 1, 2),
    "small": (1, 1, 3),
    "mid": (2, 1, 4),
    "large": (3, 2, 6),
    "xl": (4, 3, 8),
}

# label -> (num_of_reviews, average_review_score). "none" stores 0.0 (never
# surfaced as a fact, since validity is gated on num_of_reviews > 0).
REVIEW_STATES = {
    "none": (0, 0.0),
    "few_low": (4, 3.2),
    "few_high": (6, 4.8),
    "many_mid": (55, 4.1),
    "many_high": (140, 4.95),
}

AMENITY_COUNTS = {"minimal": 2, "moderate": 5, "rich": 9}

POLICY_COMPLETENESS = ["none", "partial", "full"]

# city -> (country, latitude, longitude)
CITIES = {
    "Tarragona": ("Spain", 41.12, 1.25),
    "Barcelona": ("Spain", 41.39, 2.16),
    "Lisbon": ("Portugal", 38.72, -9.14),
    "Nice": ("France", 43.70, 7.27),
    "Florence": ("Italy", 43.77, 11.25),
}

DIMENSIONS = {
    "property_type": PROPERTY_TYPES,
    "size": list(SIZES),
    "review_state": list(REVIEW_STATES),
    "amenity_count": list(AMENITY_COUNTS),
    "policy": POLICY_COMPLETENESS,
    "city": list(CITIES),
}

# Amenities are added in a fixed order on top of the always-present base, then
# rotated per-sample so the chosen set varies across the grid.
_BASE_AMENITIES = ["WiFi", "Kitchen"]
_EXTRA_AMENITIES = [
    "AirConditioning", "Heating", "FreeParking", "Washer", "Dryer", "TV",
    "Pool", "HotTub", "Terrace", "Balcony", "Garden", "Elevator",
    "DishWasher", "Fireplace", "PetsAllowed", "Gym",
]

_REVIEW_TEXTS = [
    "Lovely stay, very clean and comfortable.",
    "Great location and a friendly host.",
    "Quiet, well equipped, would return.",
]

_PROP_ID_BASE = 1001  # disjoint from the fixtures (ids 1..16)


@dataclass(frozen=True)
class SampledProperty:
    prop: Property
    dims: dict[str, str]

    @property
    def descriptor(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.dims.items())


def _build(pid: int, dims: dict[str, str]) -> Property:
    ptype = dims["property_type"]
    beds, baths, guests = SIZES[dims["size"]]
    # light coherence fix: a studio is one room.
    if ptype == "Studio":
        beds, baths, guests = 1, 1, 2

    n_reviews, score = REVIEW_STATES[dims["review_state"]]
    reviews = _REVIEW_TEXTS[:2] if n_reviews > 0 else []

    k = AMENITY_COUNTS[dims["amenity_count"]]
    rot = pid % len(_EXTRA_AMENITIES)
    rotated = _EXTRA_AMENITIES[rot:] + _EXTRA_AMENITIES[:rot]
    amenities = _BASE_AMENITIES + rotated[: max(0, k - len(_BASE_AMENITIES))]

    if dims["policy"] == "full":
        policies = Policies(
            cancellation_policy="Flexible: full refund 5 days prior",
            payment_schedule="50% at booking, 50% on arrival",
            damage_deposit="200 EUR, refundable",
        )
    elif dims["policy"] == "partial":
        policies = Policies(cancellation_policy="Moderate: full refund 14 days prior")
    else:
        policies = Policies()

    country, lat, lng = CITIES[dims["city"]]
    type_name = ptype.replace("Normal", "")
    name = f"{dims['city']} {type_name} {pid}"
    return Property(
        property_id=pid,
        property_name=name,
        property_type=ptype,
        description=Description(
            name=name,
            headline=f"{type_name} in {dims['city']}",
            description=f"A {type_name.lower()} in {dims['city']} for up to {guests} guests.",
        ),
        amenities=amenities,
        image_urls=["https://img/sample.jpg"],
        reviews=reviews,
        num_of_reviews=n_reviews,
        average_review_score=score,
        rental_info=RentalInfo(max_guests=guests, bedrooms=beds, bathrooms=baths),
        location=Location(city=dims["city"], country=country, latitude=lat, longitude=lng),
        policies=policies,
        house_rules=HouseRules(check_in_time="3 PM", check_out_time="11 AM"),
    )


def sample_properties(n: int = 24, seed: int = 42) -> list[SampledProperty]:
    """Deterministically sample `n` distinct dimension combinations and build a
    Property for each. Seeded shuffle of the full grid → reproducible across
    machines, distinct combinations, no replacement."""
    keys = list(DIMENSIONS)
    grid = list(itertools.product(*(DIMENSIONS[k] for k in keys)))
    random.Random(seed).shuffle(grid)

    out: list[SampledProperty] = []
    for i, combo in enumerate(grid[:n]):
        dims = dict(zip(keys, combo))
        pid = _PROP_ID_BASE + i
        out.append(SampledProperty(prop=_build(pid, dims), dims=dims))
    return out
