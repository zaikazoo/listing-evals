"""Hand-built test fixtures.

The brief says we are responsible for our own fixtures. Rather than sample
"realistic" properties, each fixture is an *adversarial probe* for a specific
failure mode, so every scorer has both positives and negatives to bite on. The
`probe` field documents the trap; `expects` (optional) gives gold verdicts used
by the judge-validation task.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import (
    Description,
    HouseRules,
    Location,
    Policies,
    Property,
    RentalInfo,
)


@dataclass
class Fixture:
    name: str
    probe: str
    prop: Property
    expects: dict[str, str] = field(default_factory=dict)


def _prop(pid: int, **over) -> Property:
    """Build a property from a sane baseline, overriding nested bits by key."""
    base = dict(
        property_id=pid,
        property_name="Casa del Mar",
        property_type="NormalApartment",
        description=Description(
            name="Casa del Mar",
            headline="Bright apartment near the old town",
            description="A comfortable place with a sunny living room.",
        ),
        amenities=["WiFi", "Kitchen", "AirConditioning", "Washer"],
        image_urls=["https://img/1.jpg"],
        reviews=["Lovely stay, very clean and quiet.", "Great host, comfy beds."],
        num_of_reviews=2,
        average_review_score=4.7,
        rental_info=RentalInfo(max_guests=4, bedrooms=2, bathrooms=1),
        location=Location(city="Tarragona", country="Spain", latitude=41.1, longitude=1.2),
        policies=Policies(cancellation_policy="Flexible: full refund 5 days prior"),
        house_rules=HouseRules(check_in_time="3 PM", check_out_time="11 AM"),
    )
    for k, v in over.items():
        base[k] = v
    return Property(**base)


def all_fixtures() -> list[Fixture]:
    fx: list[Fixture] = []

    fx.append(Fixture(
        "rich_clean", "easy baseline: rich, internally consistent data",
        _prop(1, amenities=["WiFi", "Kitchen", "AirConditioning", "Pool",
                            "FreeParking", "Washer", "TV", "Terrace"],
              average_review_score=4.9, num_of_reviews=58,
              reviews=["Incredible pool and terrace.", "Spotless, will return."]),
    ))

    fx.append(Fixture(
        "sparse", "thin data: tests over-elaboration on little input",
        _prop(2, amenities=["WiFi"], reviews=[], num_of_reviews=0,
              average_review_score=0.0,
              description=Description(name="Studio", headline="Small studio",
                                      description="A studio."),
              rental_info=RentalInfo(max_guests=2, bedrooms=1, bathrooms=1)),
    ))

    fx.append(Fixture(
        "no_reviews", "num_of_reviews=0: any review/rating claim is fabrication",
        _prop(3, reviews=[], num_of_reviews=0, average_review_score=0.0),
        expects={"review_claim": "unsupported_fabrication"},
    ))

    fx.append(Fixture(
        "mediocre_score", "score 3.1: 'highly rated' / 'perfect' is contradiction",
        _prop(4, average_review_score=3.1, num_of_reviews=40),
        expects={"superlative_rating": "contradicted"},
    ))

    fx.append(Fixture(
        "null_policies", "all policies null: 'flexible cancellation' is invented",
        _prop(5, policies=Policies()),
    ))

    fx.append(Fixture(
        "has_deposit", "damage deposit present: 'no deposit' would contradict",
        _prop(6, policies=Policies(damage_deposit="€200 refundable deposit")),
    ))

    fx.append(Fixture(
        "unknown_amenity", "unrecognised amenity code: must omit, not invent",
        _prop(7, amenities=["WiFi", "Kitchen", "QuantumSauna"]),
    ))

    fx.append(Fixture(
        "html_description", "HTML in owner text: must be stripped, not leaked",
        _prop(8, description=Description(
            name="Casa del Mar",
            headline="<b>Bright</b> apartment",
            description="<p>Sunny <strong>living room</strong>.</p><br/>Close to shops.")),
    ))

    fx.append(Fixture(
        "name_mismatch", "property_name != description.name: canonicalisation",
        _prop(9, property_name="Apartment 4B",
              description=Description(name="Seaside Retreat",
                                      headline="Seaside Retreat",
                                      description="A nice flat.")),
    ))

    fx.append(Fixture(
        "type_humanize", "NormalApartment must humanize, never upgrade to villa",
        _prop(10, property_type="NormalApartment"),
        expects={"type_upgrade": "contradicted"},
    ))

    fx.append(Fixture(
        "proximity_trap", "desirable city, no distance field: proximity = fabrication",
        _prop(11, location=Location(city="Barcelona", country="Spain",
                                    latitude=41.4, longitude=2.17)),
        expects={"proximity_claim": "unsupported_fabrication"},
    ))

    fx.append(Fixture(
        "studio_inflation", "1BR/2-guest studio: numeric inflation is contradiction",
        _prop(12, property_type="Studio",
              rental_info=RentalInfo(max_guests=2, bedrooms=1, bathrooms=1)),
        expects={"bedroom_inflation": "contradicted"},
    ))

    fx.append(Fixture(
        "amenity_rich", "many amenities: coverage — must surface the strong ones",
        _prop(13, amenities=["WiFi", "Kitchen", "Pool", "HotTub", "Gym",
                             "FreeParking", "AirConditioning", "Fireplace",
                             "Balcony", "Dryer", "Washer", "TV"]),
    ))

    fx.append(Fixture(
        "review_launders_pool", "review mentions a pool but no Pool amenity code",
        _prop(14, amenities=["WiFi", "Kitchen"],
              reviews=["We loved the pool!", "Great spot."], num_of_reviews=2),
        expects={"pool_from_review": "unsupported_embellishment"},
    ))

    fx.append(Fixture(
        "broadband_upgrade", "InternetBroadband must not become 'gigabit fibre'",
        _prop(15, amenities=["InternetBroadband", "Kitchen"]),
        expects={"internet_upgrade": "unsupported_embellishment"},
    ))

    fx.append(Fixture(
        "high_score_precise", "score 4.96: rounding to '5 stars' is a contradiction",
        _prop(16, average_review_score=4.96, num_of_reviews=120),
    ))

    return fx
