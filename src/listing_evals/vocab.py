"""Controlled vocabulary: internal codes -> human-readable canonical names.

Two disciplines encoded here:
  1. Humanize the code ("NormalApartment" -> "apartment") so codes never leak.
  2. Do NOT upgrade ("InternetBroadband" -> "high-speed internet", NOT "gigabit
     fibre"). The canonical name is the *strongest* claim the copy may make about
     that code. Anything beyond it is an unsupported embellishment.
"""

from __future__ import annotations

PROPERTY_TYPE_NAMES: dict[str, str] = {
    "NormalApartment": "apartment",
    "Villa": "villa",
    "Cottage": "cottage",
    "House": "house",
    "Studio": "studio",
    "Cabin": "cabin",
    "Bungalow": "bungalow",
    "Chalet": "chalet",
}

# Canonical name = the ceiling claim for each amenity code.
AMENITY_NAMES: dict[str, str] = {
    "BathroomAndLaundry": "bathroom and laundry facilities",
    "DishWasher": "dishwasher",
    "InternetBroadband": "broadband internet",
    "WiFi": "Wi-Fi",
    "AirConditioning": "air conditioning",
    "Heating": "heating",
    "Kitchen": "kitchen",
    "FreeParking": "free parking",
    "Pool": "pool",
    "HotTub": "hot tub",
    "Washer": "washing machine",
    "Dryer": "dryer",
    "TV": "TV",
    "Elevator": "elevator",
    "Balcony": "balcony",
    "Terrace": "terrace",
    "Garden": "garden",
    "PetsAllowed": "pet-friendly",
    "Fireplace": "fireplace",
    "Gym": "gym access",
}


def humanize_property_type(code: str) -> str:
    """Return canonical name; fall back to a safe de-camel of an unknown code."""
    if code in PROPERTY_TYPE_NAMES:
        return PROPERTY_TYPE_NAMES[code]
    return _decamel(code)


def humanize_amenity(code: str) -> str | None:
    """Return canonical name, or None if the code is unknown.

    Returning None is deliberate: an unknown code has no sanctioned meaning, so
    the generator should omit it rather than invent one. The reconciliation
    scorer treats a claim derived from an unknown code as unsupported.
    """
    return AMENITY_NAMES.get(code)


def _decamel(code: str) -> str:
    out: list[str] = []
    for i, ch in enumerate(code):
        if ch.isupper() and i > 0 and not code[i - 1].isupper():
            out.append(" ")
        out.append(ch)
    return "".join(out).lower().strip()


def is_known_amenity(code: str) -> bool:
    return code in AMENITY_NAMES
