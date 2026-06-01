"""Schema-bound data models.

This is the *adapter layer*: the only module that knows the exact shape of the
input property data. If the upstream schema changes, this file (and the fixtures)
change; nothing downstream does, because everything else consumes the flattened
fact ledger (see `facts.py`), not the raw schema.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Description(BaseModel):
    name: str
    headline: str
    description: str  # may contain HTML


class RentalInfo(BaseModel):
    max_guests: int
    bedrooms: int
    bathrooms: int


class Location(BaseModel):
    city: str
    country: str
    latitude: float
    longitude: float


class Policies(BaseModel):
    cancellation_policy: str | None = None
    payment_schedule: str | None = None
    damage_deposit: str | None = None


class HouseRules(BaseModel):
    check_in_time: str
    check_out_time: str


class Property(BaseModel):
    """A vacation rental property, as supplied by the platform."""

    property_id: int
    property_name: str
    property_type: str  # internal code, e.g. "NormalApartment"
    description: Description
    amenities: list[str] = Field(default_factory=list)  # internal codes
    image_urls: list[str] = Field(default_factory=list)
    reviews: list[str] = Field(default_factory=list)
    num_of_reviews: int = 0
    average_review_score: float = 0.0  # spec: float. Validity is governed by
    # num_of_reviews: a 0-review property's score (0.0) is never surfaced as a fact.
    rental_info: RentalInfo
    location: Location
    policies: Policies = Field(default_factory=Policies)
    house_rules: HouseRules


# ---------------------------------------------------------------------------
# Output model — what the generator must produce. Structured, not free text,
# so each section can be scored independently and claims can be extracted per
# section.
# ---------------------------------------------------------------------------


class GeneratedContent(BaseModel):
    hero_headline: str
    property_highlights: list[str]
    about_this_place: str
    amenities_description: str

    def sections(self) -> dict[str, str]:
        """Flatten to {section_name: text} for per-section scoring."""
        return {
            "hero_headline": self.hero_headline,
            "property_highlights": " ".join(self.property_highlights),
            "about_this_place": self.about_this_place,
            "amenities_description": self.amenities_description,
        }
