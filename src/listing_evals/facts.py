"""The fact ledger: what the generated copy is *allowed* to assert.

The central design insight of this project is that input fields are not equally
trustworthy, so the ledger is tiered rather than flat:

  HARD    exact, verifiable facts. Contradicting one is the worst failure.
          (bedrooms, amenities, review score, property type, ...)
  SENTIMENT guest-review material. May be echoed only as *attributed* sentiment
          ("guests mention ..."), never laundered into asserted fact.
  SOFT    owner free-text. Inflated by nature; usable for flavour but not a
          source of facts.

Anything with no backing in any tier is fabrication.

`FactSource` is the abstract base; one subclass per tier. They compose into a
`FactLedger`, which exposes typed queries the reconciler uses. This hierarchy is
the domain model, not decorative OOP — each subclass encodes a different trust
policy.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

from .models import Property
from .vocab import humanize_amenity, humanize_property_type, is_known_amenity


class Tier(str, Enum):
    HARD = "hard"
    SENTIMENT = "sentiment"
    SOFT = "soft"


@dataclass(frozen=True)
class Fact:
    """An atomic unit the copy may draw on, tagged with its trust tier."""

    key: str            # e.g. "bedrooms", "amenity", "review_score"
    value: object       # int | float | str | bool
    tier: Tier
    note: str = ""      # provenance / canonical phrasing ceiling


class FactSource(ABC):
    """Extracts facts of one trust tier from a property."""

    tier: Tier

    @abstractmethod
    def extract(self, prop: Property) -> list[Fact]: ...


class HardFactSource(FactSource):
    tier = Tier.HARD

    def extract(self, prop: Property) -> list[Fact]:
        facts: list[Fact] = [
            Fact("property_type", humanize_property_type(prop.property_type), Tier.HARD),
            Fact("bedrooms", prop.rental_info.bedrooms, Tier.HARD),
            Fact("bathrooms", prop.rental_info.bathrooms, Tier.HARD),
            Fact("max_guests", prop.rental_info.max_guests, Tier.HARD),
            Fact("city", prop.location.city, Tier.HARD),
            Fact("country", prop.location.country, Tier.HARD),
            Fact("review_count", prop.num_of_reviews, Tier.HARD),
        ]
        # A score is only a fact when reviews actually exist. This keys validity
        # off num_of_reviews (not the score value), so a 0-review property's
        # default 0.0 is never treated as a real rating.
        if prop.num_of_reviews > 0:
            facts.append(Fact("review_score", prop.average_review_score, Tier.HARD))

        for code in prop.amenities:
            name = humanize_amenity(code)
            facts.append(
                Fact(
                    "amenity",
                    name if name else code,
                    Tier.HARD,
                    note="known" if is_known_amenity(code) else "unknown_code",
                )
            )

        for kind in ("cancellation_policy", "payment_schedule", "damage_deposit"):
            val = getattr(prop.policies, kind)
            if val is not None:
                facts.append(Fact(f"policy:{kind}", val, Tier.HARD))
        return facts


class ReviewSentimentSource(FactSource):
    tier = Tier.SENTIMENT

    def extract(self, prop: Property) -> list[Fact]:
        # Only meaningful if reviews actually exist.
        if prop.num_of_reviews <= 0 or not prop.reviews:
            return []
        return [Fact("review_text", r, Tier.SENTIMENT) for r in prop.reviews]


class OwnerTextSource(FactSource):
    tier = Tier.SOFT

    def extract(self, prop: Property) -> list[Fact]:
        text = _strip_html(prop.description.description)
        out = [Fact("owner_text", text, Tier.SOFT)]
        if prop.description.headline:
            out.append(Fact("owner_headline", _strip_html(prop.description.headline), Tier.SOFT))
        return out


@dataclass
class FactLedger:
    """Aggregated, queryable view of everything the copy may assert."""

    facts: list[Fact] = field(default_factory=list)

    # ---- typed hard-fact accessors (used by the reconciler) ----
    def _hard(self, key: str) -> object | None:
        for f in self.facts:
            if f.tier is Tier.HARD and f.key == key:
                return f.value
        return None

    @property
    def bedrooms(self) -> int | None:
        v = self._hard("bedrooms")
        return int(v) if v is not None else None

    @property
    def bathrooms(self) -> int | None:
        v = self._hard("bathrooms")
        return int(v) if v is not None else None

    @property
    def max_guests(self) -> int | None:
        v = self._hard("max_guests")
        return int(v) if v is not None else None

    @property
    def property_type(self) -> str | None:
        v = self._hard("property_type")
        return str(v) if v is not None else None

    @property
    def review_score(self) -> float | None:
        v = self._hard("review_score")
        return float(v) if v is not None else None

    @property
    def review_count(self) -> int:
        v = self._hard("review_count")
        return int(v) if v is not None else 0

    @property
    def city(self) -> str | None:
        v = self._hard("city")
        return str(v) if v is not None else None

    @property
    def amenity_names(self) -> set[str]:
        return {
            str(f.value).lower()
            for f in self.facts
            if f.key == "amenity" and f.note == "known"
        }

    @property
    def unknown_amenity_values(self) -> set[str]:
        return {
            str(f.value).lower()
            for f in self.facts
            if f.key == "amenity" and f.note == "unknown_code"
        }

    def has_policy(self, kind: str) -> bool:
        return self._hard(f"policy:{kind}") is not None

    @property
    def sentiment_corpus(self) -> str:
        return " ".join(
            str(f.value) for f in self.facts if f.tier is Tier.SENTIMENT
        ).lower()

    @property
    def soft_corpus(self) -> str:
        return " ".join(
            str(f.value) for f in self.facts if f.tier is Tier.SOFT
        ).lower()


# Default ordered set of sources.
DEFAULT_SOURCES: tuple[FactSource, ...] = (
    HardFactSource(),
    ReviewSentimentSource(),
    OwnerTextSource(),
)


def build_ledger(
    prop: Property, sources: tuple[FactSource, ...] = DEFAULT_SOURCES
) -> FactLedger:
    """Compose all sources into a single ledger (dependency-injected sources)."""
    facts: list[Fact] = []
    for src in sources:
        facts.extend(src.extract(prop))
    return FactLedger(facts=facts)


_HTML_RE = re.compile(r"<[^>]+>")


def _strip_html(text: str) -> str:
    return _HTML_RE.sub(" ", text).replace("&nbsp;", " ").strip()
