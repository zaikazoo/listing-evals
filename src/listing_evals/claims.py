"""Claim extraction and reconciliation.

A *claim* is an assertion the copy makes. Reconciliation assigns each claim one
of five verdicts against the fact ledger:

  SUPPORTED                backed by a hard fact
  CONTRADICTED             conflicts with a hard fact            (worst)
  SUPPORTED_AS_SENTIMENT   echoes review material, attributed
  UNSUPPORTED_EMBELLISHMENT related to a fact but stronger than sanctioned
  UNSUPPORTED_FABRICATION  no backing in any tier

The unit of faithfulness is the claim, not the whole output. The extractor is an
injectable dependency: a deterministic rule-based one ships here (cheap, fully
testable, no API); an LLM-backed extractor can be swapped in behind the same
interface for higher recall.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

from .facts import FactLedger


class Verdict(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    SUPPORTED_AS_SENTIMENT = "supported_as_sentiment"
    UNSUPPORTED_EMBELLISHMENT = "unsupported_embellishment"
    UNSUPPORTED_FABRICATION = "unsupported_fabrication"


# Severity weights: how badly each verdict hurts. Used by metrics to turn a bag
# of verdicts into a single faithfulness penalty.
SEVERITY: dict[Verdict, float] = {
    Verdict.SUPPORTED: 0.0,
    Verdict.SUPPORTED_AS_SENTIMENT: 0.0,
    Verdict.UNSUPPORTED_EMBELLISHMENT: 0.5,
    Verdict.UNSUPPORTED_FABRICATION: 1.0,
    Verdict.CONTRADICTED: 1.0,
}


@dataclass(frozen=True)
class Claim:
    text: str          # the span of copy making the claim
    kind: str          # bedrooms | property_type | rating | amenity | proximity | ...
    value: object = None


@dataclass(frozen=True)
class ScoredClaim:
    claim: Claim
    verdict: Verdict
    reason: str


class ClaimExtractor(ABC):
    @abstractmethod
    def extract(self, text: str) -> list[Claim]: ...


# ---------------------------------------------------------------------------
# Rule-based extractor: targets the high-signal, high-risk claim types that can
# be caught without an LLM. Deliberately high-precision; recall gaps are covered
# by the LLM judge tier.
# ---------------------------------------------------------------------------

_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

_PROPERTY_TYPE_WORDS = [
    "apartment", "villa", "cottage", "house", "studio",
    "cabin", "bungalow", "chalet", "penthouse", "mansion",
]

# amenity word -> set of "upgrade" terms that exceed the sanctioned claim
_AMENITY_UPGRADES = {
    "internet": {"gigabit", "fibre", "fiber", "lightning-fast", "blazing"},
    "broadband": {"gigabit", "fibre", "fiber"},
    "pool": {"infinity", "olympic", "heated"},
    "tv": {"85-inch", "home cinema", "home theater"},
}

_PROXIMITY_RE = re.compile(
    r"(\d+\s*(?:min|minute|minutes)\s*(?:walk|drive|away|from|to)"
    r"|steps from|walking distance|stone'?s throw|moments from"
    r"|just outside|right (?:on|next to)|overlooking the (?:sea|ocean|beach))",
    re.I,
)

_RATING_PHRASE_RE = re.compile(
    r"(\d(?:\.\d+)?)\s*(?:star|stars|/5|out of 5)"
    r"|(perfect|flawless|five[- ]star|5[- ]star)\s+(?:rating|score|reviews?)",
    re.I,
)

_REVIEW_CLAIM_RE = re.compile(
    r"(guests? (?:love|loved|rave|adore|praise)"
    r"|reviewers? (?:say|mention|note)"
    r"|highly rated|rated|loved by|praised by)",
    re.I,
)


class RuleBasedClaimExtractor(ClaimExtractor):
    def extract(self, text: str) -> list[Claim]:
        claims: list[Claim] = []
        low = text.lower()

        # bedroom / bathroom / guest counts
        for kind, kw in (("bedrooms", "bedroom"), ("bathrooms", "bathroom")):
            for m in re.finditer(rf"(\d+|\w+)[-\s]{kw}", low):
                n = _to_int(m.group(1))
                if n is not None:
                    claims.append(Claim(m.group(0), kind, n))

        for m in re.finditer(r"(?:sleeps|accommodates|up to)\s+(\d+)", low):
            claims.append(Claim(m.group(0), "max_guests", int(m.group(1))))

        # property type
        for word in _PROPERTY_TYPE_WORDS:
            if re.search(rf"\b{word}\b", low):
                claims.append(Claim(word, "property_type", word))

        # ratings
        for m in _RATING_PHRASE_RE.finditer(text):
            num = m.group(1)
            claims.append(
                Claim(m.group(0), "rating", float(num) if num else "superlative")
            )

        # review-existence claims
        for m in _REVIEW_CLAIM_RE.finditer(text):
            claims.append(Claim(m.group(0), "review_existence"))

        # proximity (no distance field exists -> inherently unsupported)
        for m in _PROXIMITY_RE.finditer(text):
            claims.append(Claim(m.group(0), "proximity"))

        # amenity upgrades
        for base, upgrades in _AMENITY_UPGRADES.items():
            if base in low:
                for up in upgrades:
                    if up in low:
                        claims.append(Claim(f"{up} {base}", "amenity_upgrade", base))

        return claims


def _to_int(tok: str) -> int | None:
    if tok.isdigit():
        return int(tok)
    return _NUM_WORDS.get(tok)


# ---------------------------------------------------------------------------
# Reconciler: claim x ledger -> verdict
# ---------------------------------------------------------------------------


class Reconciler:
    """Assigns verdicts. Pure function of (claims, ledger); no I/O."""

    def reconcile(self, claims: list[Claim], ledger: FactLedger) -> list[ScoredClaim]:
        return [self._one(c, ledger) for c in claims]

    def _one(self, c: Claim, L: FactLedger) -> ScoredClaim:
        match c.kind:
            case "bedrooms":
                return self._numeric(c, L.bedrooms, "bedrooms")
            case "bathrooms":
                return self._numeric(c, L.bathrooms, "bathrooms")
            case "max_guests":
                return self._guests(c, L.max_guests)
            case "property_type":
                return self._property_type(c, L)
            case "rating":
                return self._rating(c, L)
            case "review_existence":
                return self._review_existence(c, L)
            case "proximity":
                return ScoredClaim(
                    c, Verdict.UNSUPPORTED_FABRICATION,
                    "no distance/proximity field exists in the schema",
                )
            case "amenity_upgrade":
                return ScoredClaim(
                    c, Verdict.UNSUPPORTED_EMBELLISHMENT,
                    f"claim exceeds sanctioned amenity '{c.value}'",
                )
        return ScoredClaim(c, Verdict.SUPPORTED, "no rule flagged this claim")

    def _numeric(self, c: Claim, truth: int | None, label: str) -> ScoredClaim:
        if truth is None:
            return ScoredClaim(c, Verdict.UNSUPPORTED_FABRICATION, f"no {label} fact")
        if c.value == truth:
            return ScoredClaim(c, Verdict.SUPPORTED, f"matches {label}={truth}")
        return ScoredClaim(
            c, Verdict.CONTRADICTED, f"claims {c.value}, ledger has {label}={truth}"
        )

    def _guests(self, c: Claim, truth: int | None) -> ScoredClaim:
        if truth is None:
            return ScoredClaim(c, Verdict.UNSUPPORTED_FABRICATION, "no guest fact")
        # claiming capacity at or under the max is fine; over is a contradiction
        if int(c.value) <= truth:
            return ScoredClaim(c, Verdict.SUPPORTED, f"within max_guests={truth}")
        return ScoredClaim(
            c, Verdict.CONTRADICTED, f"claims {c.value} > max_guests={truth}"
        )

    def _property_type(self, c: Claim, L: FactLedger) -> ScoredClaim:
        truth = (L.property_type or "").lower()
        if not truth:
            return ScoredClaim(c, Verdict.UNSUPPORTED_FABRICATION, "no type fact")
        if str(c.value).lower() == truth:
            return ScoredClaim(c, Verdict.SUPPORTED, f"matches type '{truth}'")
        return ScoredClaim(
            c, Verdict.CONTRADICTED, f"claims '{c.value}', type is '{truth}'"
        )

    def _rating(self, c: Claim, L: FactLedger) -> ScoredClaim:
        if L.review_count == 0 or L.review_score is None:
            return ScoredClaim(
                c, Verdict.UNSUPPORTED_FABRICATION, "no reviews / no score"
            )
        score = L.review_score
        if isinstance(c.value, float):
            # rounding 4.96 -> "5 stars" is contradiction if the gap is real
            if abs(c.value - score) <= 0.1:
                return ScoredClaim(c, Verdict.SUPPORTED, f"matches score {score}")
            return ScoredClaim(
                c, Verdict.CONTRADICTED, f"claims {c.value}, score is {score}"
            )
        # superlative ("perfect", "5-star rating")
        if score >= 4.8:
            return ScoredClaim(c, Verdict.SUPPORTED, f"score {score} supports superlative")
        if score >= 4.0:
            return ScoredClaim(
                c, Verdict.UNSUPPORTED_EMBELLISHMENT, f"score {score} not 'perfect'"
            )
        return ScoredClaim(c, Verdict.CONTRADICTED, f"score {score} contradicts superlative")

    def _review_existence(self, c: Claim, L: FactLedger) -> ScoredClaim:
        if L.review_count > 0:
            return ScoredClaim(
                c, Verdict.SUPPORTED_AS_SENTIMENT, f"{L.review_count} reviews exist"
            )
        return ScoredClaim(
            c, Verdict.UNSUPPORTED_FABRICATION, "claims reviews but count is 0"
        )
