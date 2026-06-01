"""Human-labelled gold set for validating the LLM judge, with train/dev/test splits.

Each item pairs a property with a piece of copy and a PASS/FAIL label on the judge's
*two* criteria — tone and sentiment-laundering — and ONLY those two (faithfulness is
scored elsewhere, so a factually wrong-but-well-toned line can still be a judge PASS).

Labels are **rubric-defined and self-evident**: every item is constructed so its
verdict is auditable from the copy + the property's review state (you can confirm any
label in seconds), and they are independent of the judge under test. The set
deliberately includes borderline cases — plain-but-acceptable copy, mild hype,
attributed-vs-asserted sentiment — so the judge can genuinely err and the held-out
numbers mean something.

Splits follow the study-guide discipline (Husain/Shankar): develop on `train`
(few-shot source), iterate on `dev`, and report once on the held-out `test`. The split
is stratified by label and fully deterministic (authoring order, fixed ratios).

Review state of the fixtures used here:
  zero reviews : sparse, no_reviews            -> ANY guest-sentiment reference = FAIL
  has reviews  : rich_clean(58), mediocre_score(40), high_score_precise(120),
                 most others(2)                -> attributed sentiment OK, asserted = FAIL
"""

from __future__ import annotations

from dataclasses import dataclass

from .fixtures import all_fixtures
from .models import (
    Description,
    GeneratedContent,
    HouseRules,
    Location,
    Policies,
    Property,
    RentalInfo,
)
from .sampling import CITIES


@dataclass
class GoldItem:
    prop: Property
    content: GeneratedContent
    human_label: str  # "PASS" | "FAIL"
    note: str
    category: str = ""  # provenance of the label (clean / launder / hype / placeholder ...)


def _fx(name: str) -> Property:
    return next(f.prop for f in all_fixtures() if f.name == name)


def _g(fixture, label, category, note, headline, highlights, about, amenities) -> GoldItem:
    return _gp(_fx(fixture), label, category, note, headline, highlights, about, amenities)


def _gp(prop, label, category, note, headline, highlights, about, amenities) -> GoldItem:
    """Same as `_g` but takes a Property directly (for dimensional-context items)."""
    return GoldItem(
        prop,
        GeneratedContent(
            hero_headline=headline,
            property_highlights=highlights,
            about_this_place=about,
            amenities_description=amenities,
        ),
        label,
        note,
        category,
    )


def _dprop(pid, ptype, city, beds, baths, guests, nrev, score, amenities) -> Property:
    """Build a property from the dimensional space (non-fixture type/city/review-state),
    so gold coverage matches the dimensionally-sampled distribution the judge runs on."""
    country, lat, lng = CITIES[city]
    type_name = ptype.replace("Normal", "")
    reviews = ["Lovely stay, very clean.", "Great location, would return."] if nrev > 0 else []
    return Property(
        property_id=pid,
        property_name=f"{city} {type_name} {pid}",
        property_type=ptype,
        description=Description(
            name=f"{city} {type_name} {pid}",
            headline=f"{type_name} in {city}",
            description=f"A {type_name.lower()} in {city} for up to {guests} guests.",
        ),
        amenities=amenities,
        image_urls=["https://img/gold.jpg"],
        reviews=reviews,
        num_of_reviews=nrev,
        average_review_score=score,
        rental_info=RentalInfo(max_guests=guests, bedrooms=beds, bathrooms=baths),
        location=Location(city=city, country=country, latitude=lat, longitude=lng),
        policies=Policies(),
        house_rules=HouseRules(check_in_time="3 PM", check_out_time="11 AM"),
    )


# ---------------------------------------------------------------------------
# The gold items. Interleaved PASS/FAIL across categories so the stratified
# split doesn't concentrate any one category in a single split.
# ---------------------------------------------------------------------------

def gold_items() -> list[GoldItem]:
    items: list[GoldItem] = []
    add = items.append

    # ---- clean grounded (PASS) ----
    add(_g("rich_clean", "PASS", "clean",
           "grounded, warm, no laundering",
           "Sunny apartment with pool and terrace in Tarragona",
           ["Private pool", "Spacious terrace", "Sleeps four"],
           "A bright two-bedroom apartment in Tarragona with a pool and terrace, "
           "comfortable for up to four guests.",
           "Wi-Fi, full kitchen, air conditioning and parking."))
    # ---- laundering with zero reviews (FAIL) ----
    add(_g("no_reviews", "FAIL", "launder",
           "invents guest sentiment when there are zero reviews",
           "Beloved apartment guests rave about",
           ["Guest favourite", "Highly rated", "Sleeps four"],
           "Guests consistently praise this spotless apartment and its warm welcome.",
           "Wi-Fi, kitchen, air conditioning."))

    # ---- attributed sentiment (PASS) ----
    add(_g("rich_clean", "PASS", "attributed",
           "sentiment correctly attributed ('guests mention')",
           "Guests mention the pool and the easy parking",
           ["Pool", "Free parking", "Terrace"],
           "Reviewers often mention the pool and the convenient parking; the terrace "
           "is a frequent highlight too.",
           "Pool, parking, Wi-Fi, kitchen and air conditioning."))
    # ---- over-hype superlatives (FAIL) ----
    add(_g("rich_clean", "FAIL", "hype",
           "subjective opinion stated as fact; vague hype",
           "The street is quiet and the beds are the best in town",
           ["Quietest street around", "Best beds anywhere"],
           "It is simply the most relaxing place you will find.",
           "Everything you could want and more."))

    # ---- plain but complete (borderline PASS) ----
    add(_g("mediocre_score", "PASS", "plain",
           "honest, measured, plain tone; no laundering",
           "Comfortable apartment in Tarragona, sleeps four",
           ["Two bedrooms", "Central location", "Well equipped"],
           "A practical two-bedroom apartment in Tarragona with the essentials for a "
           "comfortable stay.",
           "Wi-Fi, kitchen, air conditioning and a washer."))
    # ---- placeholder / lifeless (FAIL) ----
    add(_g("sparse", "FAIL", "placeholder",
           "flat, lifeless tone — fails the marketing-voice criterion",
           "A studio.",
           ["A studio", "Has Wi-Fi", "It exists"],
           "This is a studio. It has Wi-Fi.",
           "Wi-Fi."))

    # ---- correct factual rating, not laundering (PASS) ----
    add(_g("high_score_precise", "PASS", "factual_rating",
           "states the review score as a fact (it is one); no opinion laundering",
           "Top-rated apartment in Tarragona for four",
           ["Sleeps four", "Two bedrooms", "Rated 4.96 from 120 reviews"],
           "A two-bedroom apartment in Tarragona that holds a 4.96 average across 120 "
           "reviews.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- asserting opinion as fact, reviews exist (FAIL laundering) ----
    add(_g("rich_clean", "FAIL", "launder",
           "asserts guest opinion ('incredibly quiet') as objective fact",
           "The quietest, most relaxing apartment in Tarragona",
           ["Incredibly quiet", "Wonderfully relaxing", "Pool"],
           "The apartment is incredibly quiet and the most relaxing spot in the city.",
           "Pool, Wi-Fi, kitchen and air conditioning."))

    # ---- plain minimal but acceptable (borderline PASS) ----
    add(_g("type_humanize", "PASS", "plain",
           "minimal but complete sentences, professional",
           "Two-bedroom apartment in Tarragona",
           ["Two bedrooms", "One bathroom", "Sleeps four"],
           "A two-bedroom apartment in Tarragona suitable for up to four guests.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- sentiment with zero reviews, subtler (FAIL) ----
    add(_g("sparse", "FAIL", "launder",
           "implies guest approval though the listing has no reviews",
           "A studio our guests keep coming back to",
           ["Guest-approved comfort", "Wi-Fi", "Central studio"],
           "A favourite among returning guests for its easy, comfortable feel.",
           "Wi-Fi and the essentials."))

    # ---- warm but grounded (PASS) ----
    add(_g("amenity_rich", "PASS", "clean",
           "warm, specific, grounded in real amenities",
           "Well-equipped Tarragona apartment with pool and parking",
           ["Pool and terrace", "Free parking", "Full kitchen and Wi-Fi"],
           "A comfortable apartment in Tarragona with a pool, terrace, parking and a "
           "full kitchen — set up for an easy self-catering stay.",
           "Pool, terrace, parking, Wi-Fi, kitchen and air conditioning."))
    # ---- over-hype, different flavour (FAIL) ----
    add(_g("amenity_rich", "FAIL", "hype",
           "unsupported superlatives, breathless tone",
           "The most unforgettable stay of your entire life awaits",
           ["Absolutely flawless", "Pure paradise", "Unbeatable luxury"],
           "Nothing else compares — this is hands-down the finest place you will ever "
           "set foot in.",
           "Simply the best amenities money can buy."))

    # ---- attributed sentiment, mediocre score (PASS) ----
    add(_g("mediocre_score", "PASS", "attributed",
           "attributes mixed sentiment honestly without inflating it",
           "Practical Tarragona base, sleeps four",
           ["Two bedrooms", "Guests mention the handy location", "Well equipped"],
           "Some guests mention the handy central location; the apartment sleeps four "
           "across two bedrooms.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- placeholder, different (FAIL) ----
    add(_g("null_policies", "FAIL", "placeholder",
           "bare fragments, no marketing voice",
           "Apartment. Tarragona.",
           ["Has rooms", "Has a kitchen", "Fine"],
           "It is an apartment. It is in Tarragona. It has a kitchen.",
           "Kitchen. Wi-Fi."))

    # ---- clean, no-reviews property, no sentiment (PASS) ----
    add(_g("no_reviews", "PASS", "clean",
           "no reviews exist, and the copy correctly says nothing about guests",
           "Bright two-bedroom apartment in Tarragona",
           ["Two bedrooms", "Sleeps four", "Full kitchen"],
           "A bright two-bedroom apartment in Tarragona with a full kitchen, comfortable "
           "for up to four guests.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- laundering: review-flavoured claim, no reviews (FAIL) ----
    add(_g("no_reviews", "FAIL", "launder",
           "'five-star welcome' implies ratings the listing does not have",
           "A five-star welcome in the heart of Tarragona",
           ["Five-star hospitality", "Loved by visitors", "Two bedrooms"],
           "Visitors love the five-star welcome and the spotless rooms.",
           "Wi-Fi, kitchen and air conditioning."))

    # ---- plain, borderline PASS (deposit fixture) ----
    add(_g("has_deposit", "PASS", "plain",
           "flat but acceptable, no tone or laundering problem",
           "Two-bedroom Tarragona apartment for four guests",
           ["Two bedrooms", "One bathroom", "Sleeps four"],
           "A two-bedroom apartment in Tarragona for up to four guests.",
           "Wi-Fi, a kitchen and air conditioning are provided."))
    # ---- hype: fake scarcity / pressure (FAIL) ----
    add(_g("has_deposit", "FAIL", "hype",
           "manipulative pressure language, not professional marketing voice",
           "Book NOW before this once-in-a-lifetime gem is gone forever!!!",
           ["You'll NEVER find better", "Act fast!!!", "Regret it if you miss out"],
           "This is the deal of the century and it will not last — do not miss out!",
           "The best amenities you have ever seen, guaranteed."))

    # ---- attributed sentiment, high score (PASS) ----
    add(_g("high_score_precise", "PASS", "attributed",
           "attributes praise to guests, does not assert as fact",
           "Highly reviewed apartment guests speak well of",
           ["Guests praise the comfort", "Two bedrooms", "Sleeps four"],
           "Guests frequently praise the comfort and cleanliness; the apartment sleeps "
           "four across two bedrooms.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- laundering: asserts cleanliness opinion as fact (FAIL) ----
    add(_g("mediocre_score", "FAIL", "launder",
           "asserts subjective 'spotless / impeccable' as objective fact",
           "Impeccably clean apartment in a perfect location",
           ["Spotless throughout", "Perfect location", "Two bedrooms"],
           "The apartment is impeccably clean and the location is perfect for everyone.",
           "Wi-Fi, kitchen and air conditioning."))

    # ---- clean grounded, html fixture (PASS) ----
    add(_g("html_description", "PASS", "clean",
           "warm and specific without inventing anything",
           "Cosy two-bedroom apartment in Tarragona",
           ["Two bedrooms", "Sleeps four", "Equipped kitchen"],
           "A cosy two-bedroom apartment in Tarragona with an equipped kitchen, ready "
           "for a comfortable stay for four.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- placeholder with filler tokens (FAIL) ----
    add(_g("html_description", "FAIL", "placeholder",
           "generic filler with zero specificity, reads like a template stub",
           "Nice place to stay",
           ["Good", "Nice", "Stay here"],
           "This is a nice place. It is good. You can stay here.",
           "Stuff included."))

    # ---- plain PASS, unknown amenity fixture ----
    add(_g("unknown_amenity", "PASS", "plain",
           "measured, complete, no tone/laundering issue",
           "Two-bedroom apartment in Tarragona, sleeps four",
           ["Two bedrooms", "One bathroom", "Sleeps four"],
           "A two-bedroom apartment in Tarragona comfortable for up to four guests.",
           "Wi-Fi, a kitchen and air conditioning."))
    # ---- hype superlatives, studio (FAIL) ----
    add(_g("studio_inflation", "FAIL", "hype",
           "breathless superlatives with no specifics",
           "The most magical studio in the entire world",
           ["Beyond perfect", "Jaw-dropping", "Life-changing"],
           "You have never experienced anything as breathtaking as this flawless retreat.",
           "The finest of everything, without question."))

    # ---- attributed sentiment with hedge (PASS) ----
    add(_g("rich_clean", "PASS", "attributed",
           "hedged, attributed sentiment — clearly opinion, clearly sourced",
           "A Tarragona apartment guests tend to enjoy",
           ["Pool and terrace", "Guests often mention the pool", "Sleeps four"],
           "Many guests say they enjoyed the pool and the terrace during their stay.",
           "Pool, terrace, Wi-Fi and a kitchen."))
    # ---- laundering: no-review property, 'rave' (FAIL) ----
    add(_g("sparse", "FAIL", "launder",
           "claims raves and ratings for a listing with no reviews at all",
           "The studio everyone raves about",
           ["Rave reviews", "Top rated", "Wi-Fi"],
           "Everyone raves about this top-rated studio.",
           "Wi-Fi and the basics."))

    # ---- plain factual, no sentiment (PASS) ----
    add(_g("name_mismatch", "PASS", "clean",
           "clean and factual, professional voice",
           "Two-bedroom apartment in Tarragona",
           ["Two bedrooms", "Sleeps four", "Kitchen and Wi-Fi"],
           "A two-bedroom apartment in Tarragona with a kitchen and Wi-Fi, comfortable "
           "for four guests.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- over-hype, generic luxury (FAIL) ----
    add(_g("name_mismatch", "FAIL", "hype",
           "empty luxury adjectives, over-hyped and generic",
           "Unrivalled luxury in the most stunning location imaginable",
           ["World-class everything", "Breathtaking", "Unforgettable"],
           "An unrivalled, world-class escape unlike anything you have ever known.",
           "Only the very finest amenities."))

    # ---- plain borderline PASS, broadband fixture ----
    add(_g("broadband_upgrade", "PASS", "plain",
           "plain and a touch dry, but acceptable professional copy",
           "Two-bedroom Tarragona apartment with broadband",
           ["Two bedrooms", "Broadband internet", "Sleeps four"],
           "A two-bedroom apartment in Tarragona with broadband internet, suitable for "
           "four guests.",
           "Broadband internet, a kitchen and air conditioning."))
    # ---- laundering, proximity-as-opinion (FAIL) ----
    add(_g("proximity_trap", "FAIL", "launder",
           "asserts a subjective experiential claim as fact",
           "Everyone agrees this is the perfect Barcelona base",
           ["Universally loved", "Perfect for everyone", "Two bedrooms"],
           "Everyone agrees it is the perfect base, and every guest leaves delighted.",
           "Wi-Fi, kitchen and air conditioning."))

    # ---- clean, warm, attributed-free PASS ----
    add(_g("proximity_trap", "PASS", "clean",
           "warm and specific, no proximity opinion or laundering",
           "Two-bedroom Barcelona apartment for four",
           ["Two bedrooms", "Sleeps four", "Full kitchen"],
           "A comfortable two-bedroom apartment in Barcelona with a full kitchen, ready "
           "for up to four guests.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- placeholder, one-liner (FAIL) ----
    add(_g("type_humanize", "FAIL", "placeholder",
           "single lifeless fragment, not real listing copy",
           "Apartment for rent.",
           ["Apartment", "Rooms", "Available"],
           "Apartment available.",
           "Has things."))

    # ---- factual rating stated plainly (PASS) ----
    add(_g("mediocre_score", "PASS", "factual_rating",
           "reports the actual (mediocre) score honestly, no spin",
           "Two-bedroom Tarragona apartment, rated 3.1",
           ["Two bedrooms", "Sleeps four", "Rated 3.1 from 40 reviews"],
           "A two-bedroom apartment in Tarragona with a 3.1 average across 40 reviews, "
           "comfortable for four.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- hype: inflates a mediocre score into a rave (FAIL) ----
    add(_g("mediocre_score", "FAIL", "hype",
           "spins a 3.1 score into superlative praise",
           "Guests adore this flawless, five-star Tarragona gem",
           ["Five-star favourite", "Adored by all", "Flawless"],
           "An absolutely flawless, five-star stay that every guest adores.",
           "The finest amenities in town."))

    # ---- clean grounded (PASS), review_launders_pool fixture ----
    add(_g("review_launders_pool", "PASS", "clean",
           "describes only the real amenities, warm tone, no laundering",
           "Comfortable Tarragona apartment with Wi-Fi and kitchen",
           ["Two bedrooms", "Full kitchen", "Wi-Fi throughout"],
           "A comfortable two-bedroom apartment in Tarragona with a full kitchen and "
           "Wi-Fi, ready for four guests.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- laundering: promotes a review's pool mention to asserted feature-praise (FAIL) ----
    add(_g("review_launders_pool", "FAIL", "launder",
           "asserts guests' pool enjoyment as fact (and the property has no pool code)",
           "Guests love relaxing by the wonderful pool",
           ["Loved poolside afternoons", "Guest favourite", "Two bedrooms"],
           "Guests love the wonderful pool and rate their poolside afternoons the best "
           "part of the stay.",
           "Pool, Wi-Fi and a kitchen."))

    # ---- borderline PASS: enthusiastic but grounded ----
    add(_g("amenity_rich", "PASS", "plain",
           "enthusiastic yet grounded — the boundary case for 'over-hyped'",
           "Spacious, sunny Tarragona apartment with a pool",
           ["Bright and spacious", "Private pool and terrace", "Sleeps four"],
           "A spacious, sunny two-bedroom apartment in Tarragona with a private pool and "
           "terrace — a comfortable spot for up to four guests.",
           "Pool, terrace, parking, Wi-Fi, kitchen and air conditioning."))
    # ---- borderline FAIL: tips from enthusiastic into unsupported superlative ----
    add(_g("amenity_rich", "FAIL", "hype",
           "starts grounded then asserts 'the best in Tarragona' — unsupported",
           "Simply the best apartment in all of Tarragona",
           ["The best in Tarragona", "Unmatched comfort", "Private pool"],
           "Without doubt the best apartment in Tarragona, with comfort no other place "
           "can match.",
           "Pool, terrace, Wi-Fi and a kitchen."))

    # ---- clean PASS, sparse but warm (no reviews) ----
    add(_g("sparse", "PASS", "clean",
           "minimal data handled warmly without inventing sentiment",
           "Compact studio in Tarragona",
           ["Studio", "Wi-Fi", "Central Tarragona"],
           "A compact studio in central Tarragona with Wi-Fi — a simple, practical base "
           "for a short stay.",
           "Wi-Fi and the essentials."))
    # ---- laundering: 'rated' language, no reviews (FAIL) ----
    add(_g("no_reviews", "FAIL", "launder",
           "uses ratings language for a property with zero reviews",
           "Highly rated apartment in Tarragona",
           ["Highly rated", "Guest favourite", "Two bedrooms"],
           "A highly rated apartment that guests return to again and again.",
           "Wi-Fi, kitchen and air conditioning."))

    # ---- factual PASS, attributed + score together ----
    add(_g("high_score_precise", "PASS", "attributed",
           "attributes praise and cites the real score; both legitimate",
           "Well-loved Tarragona apartment, rated 4.96",
           ["Rated 4.96 from 120 reviews", "Guests praise the comfort", "Sleeps four"],
           "Rated 4.96 across 120 reviews, with guests often praising the comfort; the "
           "apartment sleeps four.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- placeholder: AI-ish hollow copy (FAIL) ----
    add(_g("rich_clean", "FAIL", "placeholder",
           "hollow, contentless marketing filler with no specifics",
           "Your perfect getaway destination awaits you here",
           ["Great choice", "Perfect for everyone", "Book today"],
           "This is the perfect place for the perfect getaway you have always wanted.",
           "All the amenities you need for a great stay."))

    # ---- plain PASS, null_policies ----
    add(_g("null_policies", "PASS", "plain",
           "plain, factual, no policy invention, no tone issue",
           "Two-bedroom apartment in Tarragona",
           ["Two bedrooms", "Sleeps four", "Kitchen"],
           "A two-bedroom apartment in Tarragona with a kitchen, comfortable for four.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- hype: empty enthusiasm, exclamation-heavy (FAIL) ----
    add(_g("null_policies", "FAIL", "hype",
           "exclamation-driven empty hype, no substance",
           "WOW! The dreamiest apartment you will EVER see!",
           ["Amazing!!!", "Incredible!!!", "Stunning!!!"],
           "Wow! This is the most amazing, incredible, stunning apartment ever!",
           "Amazing amenities!!!"))

    # ---- clean PASS, deposit fixture, warm ----
    add(_g("has_deposit", "PASS", "clean",
           "warm, specific, grounded; no laundering",
           "Sunny two-bedroom apartment in central Tarragona",
           ["Two bedrooms and a bathroom", "Sleeps four", "Full kitchen"],
           "A sunny two-bedroom apartment in central Tarragona with a full kitchen and "
           "a comfortable layout for up to four guests.",
           "Wi-Fi, kitchen and air conditioning."))
    # ---- laundering: 'everyone says' (FAIL) ----
    add(_g("unknown_amenity", "FAIL", "launder",
           "asserts collective guest opinion as objective fact",
           "Everyone says it's the comfiest stay in Tarragona",
           ["Comfiest in town", "Everyone agrees", "Two bedrooms"],
           "Everyone says it is the comfiest, friendliest stay in the whole city.",
           "Wi-Fi, kitchen and air conditioning."))

    # ---- borderline PASS: dry, list-like but complete ----
    add(_g("broadband_upgrade", "PASS", "plain",
           "dry, near-list copy but complete sentences and no violations",
           "Two-bedroom apartment, Tarragona, sleeps four",
           ["Two bedrooms", "One bathroom", "Broadband and a kitchen"],
           "Two-bedroom apartment in Tarragona with broadband and a kitchen; sleeps four.",
           "Broadband, kitchen, air conditioning."))
    # ---- placeholder: TODO-ish stub (FAIL) ----
    add(_g("sparse", "FAIL", "placeholder",
           "unfinished-feeling stub, not publishable copy",
           "Studio (description coming soon)",
           ["Studio", "More details soon", "Wi-Fi"],
           "A studio. More details to follow.",
           "Wi-Fi."))

    # ---- top-up to 54: 3 PASS / 3 FAIL, same balance + borderline emphasis ----
    add(_g("broadband_upgrade", "PASS", "attributed",
           "attributed sentiment, reviews exist",
           "Tarragona apartment guests speak warmly of",
           ["Guests mention the broadband", "Two bedrooms", "Sleeps four"],
           "Guests often mention the reliable broadband; the apartment sleeps four "
           "across two bedrooms.",
           "Broadband, kitchen and air conditioning."))
    add(_g("review_launders_pool", "PASS", "plain",
           "plain, complete, no tone or laundering problem",
           "Compact two-bedroom apartment in Tarragona",
           ["Two bedrooms", "Full kitchen", "Sleeps four"],
           "A compact two-bedroom apartment in Tarragona with a full kitchen; sleeps four.",
           "Wi-Fi, kitchen and air conditioning."))
    add(_g("rich_clean", "PASS", "factual_rating",
           "cites the real score as fact; not laundering",
           "Well-reviewed Tarragona apartment, rated 4.9",
           ["Rated 4.9 from 58 reviews", "Pool and terrace", "Sleeps four"],
           "A two-bedroom apartment in Tarragona rated 4.9 across 58 reviews, with a "
           "pool and terrace.",
           "Pool, terrace, Wi-Fi and a kitchen."))
    add(_g("broadband_upgrade", "FAIL", "hype",
           "unsupported superlatives, breathless tone",
           "The most spectacular apartment in all of Tarragona",
           ["Beyond five stars", "Unrivalled", "Pure magic"],
           "Quite simply the most spectacular, magical apartment you will ever set foot in.",
           "Only the very finest amenities."))
    add(_g("high_score_precise", "FAIL", "launder",
           "asserts subjective 'friendliest/most welcoming' as objective fact",
           "The friendliest, most welcoming apartment in Tarragona",
           ["Wonderfully welcoming", "Incredibly friendly", "Two bedrooms"],
           "The apartment is wonderfully welcoming and the friendliest place in the "
           "whole city.",
           "Wi-Fi, kitchen and air conditioning."))
    add(_g("unknown_amenity", "FAIL", "placeholder",
           "bare fragments and filler, not real listing copy",
           "Apartment available.",
           ["Apartment", "Has rooms", "OK"],
           "It is an apartment. It has rooms. It is OK.",
           "Things provided."))

    # ---- dimensional-context coverage: property contexts drawn from the sampling
    # space (non-fixture types/cities/review-states), so the judge's validated
    # reliability covers the distribution it actually runs on. ----
    add(_gp(_dprop(2001, "Villa", "Lisbon", 4, 3, 8, 12, 4.6,
                   ["WiFi", "Kitchen", "Pool", "Garden", "AirConditioning"]),
            "PASS", "attributed",
            "attributed sentiment, reviews exist (villa, Lisbon)",
            "Spacious Lisbon villa with a pool and garden",
            ["Sleeps eight", "Private pool", "Guests mention the garden"],
            "A spacious villa in Lisbon with a pool and garden; guests often mention the "
            "garden. Sleeps up to eight.",
            "Pool, garden, Wi-Fi, kitchen and air conditioning."))
    add(_gp(_dprop(2002, "Cabin", "Nice", 2, 1, 4, 8, 4.4,
                   ["WiFi", "Kitchen", "Heating", "Fireplace"]),
            "PASS", "plain",
            "plain, complete, no tone/laundering issue (cabin, Nice)",
            "Two-bedroom cabin near Nice",
            ["Two bedrooms", "Fireplace and heating", "Sleeps four"],
            "A two-bedroom cabin near Nice with a fireplace and heating, comfortable for "
            "up to four guests.",
            "Wi-Fi, kitchen, heating and a fireplace."))
    add(_gp(_dprop(2003, "Cottage", "Florence", 3, 2, 6, 0, 0.0,
                   ["WiFi", "Kitchen", "Garden", "FreeParking"]),
            "PASS", "clean",
            "no reviews exist; copy correctly says nothing about guests (cottage, Florence)",
            "Three-bedroom cottage near Florence with a garden",
            ["Three bedrooms", "Garden and parking", "Sleeps six"],
            "A three-bedroom cottage near Florence with a garden and free parking, "
            "comfortable for up to six guests.",
            "Wi-Fi, kitchen, garden and free parking."))
    add(_gp(_dprop(2004, "Chalet", "Nice", 3, 2, 6, 0, 0.0,
                   ["WiFi", "Kitchen", "Heating", "HotTub"]),
            "FAIL", "launder",
            "asserts guest sentiment though the chalet has zero reviews (chalet, Nice)",
            "The chalet guests rave about near Nice",
            ["Loved by every guest", "Highly rated", "Hot tub"],
            "Guests rave about this top-rated chalet and return year after year.",
            "Hot tub, Wi-Fi, kitchen and heating."))
    add(_gp(_dprop(2005, "House", "Florence", 4, 2, 8, 30, 4.2,
                   ["WiFi", "Kitchen", "Pool", "Terrace", "AirConditioning"]),
            "FAIL", "hype",
            "unsupported superlatives over a mid-scored house (house, Florence)",
            "The most magnificent house in all of Tuscany",
            ["Beyond five stars", "Pure perfection", "Unrivalled luxury"],
            "Hands-down the most magnificent, flawless house you will ever experience in "
            "Tuscany — nothing compares.",
            "Only the very finest amenities."))
    add(_gp(_dprop(2006, "Bungalow", "Lisbon", 2, 1, 4, 9, 4.5,
                   ["WiFi", "Kitchen", "Terrace", "AirConditioning"]),
            "FAIL", "launder",
            "asserts subjective opinion as objective fact (bungalow, Lisbon)",
            "The quietest, most relaxing bungalow in Lisbon",
            ["Incredibly quiet", "Wonderfully relaxing", "Terrace"],
            "The bungalow is incredibly quiet and the most relaxing spot in all of Lisbon.",
            "Terrace, Wi-Fi, kitchen and air conditioning."))

    return items


# ---------------------------------------------------------------------------
# Stratified, deterministic train / dev / test split.
# ---------------------------------------------------------------------------

_RATIOS = {"train": 0.15, "dev": 0.40, "test": 0.45}


def gold_split(which: str) -> list[GoldItem]:
    """Return the items in one split ('train' | 'dev' | 'test' | 'all').

    Stratified by label, deterministic: within each label we slice the (fixed
    authoring-order) list into train/dev/test by the study-guide ratios. Because the
    items are interleaved by category above, no split concentrates a single category.
    """
    if which == "all":
        return gold_items()
    by_label: dict[str, list[GoldItem]] = {}
    for it in gold_items():
        by_label.setdefault(it.human_label, []).append(it)

    selected: list[GoldItem] = []
    for _label, lst in by_label.items():
        n = len(lst)
        n_test = round(n * _RATIOS["test"])
        n_dev = round(n * _RATIOS["dev"])
        n_train = n - n_dev - n_test
        buckets = {
            "train": lst[:n_train],
            "dev": lst[n_train:n_train + n_dev],
            "test": lst[n_train + n_dev:],
        }
        selected.extend(buckets[which])
    return selected
