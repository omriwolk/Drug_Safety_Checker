"""
============================================================
INGREDIENT INDEX (search by active ingredient + strength)
============================================================

Product descriptions have the form
    PRODUCT NAME - INGREDIENT A: STRENGTH; INGREDIENT B: STRENGTH - FORM

Each product is parsed once into (ingredient, strength) entries, indexed
in a HashTable keyed by ingredient name:

    "acetaminophen" -> [entry(product 123, "500 MG", 1 ingredient), ...]

Ingredient names are also kept in a merge-sorted array, so a partial
name ("metformin") is resolved by binary search (lower bound) to every
name that starts with it ("metformin hydrochloride").

NOTE: the source descriptions have lost their decimal points
(12.5 mg is stored as "125 MG", 0.25 g as "025 G"). Strengths typed by
the user are normalized the same way, so "12.5" matches "125".
"""

import re                                           # regular expressions for strengths
import time                                         # timing the index build
from typing import Iterable, Optional               # type hints

from data_structures import HashSet, HashTable, lower_bound, merge_sort


# Leading number and unit of a stored strength:
# "500 MG / 15 ML" -> ("500", "mg"); "005%" -> ("005", "%")
_STRENGTH_PATTERN = re.compile(r"^\s*([0-9]+)\s*([^\s/]*)")

# A strength typed by the user: "500", "500 mg", "12.5mg", ".5 g"
_QUERY_PATTERN = re.compile(r"^\s*([0-9][0-9.,]*|\.[0-9]+)\s*([^\s/]*)\s*$")


def normalize_name(name: str) -> str:
    """Lower case, single spaces."""
    return " ".join(name.lower().split())           # lower-case and collapse spaces


def parse_ingredients(description: str) -> list[tuple[str, str]]:
    """
    Extract (ingredient, strength) pairs from a product description.

    The ingredient segment is the first ' - ' segment after the product
    name in which every ';'-separated chunk has the form 'NAME: STRENGTH'.
    """
    segments = description.split(" - ")             # name / ingredients / form ...

    for segment in segments[1:]:                    # skip the product name
        chunks = [chunk.strip() for chunk in segment.split(";")]  # one chunk per ingredient

        if not chunks or not all(":" in chunk for chunk in chunks):
            continue                                # not the ingredient segment

        result = []
        for chunk in chunks:
            name, _, strength = chunk.partition(":")   # split at the first colon
            name = normalize_name(name)             # e.g. "metformin hydrochloride"
            if name:
                result.append((name, strength.strip().upper()))  # (name, "500 MG")
        return result                               # first matching segment wins

    return []                                       # no ingredient segment found


def parse_strength(text: str) -> tuple[str, str]:
    """Stored strength -> (number string, unit in lower case)."""
    match = _STRENGTH_PATTERN.match(text)           # leading digits + unit
    if not match:
        return "", ""                               # no number at the start
    return match.group(1), match.group(2).lower()   # ("500", "mg")


def _alphabetical(a: str, b: str) -> bool:
    return a < b                                    # comparator for names


def _by_id(a: dict, b: dict) -> bool:
    return a["id"] < b["id"]                        # comparator for results


# ============================================================
# MODEL CLASSES
# ============================================================

class IngredientEntry:
    """One active ingredient of one product."""

    __slots__ = (                                   # many entries: save memory
        "drug_id", "description", "strength",
        "number", "unit", "ingredient_count"
    )

    def __init__(
        self,
        drug_id: str,
        description: str,
        strength: str,
        ingredient_count: int
    ) -> None:
        self.drug_id = drug_id                      # product ID
        self.description = description              # full product description
        self.strength = strength                    # e.g. "500 MG / 15 ML"
        self.number, self.unit = parse_strength(strength)  # parsed once: ("500", "mg")
        self.ingredient_count = ingredient_count    # distinct ingredients in the product


class StrengthQuery:
    """
    A strength entered by the user.

    number: digits with the decimal point removed (as in the database)
    unit:   optional; empty matches any unit
    """

    __slots__ = ("number", "unit", "text")

    def __init__(self, number: str, unit: str, text: str) -> None:
        self.number = number                        # normalized digits
        self.unit = unit                            # lower-case unit or ""
        self.text = text                            # what the user typed (for display)

    @classmethod
    def parse(cls, text: str) -> "StrengthQuery":
        """Raises ValueError if the text is not a valid strength."""
        match = _QUERY_PATTERN.match(text)          # number + optional unit
        if not match:
            raise ValueError("invalid strength")

        raw = match.group(1).replace(",", "")       # "1,000" -> "1000"

        if raw.startswith("."):
            raw = "0" + raw                         # ".5" -> "0.5"

        if "." in raw:
            raw = raw.rstrip("0").rstrip(".")       # "500.0" -> "500", "12.50" -> "12.5"

        number = raw.replace(".", "")               # "12.5" -> "125" (database format)
        if not number.isdigit():                    # e.g. "." alone
            raise ValueError("invalid strength")

        return cls(number, match.group(2).lower(), text.strip())

    def matches(self, entry: IngredientEntry) -> bool:
        if entry.number != self.number:             # number must match exactly
            return False
        return not self.unit or entry.unit == self.unit  # unit only if one was given


# ============================================================
# INGREDIENT INDEX
# ============================================================

class IngredientIndex:
    """
    HashTable: ingredient name -> list of IngredientEntry
    Sorted array of ingredient names, for partial-name search.
    """

    def __init__(self) -> None:
        self._by_name = HashTable()                 # inverted index: name -> entries
        self._sorted_names: list[str] = []          # all names, sorted
        self.product_count = 0                      # products with parsed ingredients
        self.built = False                          # built lazily on first use

    @property
    def name_count(self) -> int:
        return len(self._sorted_names)              # number of distinct ingredients

    def build(self, products: Iterable[tuple[str, str]]) -> float:
        """
        Index (drug_id, description) pairs. O(P * i) for P products of
        i ingredients, plus O(U log U) to merge-sort U unique names.
        Returns the time taken in seconds.
        """
        start = time.perf_counter()                 # start timer

        for drug_id, description in products:       # every product
            ingredients = parse_ingredients(description)
            if not ingredients:                     # unparseable description
                continue

            self.product_count += 1

            unique = HashSet()                      # count distinct ingredient names
            for name, _ in ingredients:
                unique.add(name)
            count = len(unique)                     # 1 = single-ingredient product

            for name, strength in ingredients:      # one entry per ingredient
                entries = self._by_name.get(name)   # existing list for this name
                if entries is None:                 # first time we see this name
                    entries = []
                    self._by_name.put(name, entries)
                entries.append(
                    IngredientEntry(drug_id, description, strength, count)
                )

        self._sorted_names = merge_sort(list(self._by_name.keys()), _alphabetical)
        self.built = True                           # don't build again
        return time.perf_counter() - start          # seconds taken

    def find_names(self, query: str) -> list[str]:
        """
        Ingredient names matching a full or partial name.

        Binary search (lower bound) finds the first name >= query; all
        names starting with the query follow it contiguously.
        Names where the query is a whole first word or words are preferred
        ("metformin" -> "metformin hydrochloride", not "metformins...");
        if there are none, any name starting with the query is returned
        (so "acetamin" still finds "acetaminophen").
        O(log U + number of matches).
        """
        query = normalize_name(query)               # same normalization as stored names
        if not query:
            return []

        names = self._sorted_names
        index = lower_bound(names, query)           # first name >= query, O(log U)

        word_matches = []                           # query is whole word(s)
        prefix_matches = []                         # any name starting with query

        while index < len(names) and names[index].startswith(query):  # contiguous block
            name = names[index]
            prefix_matches.append(name)
            if len(name) == len(query) or not name[len(query)].isalnum():  # word boundary
                word_matches.append(name)
            index += 1

        return word_matches or prefix_matches       # prefer whole-word matches

    def search(
        self,
        names: list[str],
        strength: Optional[StrengthQuery],
        single_only: bool
    ) -> list[dict]:
        """
        Products containing any of the given ingredient names, filtered by
        strength (None = any) and single-ingredient (True = only products
        whose only active ingredient is the searched one).

        Returns [{"id", "description"}] without duplicates, sorted by ID.
        """
        seen = HashSet()                            # product IDs already in results
        results = []

        for name in names:                          # every chosen ingredient name
            for entry in self._by_name.get(name, []):   # O(1) to reach its entries
                if single_only and entry.ingredient_count != 1:
                    continue                        # combination product: skip
                if strength is not None and not strength.matches(entry):
                    continue                        # wrong strength: skip
                if seen.add(entry.drug_id):         # first time this product appears
                    results.append({
                        "id": entry.drug_id,
                        "description": entry.description
                    })

        return merge_sort(results, _by_id)          # sorted by product ID