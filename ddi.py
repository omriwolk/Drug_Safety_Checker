"""
============================================================
DRUG-DRUG INTERACTION (DDI) CHECK
============================================================

Runs after the per-product safety review, on the drug products that
passed it (the prescription).

WORKFLOW
--------
1. Extract the active ingredients of every prescription product and
   resolve each to its DDI-database name
   (e.g. "METFORMIN HYDROCHLORIDE" -> "Metformin").
2. Remove duplicate ingredients (HashSet), sort them (insertion sort)
   and generate every unique unordered pair (i < j): each pair appears
   once, with the alphabetically-first ingredient first.
3. Put the pairs in a FIFO queue.
4. Dequeue each pair and look it up in the DDI index graph (O(1)
   average). Only pairs that have an interaction file are fetched from
   GitHub: DDI/<Drug_A>__<Drug_B>.json (cached for the session).
5. Build a weighted graph of the prescription's interactions and print
   a report: ingredients ordered by number of interactions (descending);
   within each ingredient, Major > Moderate > Minor > Unknown.
6. Let the user exclude active ingredients; every product containing
   one of them is removed from the prescription.

DDI INDEX
---------
The DDI folder holds >100,000 files and is not stored locally, and
about a third of the file names are NOT in alphabetical order.
ddi_index.json (built by build_ddi_index.py) records which pairs exist
and the exact name order of each file, so the app never guesses a file
name and never sends requests for pairs without an interaction.
"""

import json                                         # parse index and interaction files
import re                                           # sanitize report file names
import textwrap                                     # wrap long report lines
import time                                         # timing and report file suffix
from dataclasses import dataclass                   # Interaction record
from datetime import date                           # report date
from pathlib import Path                            # file paths
from typing import Optional                         # type hints
from urllib.error import HTTPError, URLError        # network errors
from urllib.parse import quote                      # URL-encode file names (spaces etc.)
from urllib.request import urlopen                  # download from GitHub

from data_structures import (
    HashSet,
    HashTable,
    LinkedQueue,
    UndirectedGraph,
    binary_search,
    insertion_sort,
)


# ============================================================
# 1. CONSTANTS AND HELPERS
# ============================================================

REPORT_WIDTH = 70                                   # characters per report line

# Record names spelled differently in the DDI database. Used only when
# a name cannot be resolved directly. Lower case. Extend as needed.
INGREDIENT_SYNONYMS = HashTable()
for _record_name, _ddi_name in (
    ("aspirin", "acetylsalicylic acid"),
):
    INGREDIENT_SYNONYMS.put(_record_name, _ddi_name)    # record name -> DDI name


def severity_rank(level: str) -> int:
    """Higher = more severe: Major 3, Moderate 2, Minor 1, other 0."""
    level = (level or "").strip().lower()           # tolerate None / spacing / case
    if level == "major":
        return 3
    if level == "moderate":
        return 2
    if level == "minor":
        return 1
    return 0                                        # unknown severity


SEVERITY_NAMES = ("Unknown", "Minor", "Moderate", "Major")   # index = rank


def alphabetical(a: str, b: str) -> bool:
    """insertion_sort comparator: True if a comes before b."""
    return a < b


def extract_active_ingredients(record: dict) -> list[str]:
    """
    Return the active ingredients of one drug record (upper case,
    duplicates removed, original order kept).

    Primary source:  "active_ingredients": "AMOXICILLIN; CLAVULANIC ACID"
    Fallback:        product_description "NAME - ING A: 10 MG; ING B: 5 MG - FORM"
    """
    value = record.get("active_ingredients")        # preferred field

    if isinstance(value, list):                     # already a list
        names = [str(item) for item in value]
    elif isinstance(value, str) and value.strip():  # "A; B" string
        names = value.split(";")
    else:                                           # fall back to the description
        parts = str(record.get("product_description", "")).split(" - ")
        names = (
            [chunk.split(":")[0] for chunk in parts[1].split(";")]  # names before ':'
            if len(parts) >= 3 else []
        )

    result = []
    seen = HashSet()                                # remove duplicates, keep order
    for name in names:
        name = name.strip().upper()
        if name and seen.add(name):                 # add() is True only for new names
            result.append(name)
    return result


# ============================================================
# 2. MODEL CLASSES
# ============================================================

@dataclass
class Interaction:
    """One interaction record from DDI/<A>__<B>.json."""

    drug_a: str                                     # first name in the file
    drug_b: str                                     # second name in the file
    level: str                                      # Major / Moderate / Minor / Unknown
    mechanism: str                                  # e.g. "Synergistic effect"
    description: str                                # interaction text
    management: str                                 # management advice
    interaction_id: str                             # source database ID

    @property
    def rank(self) -> int:
        return severity_rank(self.level)            # numeric severity for sorting

    @classmethod
    def from_record(cls, record: dict) -> "Interaction":
        def field(name: str) -> str:
            text = str(record.get(name, "") or "").strip()  # missing -> ""
            return "" if text == "-" else text      # "-" means "no data"

        level = field("Level") or field("DDInter_Level") or "Unknown"

        return cls(
            drug_a=field("Drug_A"),
            drug_b=field("Drug_B"),
            level=level.capitalize(),               # "major" -> "Major"
            mechanism=field("Mechanism"),
            description=field("Interaction"),
            management=field("Management"),
            interaction_id=field("Interaction_ID"),
        )


class DrugProduct:
    """
    One prescription product.

    ingredient_keys is a sorted array of resolved ingredient keys, so
    'does this product contain X?' is answered by binary search.
    """

    def __init__(self, drug_id: str, description: str) -> None:
        self.drug_id = str(drug_id)
        self.description = description
        self.ingredient_map: list[tuple[str, str]] = []   # (raw name, resolved key)
        self.ingredient_keys: list[str] = []        # sorted unique keys

    def add_ingredient(self, raw_name: str, key: str) -> None:
        self.ingredient_map.append((raw_name, key)) # remember the mapping for the report

    def finalize(self) -> None:
        """Build the sorted, duplicate-free key array."""
        unique = []
        seen = HashSet()
        for _, key in self.ingredient_map:
            if seen.add(key):                       # skip duplicate keys
                unique.append(key)
        insertion_sort(unique, alphabetical)        # tiny array: insertion sort
        self.ingredient_keys = unique

    def contains(self, key: str) -> bool:
        return binary_search(self.ingredient_keys, key) >= 0   # O(log i)


# ============================================================
# 3. DDI DATABASE (index graph + GitHub records)
# ============================================================

class DDIDatabase:
    """
    Drug-drug interaction database access.

    Loaded once from ddi_index.json into:
        names  : array, vertex id -> canonical name
        ids    : HashTable, lower-case name -> vertex id
        graph  : UndirectedGraph on vertex ids; the edge weight is the
                 edge number k, whose file is names[a_k]__names[b_k]
    """

    def __init__(self, index_file: Path, base_url: str) -> None:
        self.index_file = index_file                # path to ddi_index.json
        self.base_url = base_url                    # GitHub raw URL of DDI/

        self.names: list[str] = []                  # vertex id -> name
        self.ids = HashTable()                      # lower-case name -> vertex id
        self.graph = UndirectedGraph()              # all known interacting pairs
        self._edges: list[int] = []                 # flat [a0, b0, a1, b1, ...]
        self._loaded = False                        # load lazily, once

        # file stem -> Interaction, for records already fetched this session
        # (a repeated DDI check does not download them again).
        self._cache = HashTable()

    def is_available(self) -> bool:
        return self.index_file.exists()             # index built?

    def load(self) -> Optional[float]:
        """
        Build the index structures. O(V + E).
        Returns the time taken, or None if already loaded.
        """
        if self._loaded:                            # already in memory
            return None

        start = time.perf_counter()

        with self.index_file.open("r", encoding="utf-8") as file:
            data = json.load(file)                  # {"names": [...], "edges": [...]}

        self.names = data["names"]
        self._edges = data["edges"]

        for vertex_id, name in enumerate(self.names):   # V vertices
            self.ids.put(name.lower(), vertex_id)       # case-insensitive lookup
            self.graph.add_vertex(vertex_id)

        edges = self._edges
        for k in range(len(edges) // 2):            # E edges
            self.graph.add_edge(edges[2 * k], edges[2 * k + 1], k)  # weight = edge number

        self._loaded = True
        return time.perf_counter() - start

    @property
    def vertex_count(self) -> int:
        return self.graph.vertex_count

    @property
    def edge_count(self) -> int:
        return self.graph.edge_count

    def resolve(self, raw_name: str) -> Optional[str]:
        """
        Map a record ingredient name to a DDI key (lower case).

        Tries the full name, then drops trailing words, so salts and
        forms are removed: "LOSARTAN POTASSIUM" -> "losartan".
        O(w) hash lookups for a name of w words.
        """
        words = raw_name.strip().lower().split()    # e.g. ["losartan", "potassium"]

        while words:
            candidate = " ".join(words)             # current attempt
            if self.ids.contains(candidate):        # known DDI name
                return candidate

            synonym = INGREDIENT_SYNONYMS.get(candidate)   # known spelling difference?
            if synonym is not None and self.ids.contains(synonym):
                return synonym

            words.pop()                             # drop the last word and retry

        return None                                 # not in the DDI database

    def display_name(self, key: str) -> str:
        vertex_id = self.ids.get(key)
        return key if vertex_id is None else self.names[vertex_id]   # original spelling

    def find_interaction_file(self, key_a: str, key_b: str) -> Optional[str]:
        """
        File stem for the pair, in its real name order, or None if the
        database has no interaction for it. O(1) average.
        """
        id_a = self.ids.get(key_a)                  # name -> vertex id
        id_b = self.ids.get(key_b)
        if id_a is None or id_b is None:            # either name unknown
            return None

        k = self.graph.get_edge(id_a, id_b)         # edge number, or None
        if k is None:                               # no interaction file
            return None

        first = self.names[self._edges[2 * k]]      # name order as in the file name
        second = self.names[self._edges[2 * k + 1]]
        return f"{first}__{second}"

    def fetch_interaction(self, file_stem: str) -> Interaction:
        """
        Download and parse DDI/<file_stem>.json from GitHub.
        Records are cached, so each file is downloaded at most once
        per session. O(1) average for a cached record.
        """
        cached = self._cache.get(file_stem)         # fetched earlier this session?
        if cached is not None:
            return cached

        url = f"{self.base_url}/{quote(file_stem + '.json')}"   # encode spaces etc.

        try:
            with urlopen(url, timeout=30) as response:
                record = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:                  # e.g. 404
            raise RuntimeError(f"GitHub returned HTTP {error.code}") from error
        except URLError as error:                   # no connection
            raise ConnectionError(f"could not connect: {error.reason}") from error
        except json.JSONDecodeError as error:       # malformed file
            raise RuntimeError("invalid JSON") from error

        if not isinstance(record, dict):
            raise RuntimeError("invalid record format")

        interaction = Interaction.from_record(record)
        self._cache.put(file_stem, interaction)     # remember for later checks
        return interaction


# ============================================================
# 4. PAIR GENERATION
# ============================================================

class PairGenerator:
    """Unique ingredients -> queue of unique, alphabetically ordered pairs."""

    @staticmethod
    def unique_sorted(products: list[DrugProduct]) -> list[str]:
        """Remove duplicates with a HashSet, then insertion-sort."""
        seen = HashSet()
        unique = []
        for product in products:                    # every product
            for key in product.ingredient_keys:     # every ingredient
                if seen.add(key):                   # first occurrence only
                    unique.append(key)
        insertion_sort(unique, alphabetical)        # small k: insertion sort
        return unique

    @staticmethod
    def build_queue(unique_sorted: list[str]) -> LinkedQueue:
        """
        Enqueue every pair (unique[i], unique[j]) with i < j.
        Because the array is sorted, the first item of each pair is
        always alphabetically first, and no pair is produced twice.
        """
        queue = LinkedQueue()
        n = len(unique_sorted)
        for i in range(n):                          # first item of the pair
            for j in range(i + 1, n):               # only later items: no repeats
                queue.enqueue((unique_sorted[i], unique_sorted[j]))
        return queue                                # n(n-1)/2 pairs


# ============================================================
# 5. REPORT
# ============================================================

class DDIReport:
    """
    Builds the interaction report from the prescription graph
    (vertices = ingredient keys, edge weight = Interaction).
    """

    def __init__(
        self,
        graph: UndirectedGraph,
        products: list[DrugProduct],
        display_names: HashTable,
        unresolved: list[str],
        pairs_checked: int,
        failed: list[str]
    ) -> None:
        self.graph = graph                          # prescription interaction graph
        self.products = products
        self.display_names = display_names          # key -> printable name
        self.unresolved = unresolved                # ingredients not in DDI database
        self.pairs_checked = pairs_checked
        self.failed = failed                        # downloads that failed

        # key -> (degree, [unknown, minor, moderate, major] counts)
        self.stats = HashTable()
        self.severity_totals = [0, 0, 0, 0]         # whole-prescription counts

        for vertex in graph.vertices():             # every ingredient
            counts = [0, 0, 0, 0]
            for partner, interaction in graph.neighbours(vertex):
                counts[interaction.rank] += 1       # per-ingredient severity count
                if vertex < partner:                # count each edge once
                    self.severity_totals[interaction.rank] += 1
            self.stats.put(vertex, (graph.degree(vertex), counts))

        self.ranked = self._rank_ingredients()      # report order

    # ---------------- ordering ----------------

    def _rank_ingredients(self) -> list[str]:
        """Most interactions first; ties: more Major, more Moderate, A-Z."""
        stats = self.stats

        def before(a: str, b: str) -> bool:
            degree_a, counts_a = stats.get(a)
            degree_b, counts_b = stats.get(b)
            if degree_a != degree_b:
                return degree_a > degree_b          # more interactions first
            if counts_a[3] != counts_b[3]:
                return counts_a[3] > counts_b[3]    # then more Major
            if counts_a[2] != counts_b[2]:
                return counts_a[2] > counts_b[2]    # then more Moderate
            return a < b                            # then alphabetical

        ingredients = list(self.graph.vertices())
        insertion_sort(ingredients, before)
        return ingredients

    def sorted_interactions(self, key: str) -> list[tuple[str, Interaction]]:
        """Major > Moderate > Minor > Unknown; ties A-Z by partner."""
        def before(x: tuple, y: tuple) -> bool:
            if x[1].rank != y[1].rank:
                return x[1].rank > y[1].rank        # more severe first
            return x[0] < y[0]                      # then partner name

        items = list(self.graph.neighbours(key))    # (partner, Interaction)
        insertion_sort(items, before)
        return items

    # ---------------- helpers ----------------

    def display(self, key: str) -> str:
        return self.display_names.get(key, key)

    def interaction_count(self, key: str) -> int:
        return self.stats.get(key, (0, None))[0]    # degree

    def products_containing(self, key: str) -> list[str]:
        return [p.drug_id for p in self.products if p.contains(key)]   # binary search each

    @staticmethod
    def _wrap(prefix: str, text: str) -> str:
        return textwrap.fill(
            text,
            width=REPORT_WIDTH,
            initial_indent=prefix,                  # label on the first line
            subsequent_indent=" " * len(prefix)     # align continuation lines
        )

    @staticmethod
    def _breakdown(counts: list[int]) -> str:
        parts = [
            f"{SEVERITY_NAMES[rank]} {counts[rank]}"
            for rank in (3, 2, 1, 0) if counts[rank]    # only non-zero, most severe first
        ]
        return ", ".join(parts)

    # ---------------- rendering ----------------

    def render(self, patient_id: str, prescription_id: str) -> str:
        lines: list[str] = []
        add = lines.append                          # shorthand
        totals = self.severity_totals

        add("=" * REPORT_WIDTH)
        add("DRUG-DRUG INTERACTION REPORT")
        add("=" * REPORT_WIDTH)
        add(f"Patient ID                : {patient_id}")
        add(f"Prescription ID           : {prescription_id}")
        add(f"Date                      : {date.today().isoformat()}")
        add(f"Drug products             : {len(self.products)}")
        add(f"Unique active ingredients : {self.graph.vertex_count}")
        add(f"Ingredient pairs checked  : {self.pairs_checked}")
        add(f"Interactions found        : {self.graph.edge_count} "
            f"(Major {totals[3]}, Moderate {totals[2]}, "
            f"Minor {totals[1]}, Unknown {totals[0]})")

        add("")
        add("PRESCRIPTION PRODUCTS")
        add("-" * REPORT_WIDTH)
        for number, product in enumerate(self.products, start=1):
            add(f"{number}. ID {product.drug_id} - {product.description}")
            mapping = "; ".join(                    # "RAW -> DDI name" per ingredient
                f"{raw} -> {self.display(key)}"
                for raw, key in product.ingredient_map
            ) or "(no active ingredients found)"
            add(self._wrap("   Active ingredients: ", mapping))

        if self.unresolved:                         # warn: not checked
            add("")
            add(self._wrap(
                "WARNING - not in the DDI database, NOT checked: ",
                ", ".join(self.unresolved)
            ))

        if self.failed:                             # warn: download failed
            add("")
            add("WARNING - interaction files that could not be retrieved "
                "(check manually):")
            for entry in self.failed:
                add(f"   - {entry}")

        add("")
        add("INTERACTIONS BY ACTIVE INGREDIENT")
        add("=" * REPORT_WIDTH)

        number = 0                                  # numbering of listed ingredients
        without = []                                # ingredients with no interactions

        for key in self.ranked:                     # most interactions first
            degree, counts = self.stats.get(key)
            if degree == 0:
                without.append(self.display(key))
                continue

            number += 1
            add("")
            add(f"{number}. {self.display(key).upper()} - "
                f"{degree} interaction(s) ({self._breakdown(counts)})")
            add(f"   In product(s): {', '.join(self.products_containing(key))}")

            for partner, interaction in self.sorted_interactions(key):   # Major first
                add("")
                add(f"   [{interaction.level.upper()}] "
                    f"{self.display(key)} <-> {self.display(partner)}")
                for label, text in (
                    ("Mechanism", interaction.mechanism),
                    ("Interaction", interaction.description),
                    ("Management", interaction.management),
                ):
                    if text:                        # skip empty fields
                        add(self._wrap(f"     {label:<11}: ", text))

        if number == 0:
            add("")
            add("No interactions were found between the prescription's "
                "active ingredients.")

        if without:
            add("")
            add(self._wrap("No interactions found for: ", ", ".join(without)))

        add("=" * REPORT_WIDTH)
        return "\n".join(lines)                     # whole report as one string


# ============================================================
# 6. INTERACTION DECISION (user interface)
# ============================================================

class InteractionDecision:
    """Prompts the user to exclude active ingredients."""

    @staticmethod
    def choose_exclusions(report: DDIReport) -> list[str]:
        ranked = report.ranked                      # same order as the report

        print("\n" + "=" * REPORT_WIDTH)
        print("EXCLUDE ACTIVE INGREDIENTS FROM THE PRESCRIPTION")
        print("=" * REPORT_WIDTH)
        for number, key in enumerate(ranked, start=1):
            print(f"{number}. {report.display(key)} "
                  f"({report.interaction_count(key)} interaction(s))")

        while True:
            text = input(
                "\nNumbers of ingredients to exclude, separated by commas "
                "(Enter = exclude none): "
            ).strip()

            if not text:                            # exclude nothing
                return []

            chosen = []
            seen = HashSet()                        # ignore repeated numbers
            valid = True

            for part in text.split(","):
                part = part.strip()
                if not part:
                    continue
                if not part.isdigit() or not 1 <= int(part) <= len(ranked):
                    print(f"Invalid number: {part}")
                    valid = False
                    break                           # ask again
                key = ranked[int(part) - 1]
                if seen.add(key):
                    chosen.append(key)

            if valid:
                return chosen

    @staticmethod
    def confirm_removal(products: list[DrugProduct], excluded: list[str]) -> bool:
        print(f"\nExcluded ingredient(s): {', '.join(excluded)}")
        print("The following drug product(s) will be removed:")
        for product in products:
            print(f" - {product.drug_id}: {product.description}")

        while True:
            answer = input("Confirm removal? (yes/no): ").strip().lower()
            if answer in ("yes", "y"):
                return True
            if answer in ("no", "n"):
                return False
            print("Invalid answer. Please try again.")


# ============================================================
# 7. DDI CHECKER (controller)
# ============================================================

class DDIChecker:
    """Coordinates the DDI workflow (stages 1-6 in the module docstring)."""

    def __init__(self, database: DDIDatabase, report_dir: Path) -> None:
        self.database = database                    # index + GitHub access
        self.report_dir = report_dir                # where reports are saved

    def run(
        self,
        prescription_drugs: list[dict],
        patient_id: str,
        prescription_id: str
    ) -> tuple[list[str], list[str]]:
        """
        Run the check on the prescription's drugs
        ({"id", "description", "active_ingredients"} dicts).

        Returns (drug IDs to remove, excluded ingredient names).
        """
        if not self.database.is_available():        # index never built
            print(f"\nDDI index not found: {self.database.index_file.name}")
            print("Build it once with:  python3 build_ddi_index.py")
            return [], []

        try:
            seconds = self.database.load()          # O(V + E), once per session
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"\nCould not load the DDI index: {error}")
            return [], []

        if seconds is not None:                     # first load: report timing
            print(f"\nDDI index loaded: {self.database.vertex_count} "
                  f"ingredients, {self.database.edge_count} interacting "
                  f"pairs ({seconds:.2f} s).")

        # 1. Extract and resolve active ingredients.
        products, display_names, unresolved = self._extract(prescription_drugs)

        # 2. Unique ingredients, sorted.
        unique = PairGenerator.unique_sorted(products)
        if len(unique) < 2:
            print("\nFewer than two distinct active ingredients; "
                  "nothing to check.")
            return [], []

        # 3. Queue of unique pairs.
        queue = PairGenerator.build_queue(unique)
        print(f"\nChecking {len(queue)} ingredient pair(s) from "
              f"{len(unique)} unique active ingredient(s)...")

        # 4. Look up each pair.
        graph, pairs_checked, failed = self._check_pairs(unique, queue)

        # 5. Report.
        report = DDIReport(
            graph, products, display_names, unresolved, pairs_checked, failed
        )
        text = report.render(patient_id, prescription_id)
        print("\n" + text)
        print(f"\nReport saved to: {self._save_report(text, prescription_id)}")

        # 6. Exclusions.
        excluded = InteractionDecision.choose_exclusions(report)
        if not excluded:
            return [], []

        to_remove = [
            product for product in products
            if any(product.contains(key) for key in excluded)   # binary search per key
        ]
        excluded_names = [report.display(key) for key in excluded]

        if not InteractionDecision.confirm_removal(to_remove, excluded_names):
            return [], []

        return [product.drug_id for product in to_remove], excluded_names

    # ---------------- stages ----------------

    def _extract(self, prescription_drugs: list[dict]):
        """Build DrugProducts with resolved ingredient keys."""
        products = []
        display_names = HashTable()                 # key -> printable name
        unresolved = []                             # names not in DDI database
        unresolved_seen = HashSet()

        for drug in prescription_drugs:
            product = DrugProduct(drug["id"], drug.get("description", ""))

            for raw_name in drug.get("active_ingredients") or []:
                key = self.database.resolve(raw_name)   # DDI key or None

                if key is None:                     # not found: keep raw name
                    key = raw_name.strip().lower()
                    display_names.put(
                        key, f"{raw_name.strip().upper()} (not in DDI database)"
                    )
                    if unresolved_seen.add(key):
                        unresolved.append(raw_name.strip().upper())
                else:
                    display_names.put(key, self.database.display_name(key))

                product.add_ingredient(raw_name, key)

            product.finalize()                      # sorted key array
            products.append(product)

        return products, display_names, unresolved

    def _check_pairs(self, unique: list[str], queue: LinkedQueue):
        """Dequeue every pair; fetch only pairs that exist in the index."""
        graph = UndirectedGraph()                   # prescription interaction graph
        for key in unique:
            graph.add_vertex(key)                   # every ingredient is a vertex

        pairs_checked = 0
        failed = []

        while not queue.is_empty():
            key_a, key_b = queue.dequeue()          # FIFO order
            pairs_checked += 1

            file_stem = self.database.find_interaction_file(key_a, key_b)   # O(1)
            if file_stem is None:                   # no interaction known
                continue

            try:
                interaction = self.database.fetch_interaction(file_stem)
            except (RuntimeError, ConnectionError) as error:
                failed.append(f"{file_stem}.json: {error}")   # reported as warning
                continue

            graph.add_edge(key_a, key_b, interaction)   # weight = interaction record

        return graph, pairs_checked, failed

    def _save_report(self, text: str, prescription_id: str) -> Path:
        """Save the report; the time suffix keeps every run's report."""
        self.report_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", prescription_id)   # safe file name
        path = self.report_dir / f"{safe_name}_{time.strftime('%H%M%S')}.txt"
        path.write_text(text + "\n", encoding="utf-8")
        return path