"""
============================================================
DRUG SAFETY CHECKER
============================================================

Application for reviewing drug safety
information using an existing JSON drug database.


WORKFLOW
--------

1. Select a saved patient (by list number or ID; list sorted by ID)
   or add a new patient.
2. For a saved patient, list the drug products prescribed in
   earlier prescriptions and let the user choose which to include.
   Every chosen product still goes through the safety review.
3. Search for a drug by product ID (exact) or active ingredient
   (full/partial name) with an optional strength and an
   "only active ingredient" filter.
4. Select a drug from the search results.
5. Retrieve the corresponding drug record (from GitHub).
6. Display the product description.
7. Review general safety sections in sequence:
       - Boxed warning
       - Contraindications
       - Warnings and precautions
       - Drug interactions
8. Review special-population sections when relevant:
       - Pregnancy
       - Lactation
       - Pediatric use
       - Geriatric use
       - Renal impairment
       - Hepatic impairment
9. For each populated section, choose:
       - Continue (optional comment; the section keeps
         being shown in future reviews, with its comments)
       - Return to drug search
       - Ignore for this patient
       - Ignore for all patients
10. Record ignore reasons, comments and review history.
11. Add drugs that passed the review to a prescription
    (review_data/prescriptions.json), with their active ingredients.
12. When drug selection is finished and the prescription has 2 or more
    products, offer the drug-drug interaction (DDI) check (see ddi.py):
    report interactions per active ingredient and let the user exclude
    ingredients (and every product that contains them). Afterwards the
    user can return to the drug search to add products, or finish the
    drug selection.
13. Collect administration instructions for every product:
    units per dose, times per day and free-text comments.


GENERATED FILES (review_data/)
------------------------------

patients.json            Saved patients.
ignored_warnings.json    Ignore decisions (per patient / global).
section_comments.json    Comments written with 'Continue'.
review_history.json      Chronological log of every decision.
prescriptions.json       One prescription per session: patient ID,
                         date, and for each drug: ID, description,
                         active ingredients and administration.
ddi_reports/             DDI report of every DDI check.


OTHER MODULES
-------------

data_structures.py       From-scratch data structures and algorithms.
ingredient_index.py      Search by active ingredient + strength.
ddi.py                   Drug-drug interaction check.
build_ddi_index.py       Builds ddi_index.json (run once).
"""


# ============================================================
# 1. IMPORTS
# ============================================================

import json                                         # read/write JSON files

from dataclasses import dataclass, asdict           # Patient record + conversion to dict

from datetime import datetime, timezone, date       # timestamps, dates, ages

from pathlib import Path                            # file paths

from typing import Any, Optional                    # type hints

from urllib.request import urlopen                  # download drug records

from urllib.error import HTTPError, URLError        # network errors

from data_structures import HashSet, HashTable, insertion_sort   # from-scratch DS

from ddi import DDIChecker, DDIDatabase, extract_active_ingredients   # DDI check

from ingredient_index import IngredientIndex, StrengthQuery   # ingredient search


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Resolve the directory containing this Python script.
# All database paths are relative to this directory.
BASE_DIR = Path(__file__).resolve().parent

# Existing drug database files.
DRUG_INDEX_FILE = BASE_DIR / "drug_index.json"      # description -> [IDs]

ID_REGISTRY_FILE = BASE_DIR / "id_registry.json"    # [{id, product_description}]

# Drug records are fetched individually from the public GitHub repository.
# The large drug_records/ folder does not need to be stored locally.
GITHUB_RECORDS_URL = (
    "https://raw.githubusercontent.com/"
    "omriwolk/Drug_Safety_Checker/"
    "main/drug_records"
)

# Application-generated data.
# These files are kept separate from the original drug database.
DATA_DIR = BASE_DIR / "review_data"

IGNORED_FILE = DATA_DIR / "ignored_warnings.json"

HISTORY_FILE = DATA_DIR / "review_history.json"

PATIENTS_FILE = DATA_DIR / "patients.json"

PRESCRIPTIONS_FILE = DATA_DIR / "prescriptions.json"

COMMENTS_FILE = DATA_DIR / "section_comments.json"

# Age thresholds.
PEDIATRIC_AGE_LIMIT = 18                            # under 18: pediatric section

GERIATRIC_AGE_LIMIT = 65                            # 65 and over: geriatric section

REPRODUCTIVE_MIN_AGE = 12                           # pregnancy/lactation asked 12-60

REPRODUCTIVE_MAX_AGE = 60

# Maximum number of search results displayed at once.
MAX_RESULTS_SHOWN = 50

# Words that finish the drug selection at the search menu.
FINISH_WORDS = ("done", "exit", "quit", "finish")

# Drug-drug interaction (DDI) check.
# Index of the DDI folder, built by build_ddi_index.py.
DDI_INDEX_FILE = BASE_DIR / "ddi_index.json"

# Interaction files are fetched individually from GitHub.
GITHUB_DDI_URL = (
    "https://raw.githubusercontent.com/"
    "omriwolk/Drug_Safety_Checker/"
    "main/DDI"
)

DDI_REPORTS_DIR = DATA_DIR / "ddi_reports"

# The DDI check is offered when the prescription has at least
# this number of drug products.
DDI_MIN_PRODUCTS = 2

# Administration limits (input validation).
MAX_UNITS_PER_DOSE = 100

MAX_TIMES_PER_DAY = 24


# ============================================================
# 3. JSON STORAGE
# ============================================================

class JSONStorage:
    """
    Centralized JSON file management.

    Responsibilities:
        - Load JSON files.
        - Return default values when files do not exist.
        - Save Python objects as JSON.
        - Create parent directories automatically.
        - Use atomic file replacement when saving.

    Other classes use this class instead of implementing
    their own JSON file operations.
    """

    @staticmethod
    def load(path: Path, default: Any = None) -> Any:
        """
        Load a JSON file.

        Parameters:
            path:    Path to the JSON file.
            default: Value returned if the file does not exist.

        Returns:
            Python dictionary, list, or another JSON-compatible object.
        """

        if not path.exists():                       # first run: no file yet
            return default

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)                  # parse the file

    @staticmethod
    def save(path: Path, data: Any) -> None:
        """
        Save Python data as JSON.

        A temporary file is written first to reduce the risk
        of leaving an incomplete JSON file if saving is interrupted.
        """

        path.parent.mkdir(parents=True, exist_ok=True)   # make sure the folder exists

        temporary_path = path.with_suffix(path.suffix + ".tmp")   # e.g. patients.json.tmp

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)   # readable JSON

        # Replace the previous file with the completed temporary file.
        temporary_path.replace(path)                # atomic rename


# ============================================================
# 4. PATIENT
# ============================================================

@dataclass
class Patient:
    """
    One patient. Age is never stored; it is always calculated
    from date_of_birth so it stays correct between sessions.

    pregnancy / lactation: True, False, or None (unknown).
    """

    patient_id: str
    sex: str
    date_of_birth: str            # ISO format: YYYY-MM-DD
    renal_impairment: bool
    hepatic_impairment: bool
    pregnancy: Optional[bool] = None
    lactation: Optional[bool] = None

    # ---------------- age ----------------

    @property
    def birth_date(self) -> date:
        return date.fromisoformat(self.date_of_birth)   # "2000-12-03" -> date

    @property
    def age(self) -> int:
        """Age in whole years, calculated from date of birth."""
        today = date.today()
        born = self.birth_date
        return (
            today.year - born.year                  # year difference...
            - ((today.month, today.day) < (born.month, born.day))   # ...minus 1 before birthday
        )

    # ---------------- reproductive rules ----------------

    @property
    def is_male(self) -> bool:
        return self.sex.strip().lower() in ("male", "m")

    @property
    def can_edit_reproductive(self) -> bool:
        """
        Pregnancy/lactation are editable only for non-male patients
        aged 12-60 (inclusive).
        """
        return (
            not self.is_male
            and REPRODUCTIVE_MIN_AGE <= self.age <= REPRODUCTIVE_MAX_AGE
        )

    def apply_age_rules(self) -> bool:
        """
        Automatically set pregnancy and lactation to No (False)
        when they cannot apply (male, under 12, or over 60).

        Returns True if any value was changed.
        """
        if self.can_edit_reproductive:              # rules don't apply
            return False

        changed = (
            self.pregnancy is not False or self.lactation is not False
        )
        self.pregnancy = False
        self.lactation = False
        return changed                              # caller saves if True

    # ---------------- display ----------------

    @staticmethod
    def _fmt(value: Optional[bool]) -> str:
        """Format True/False/None as Yes/No/Unknown."""
        if value is None:
            return "Unknown"
        return "Yes" if value else "No"

    def display(self) -> None:
        print("\n" + "=" * 60)
        print("PATIENT DETAILS")
        print("=" * 60)
        print(f"Patient ID          : {self.patient_id}")
        print(f"Sex                 : {self.sex}")
        print(f"Date of birth       : {self.date_of_birth}")
        print(f"Age                 : {self.age}")
        print(f"Renal impairment    : {self._fmt(self.renal_impairment)}")
        print(f"Hepatic impairment  : {self._fmt(self.hepatic_impairment)}")
        print(f"Pregnant/possibly   : {self._fmt(self.pregnancy)}")
        print(f"Breastfeeding       : {self._fmt(self.lactation)}")
        print("=" * 60)

    def relevant_sections(self) -> dict[str, bool]:
        """Which special-population sections are relevant."""
        return {
            "pregnancy": self.pregnancy is True,
            "lactation": self.lactation is True,
            "pediatric_use": self.age < PEDIATRIC_AGE_LIMIT,
            "geriatric_use": self.age >= GERIATRIC_AGE_LIMIT,
            "renal_impairment": self.renal_impairment,
            "hepatic_impairment": self.hepatic_impairment,
        }


# ============================================================
# 4b. PATIENT STORE (saved patients)
# ============================================================

class PatientStore:
    """
    Loads and saves patients in review_data/patients.json.
    Patients are held in a HashTable: patient ID -> Patient.
    """

    def __init__(self, storage_file: Path) -> None:
        self.storage_file = storage_file
        raw = JSONStorage.load(storage_file, {})    # {id: {...fields...}}
        self.patients = HashTable()                 # patient ID -> Patient

        for patient_id, data in raw.items():
            try:
                self.patients.put(patient_id, Patient(**data))   # rebuild Patient objects
            except (TypeError, ValueError):         # missing/invalid fields
                print(f"Skipping unreadable patient record: {patient_id}")

    def exists(self, patient_id: str) -> bool:
        return self.patients.contains(patient_id)   # O(1) average

    def find(self, patient_id: str) -> Optional[Patient]:
        """Exact patient ID lookup. O(1) average."""
        return self.patients.get(patient_id.strip())

    def save(self, patient: Patient) -> None:
        """Add or update one patient and write the file."""
        self.patients.put(patient.patient_id, patient)   # insert or replace
        JSONStorage.save(
            self.storage_file,
            {pid: asdict(p) for pid, p in self.patients.items()}   # to plain JSON
        )

    @staticmethod
    def _id_before(a: Patient, b: Patient) -> bool:
        """
        Comparator: numeric IDs in numeric order (2233568 before
        123456789), then non-numeric IDs alphabetically.
        """
        a_id = a.patient_id.strip()
        b_id = b.patient_id.strip()
        a_numeric = a_id.isdigit()                  # all digits?
        b_numeric = b_id.isdigit()

        if a_numeric and b_numeric:                 # both numeric
            if int(a_id) != int(b_id):
                return int(a_id) < int(b_id)        # compare as numbers
            return a_id < b_id                      # e.g. "007" vs "7"

        if a_numeric != b_numeric:                  # one numeric, one not
            return a_numeric                        # numeric IDs first

        return a_id.lower() < b_id.lower()          # both text: alphabetical

    def sorted_list(self) -> list[Patient]:
        """
        Patients sorted by ID. Insertion sort: the patient list is small,
        and after the first session it is nearly sorted already, where
        insertion sort runs in O(n).
        """
        patients = list(self.patients.values())     # array of patients
        insertion_sort(patients, self._id_before)   # sort in place
        return patients


# ============================================================
# 5. PATIENT MANAGER
# ============================================================

class PatientManager:
    """Selects, creates and edits patients interactively."""

    # ---------------- input helpers ----------------

    @staticmethod
    def ask_yes_no(
        question: str,
        allow_unknown: bool = False,
        current: Optional[bool] = None,
        has_current: bool = False
    ) -> Optional[bool]:
        """
        Ask a yes/no(/unknown) question.

        If has_current is True, pressing Enter keeps the current value.
        """
        suffix = " (yes/no/unknown)" if allow_unknown else " (yes/no)"

        if has_current:
            suffix += f" [Enter = keep {Patient._fmt(current)}]"

        while True:                                 # repeat until valid
            answer = input(question + suffix + ": ").strip().lower()

            if answer == "" and has_current:
                return current                      # keep existing value
            if answer in ("yes", "y"):
                return True
            if answer in ("no", "n"):
                return False
            if allow_unknown and answer in ("unknown", "u", "unsure"):
                return None

            print("Invalid answer. Please try again.")

    @staticmethod
    def ask_date_of_birth() -> str:
        """Ask for a valid date of birth (YYYY-MM-DD)."""
        while True:
            text = input("Date of birth (YYYY-MM-DD): ").strip()

            try:
                born = datetime.strptime(text, "%Y-%m-%d").date()   # validates format
            except ValueError:
                print("Invalid format. Example: 1985-03-27")
                continue

            if born > date.today():
                print("Date of birth cannot be in the future.")
                continue

            if date.today().year - born.year > 120:
                print("Please check the year; age would exceed 120.")
                continue

            return born.isoformat()                 # store as "YYYY-MM-DD"

    # ---------------- selecting ----------------

    @staticmethod
    def _resolve_choice(
        store: PatientStore,
        patients: list[Patient],
        choice: str
    ) -> Optional[Patient]:
        """
        Interpret the user's input as a list number or a patient ID.
        If it matches both (different patients), ask which was meant.
        If it matches nothing, offer to add a new patient with that ID.
        """
        by_id = store.find(choice)                  # O(1) ID lookup

        by_number = None
        if choice.isdigit() and 1 <= int(choice) <= len(patients):
            by_number = patients[int(choice) - 1]   # O(1) list-number lookup

        if by_id is not None and by_number is not None and by_id is not by_number:
            print(                                  # ambiguous input
                f"\n'{choice}' matches list number {choice} "
                f"(ID {by_number.patient_id}) and also patient ID {choice}."
            )
            while True:
                answer = input(
                    "Type 'L' for the list number or 'I' for the patient ID: "
                ).strip().lower()
                if answer == "l":
                    return by_number
                if answer == "i":
                    return by_id
                print("Invalid answer. Please type L or I.")

        if by_id is not None:                       # matched an ID
            return by_id

        if by_number is not None:                   # matched a list number
            return by_number

        print(f"\nNo patient with list number or ID '{choice}'.")

        if PatientManager.ask_yes_no(f"Add a new patient with ID {choice}?"):
            return PatientManager.create_new(store, patient_id=choice)

        return None                                 # back to the list

    @staticmethod
    def select_patient(store: PatientStore) -> Patient:
        """
        Main entry: list saved patients (sorted by ID), select one by
        list number or ID (or add a new one), show details, offer
        editing. Returns the chosen Patient.
        """
        while True:
            patients = store.sorted_list()          # sorted by ID

            print("\n" + "=" * 60)
            print("SAVED PATIENTS")
            print("=" * 60)

            if patients:
                for number, p in enumerate(patients, start=1):
                    print(
                        f"{number}. ID: {p.patient_id} | "
                        f"Sex: {p.sex} | Age: {p.age}"
                    )
                prompt = (
                    "\nSelect a patient by list number or ID, "
                    "or type 'N' to add a new patient: "
                )
            else:
                print("(no saved patients)")
                prompt = "\nType 'N' to add a new patient: "

            choice = input(prompt).strip()

            if not choice:                          # empty input
                print("Please make a selection.")
                continue

            if choice.lower() in ("n", "new"):      # add a new patient
                patient = PatientManager.create_new(store)
            else:
                patient = PatientManager._resolve_choice(store, patients, choice)
                if patient is None:                 # nothing chosen
                    continue

            # Age may have crossed a threshold since the last session.
            if patient.apply_age_rules():
                store.save(patient)
                print(
                    "\nNote: pregnancy and lactation were set to No "
                    "automatically based on sex/age."
                )

            patient.display()

            if PatientManager.ask_yes_no("Do you want to edit this data?"):
                PatientManager.edit(patient)
                store.save(patient)
                print("\nChanges saved.")
                patient.display()

            return patient

    # ---------------- creating ----------------

    @staticmethod
    def create_new(
        store: PatientStore,
        patient_id: Optional[str] = None
    ) -> Patient:
        """
        Collect a new patient's data and save it.
        If patient_id is given (and not already used), it is not asked again.
        """
        print("\n" + "=" * 60)
        print("NEW PATIENT")
        print("=" * 60)

        if patient_id is not None:                  # ID passed from the selection prompt
            patient_id = patient_id.strip()
            if not patient_id or store.exists(patient_id):
                patient_id = None                   # unusable: ask instead
            else:
                print(f"Patient ID: {patient_id}")

        while patient_id is None:                   # ask until a free ID is given
            entered = input("Patient ID: ").strip()

            if not entered:
                print("Patient ID is required.")
            elif store.exists(entered):
                print("That ID already exists. Choose a different ID.")
            else:
                patient_id = entered

        sex = ""
        while not sex:                              # sex is required
            sex = input("Sex: ").strip()

        patient = Patient(
            patient_id=patient_id,
            sex=sex,
            date_of_birth=PatientManager.ask_date_of_birth(),
            renal_impairment=PatientManager.ask_yes_no(
                "Does the patient have renal impairment?"
            ),
            hepatic_impairment=PatientManager.ask_yes_no(
                "Does the patient have hepatic impairment?"
            ),
        )

        # Pregnancy/lactation are asked only when they can apply.
        if patient.can_edit_reproductive:
            patient.pregnancy = PatientManager.ask_yes_no(
                "Is the patient pregnant or possibly pregnant?",
                allow_unknown=True
            )
            patient.lactation = PatientManager.ask_yes_no(
                "Is the patient breastfeeding?",
                allow_unknown=True
            )
        else:
            patient.apply_age_rules()               # set both to No

        store.save(patient)
        print("\nPatient saved.")
        return patient

    # ---------------- editing ----------------

    @staticmethod
    def edit(patient: Patient) -> None:
        """Edit renal/hepatic, and pregnancy/lactation when allowed."""
        print("\nEDIT PATIENT (press Enter to keep a value)")

        patient.renal_impairment = PatientManager.ask_yes_no(
            "Renal impairment?",
            current=patient.renal_impairment,
            has_current=True
        )

        patient.hepatic_impairment = PatientManager.ask_yes_no(
            "Hepatic impairment?",
            current=patient.hepatic_impairment,
            has_current=True
        )

        if patient.can_edit_reproductive:
            patient.pregnancy = PatientManager.ask_yes_no(
                "Pregnant or possibly pregnant?",
                allow_unknown=True,
                current=patient.pregnancy,
                has_current=True
            )
            patient.lactation = PatientManager.ask_yes_no(
                "Breastfeeding?",
                allow_unknown=True,
                current=patient.lactation,
                has_current=True
            )
        else:
            patient.apply_age_rules()
            print(
                "\nPregnancy and lactation are set to No "
                "(not applicable for this patient)."
            )


# ============================================================
# 6. DRUG REPOSITORY
# ============================================================

class DrugRepository:
    """
    Provides access to the existing drug database.

    Reads:
        drug_index.json
        id_registry.json

    Retrieves:
        drug_records/<drug_id>.json from GitHub

    Responsibilities:
        - Load the drug indexes into a HashTable: drug ID -> description.
        - Search by product ID (O(1)) or active ingredient + strength
          (IngredientIndex).
        - Retrieve the complete drug record.
    """

    def __init__(self, index_file: Path, registry_file: Path) -> None:
        """
        Initialize the repository and load the indexes once,
        so they are not re-read during every search.
        """

        self.index_file = index_file
        self.registry_file = registry_file

        # Description-based index: {description: [drug_id, ...]}
        self.drug_index = JSONStorage.load(index_file, {})

        # ID registry (list of dicts or dict keyed by ID).
        self.id_registry = JSONStorage.load(registry_file, [])

        # HashTable: drug ID -> description (both files merged).
        self.products = self._build_products()

        # Active-ingredient index, built on first use.
        self.ingredient_index = IngredientIndex()

    def _build_products(self) -> HashTable:
        """
        Build a HashTable mapping drug IDs to descriptions.

        Registry descriptions are preferred; IDs that appear only in
        drug_index.json are added with their index description.

        Supports two possible registry formats:
            1. [{"id": "218001", "product_description": "..."}]
            2. {"218001": {...} or "description"}
        """

        products = HashTable()

        if isinstance(self.id_registry, list):      # format 1
            for item in self.id_registry:
                if isinstance(item, dict) and item.get("id"):
                    products.put(
                        str(item["id"]), item.get("product_description", "")
                    )

        elif isinstance(self.id_registry, dict):    # format 2
            for drug_id, item in self.id_registry.items():
                if isinstance(item, dict):
                    description = item.get("product_description", "")
                else:
                    description = str(item)
                products.put(str(drug_id), description)

        for description, drug_ids in self.drug_index.items():   # add index-only IDs
            if isinstance(drug_ids, str):           # single ID -> list
                drug_ids = [drug_ids]
            for drug_id in drug_ids:
                drug_id = str(drug_id)
                if not products.contains(drug_id):  # registry wins
                    products.put(drug_id, description)

        return products

    def find_by_id(self, drug_id: str) -> Optional[dict[str, str]]:
        """Exact product ID lookup. O(1) average."""
        drug_id = drug_id.strip()
        description = self.products.get(drug_id)
        if description is None:                     # unknown ID
            return None
        return {"id": drug_id, "description": description}

    def get_drug(self, drug_id: str) -> dict[str, Any]:
        """
        Retrieve one complete drug record directly from GitHub.

        Only the selected drug's JSON file is requested; nothing
        is downloaded into the local project folder.
        """

        # Prevent invalid IDs from being used in a URL.
        drug_id = str(drug_id).strip()
        if not drug_id.isdigit():
            raise ValueError("Invalid drug ID.")

        record_url = f"{GITHUB_RECORDS_URL}/{drug_id}.json"

        try:
            with urlopen(record_url, timeout=30) as response:
                record_text = response.read().decode("utf-8")

        except HTTPError as error:
            if error.code == 404:                   # no such record
                raise FileNotFoundError(
                    f"Drug record {drug_id}.json was not found on GitHub."
                ) from error
            raise RuntimeError(
                f"GitHub returned HTTP status {error.code}."
            ) from error

        except URLError as error:                   # no connection
            raise ConnectionError(
                f"Could not connect to GitHub: {error.reason}"
            ) from error

        try:
            record = json.loads(record_text)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"The GitHub record for drug {drug_id} contains invalid JSON."
            ) from error

        if not isinstance(record, dict):
            raise ValueError("Invalid drug record format.")

        # Confirm that the record ID matches the requested filename.
        if str(record.get("id", "")) != drug_id:
            raise ValueError("Drug ID does not match the requested record.")

        return record


# ============================================================
# 7. IGNORE MANAGER
# ============================================================

class IgnoreManager:
    """
    Manages ignored drug safety sections.

    Two ignore scopes are supported:
        GLOBAL:  applies to every patient.
        PATIENT: applies only to one patient.

    Ignored sections are skipped in future reviews.
    Every ignore decision requires a documented reason.

    File format:
    {
        "global":   {"218001:pregnancy": {...}},
        "patients": {"P001": {"218001:lactation": {...}}}
    }
    """

    def __init__(self, storage_file: Path) -> None:

        self.storage_file = storage_file

        self.data = JSONStorage.load(
            storage_file,
            {"global": {}, "patients": {}}          # default when no file exists
        )

        # Ensure both dictionaries exist.
        self.data.setdefault("global", {})
        self.data.setdefault("patients", {})

    def get_ignore(
        self,
        patient_id: str,
        drug_id: str,
        section: str
    ) -> Optional[dict]:
        """
        Check whether a drug section was previously ignored.
        Global ignores are checked first.

        Returns:
            None if not ignored, otherwise the stored entry
            plus a 'scope' description.
        """

        # Unique key identifying the drug and safety section,
        # e.g. "218001:pregnancy".
        key = f"{drug_id}:{section}"

        global_entry = self.data["global"].get(key)   # ignored for everyone?
        if global_entry:
            return {"scope": "all patients", **global_entry}

        patient_entry = self.data["patients"].get(patient_id, {}).get(key)   # this patient?
        if patient_entry:
            return {"scope": f"patient {patient_id}", **patient_entry}

        return None

    def add_ignore(
        self,
        patient_id: str,
        drug_id: str,
        section: str,
        scope: str,
        reason: str
    ) -> None:
        """
        Save an ignore decision immediately.

        scope: 'patient' or 'all'.
        reason: mandatory explanation.
        """

        if not reason.strip():
            raise ValueError("An ignore reason is mandatory.")

        key = f"{drug_id}:{section}"

        entry = {
            "drug_id": drug_id,
            "section": section,
            "reason": reason.strip(),
            "created_at": datetime.now(timezone.utc).isoformat()
        }

        if scope == "all":
            self.data["global"][key] = entry

        elif scope == "patient":
            self.data["patients"].setdefault(patient_id, {})[key] = entry

        else:
            raise ValueError("Invalid ignore scope.")

        JSONStorage.save(self.storage_file, self.data)   # persist immediately


# ============================================================
# 7b. COMMENT MANAGER
# ============================================================

class CommentManager:
    """
    Stores comments written when a section is accepted with 'Continue'.

    Unlike an ignore, the section is NOT skipped: it keeps being
    shown in future reviews, together with every comment saved
    for it (for the same patient, drug and section).

    File format:
    {
        "P001": {
            "218001:pregnancy": [
                {"comment": "...", "created_at": "..."}
            ]
        }
    }
    """

    def __init__(self, storage_file: Path) -> None:
        self.storage_file = storage_file
        self.data = JSONStorage.load(storage_file, {})

    def get_comments(
        self,
        patient_id: str,
        drug_id: str,
        section: str
    ) -> list[dict]:
        """Return all saved comments (oldest first), or an empty list."""
        key = f"{drug_id}:{section}"
        return self.data.get(patient_id, {}).get(key, [])

    def add_comment(
        self,
        patient_id: str,
        drug_id: str,
        section: str,
        comment: str
    ) -> None:
        """Append one comment and save immediately. Empty text is ignored."""
        comment = comment.strip()
        if not comment:
            return

        key = f"{drug_id}:{section}"

        self.data.setdefault(patient_id, {}).setdefault(key, []).append({
            "comment": comment,
            "created_at": datetime.now(timezone.utc).isoformat()
        })

        JSONStorage.save(self.storage_file, self.data)


# ============================================================
# 8. REVIEW HISTORY
# ============================================================

class ReviewHistory:
    """
    Maintains a chronological history of review activities.

    Each entry records: timestamp, patient snapshot, drug ID,
    safety section, decision, and reason/comment when applicable.

    History is preserved between application sessions.
    """

    def __init__(self, storage_file: Path) -> None:
        self.storage_file = storage_file
        self.history = JSONStorage.load(storage_file, [])   # chronological list

    def record(
        self,
        patient: Patient,
        drug_id: str,
        section: str,
        decision: str,
        reason: str = ""
    ) -> None:
        """
        Record one review event and save immediately.

        The complete patient snapshot is stored to preserve
        the information available at the time of review.
        """

        self.history.append({                       # O(1) amortized append
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "patient_id": patient.patient_id,
            "patient": asdict(patient),
            "drug_id": drug_id,
            "section": section,
            "decision": decision,
            "reason": reason
        })

        JSONStorage.save(self.storage_file, self.history)


# ============================================================
# 8b. PRESCRIPTION MANAGER
# ============================================================

class PrescriptionManager:
    """
    Builds one prescription per application session.

    Only drugs whose safety review was completed (not abandoned
    via 'Return to drug search') are added. Drugs can later be
    removed by the drug-drug interaction check.

    The file is saved after every change, so an interrupted
    session keeps what was already added. If no drug passes,
    nothing is written.

    File format (list of prescriptions):
    [
        {
            "prescription_id": "RX-20261206T101500123456Z-P001",
            "patient_id": "P001",
            "date": "2026-12-06",
            "created_at": "2026-12-06T10:15:00+00:00",
            "drugs": [
                {
                    "id": "218001",
                    "description": "gabapentin ...",
                    "active_ingredients": ["GABAPENTIN"],
                    "administration": {
                        "units_per_dose": 1,
                        "times_per_day": 3,
                        "comments": "after meals"
                    }
                }
            ]
        }
    ]
    """

    def __init__(self, storage_file: Path, patient: Patient) -> None:
        self.storage_file = storage_file

        # Load earlier prescriptions so they are kept.
        self.prescriptions = JSONStorage.load(storage_file, [])

        now = datetime.now(timezone.utc)

        self.current = {                            # this session's prescription
            "prescription_id": (
                f"RX-{now:%Y%m%dT%H%M%S%fZ}-{patient.patient_id}"   # unique ID
            ),
            "patient_id": patient.patient_id,
            "date": date.today().isoformat(),
            "created_at": now.isoformat(),
            "drugs": []
        }

        # The prescription is added to the file only with its first drug.
        self._in_file = False

    @property
    def prescription_id(self) -> str:
        return self.current["prescription_id"]

    @property
    def drugs(self) -> list[dict]:
        """The drugs on this session's prescription."""
        return self.current["drugs"]

    def past_drugs(self, patient_id: str) -> list[dict]:
        """
        Unique drug products from this patient's earlier prescriptions,
        most recently prescribed first.

        The file is in chronological order, so scanning it backwards
        and skipping IDs already seen (HashSet, O(1) average) gives
        each product once, at its most recent prescription date.
        O(total drugs in the file).
        """
        seen = HashSet()                            # product IDs already listed
        result = []

        for prescription in reversed(self.prescriptions):   # newest first
            if prescription is self.current:        # skip this session's prescription
                continue
            if str(prescription.get("patient_id", "")) != patient_id:
                continue                            # another patient

            for drug in prescription.get("drugs", []):
                drug_id = str(drug.get("id", ""))
                if drug_id and seen.add(drug_id):   # first (most recent) occurrence
                    result.append({
                        "id": drug_id,
                        "description": drug.get("description", ""),
                        "last_prescribed": prescription.get("date", "")
                    })

        return result

    def add_drug(
        self,
        drug_id: str,
        description: str,
        active_ingredients: list[str]
    ) -> bool:
        """
        Add a drug that passed review and save immediately.

        Returns False if the drug is already on this prescription.
        """
        drug_id = str(drug_id)

        if any(d["id"] == drug_id for d in self.current["drugs"]):   # duplicate?
            return False

        self.current["drugs"].append({
            "id": drug_id,
            "description": description,
            "active_ingredients": list(active_ingredients)
        })

        if not self._in_file:
            # Same dict object, so later additions update it in place.
            self.prescriptions.append(self.current)
            self._in_file = True

        JSONStorage.save(self.storage_file, self.prescriptions)
        return True

    def remove_drugs(self, drug_ids: HashSet) -> list[dict]:
        """
        Remove the drugs whose IDs are in drug_ids and save.
        If the prescription becomes empty it is removed from the file.

        Returns the removed drug entries.
        """
        kept, removed = [], []

        for drug in self.current["drugs"]:
            (removed if drug_ids.contains(drug["id"]) else kept).append(drug)   # O(1) check

        if not removed:
            return []

        self.current["drugs"] = kept

        if not kept and self._in_file:              # prescription now empty
            self.prescriptions = [
                p for p in self.prescriptions if p is not self.current
            ]
            self._in_file = False

        JSONStorage.save(self.storage_file, self.prescriptions)
        return removed

    def set_administration(self, drug_id: str, administration: dict) -> None:
        """Store administration instructions for one drug and save."""
        for drug in self.current["drugs"]:
            if drug["id"] == str(drug_id):
                drug["administration"] = administration
                break
        else:                                       # loop ended without break
            raise ValueError(f"Drug {drug_id} is not on the prescription.")

        if self._in_file:
            JSONStorage.save(self.storage_file, self.prescriptions)

    def display_summary(self) -> None:
        """Print the current session's prescription."""
        print("\n" + "=" * 70)
        print("PRESCRIPTION")
        print("=" * 70)

        if not self.current["drugs"]:
            print("No drugs on the prescription. No prescription saved.")
            print("=" * 70)
            return

        print(f"Prescription ID : {self.current['prescription_id']}")
        print(f"Patient ID      : {self.current['patient_id']}")
        print(f"Date            : {self.current['date']}")
        print("\nDrugs:")

        for number, drug in enumerate(self.current["drugs"], start=1):
            print(f"{number}. ID: {drug['id']}\n   {drug['description']}")

            ingredients = drug.get("active_ingredients")
            if ingredients:
                print(f"   Active ingredients: {', '.join(ingredients)}")

            administration = drug.get("administration")
            if administration:
                print(f"   Administration    : "
                      f"{DrugInstructions.format(administration)}")
                if administration.get("comments"):
                    print(f"   Comments          : "
                          f"{administration['comments']}")

        print(f"\nSaved to: {self.storage_file}")
        print("=" * 70)


# ============================================================
# 8c. DRUG INSTRUCTIONS (administration data)
# ============================================================

class DrugInstructions:
    """
    Collects administration instructions for one drug product
    (design document stage 23): units per dose, times per day
    and free-text comments.
    """

    @staticmethod
    def ask_units_per_dose() -> float:
        """Positive number (decimals allowed, e.g. 0.5 tablet)."""
        while True:
            text = input("Number of units per dose (e.g. 1, 2, 0.5): ").strip()

            try:
                units = float(text)                 # accepts decimals
            except ValueError:
                print("Please enter a number.")
                continue

            if not 0 < units <= MAX_UNITS_PER_DOSE:
                print(f"Please enter a value above 0 and up to "
                      f"{MAX_UNITS_PER_DOSE}.")
                continue

            # Store whole numbers as int (1 instead of 1.0).
            return int(units) if units.is_integer() else units

    @staticmethod
    def ask_times_per_day() -> int:
        """Whole number between 1 and MAX_TIMES_PER_DAY."""
        while True:
            text = input("How many times a day: ").strip()

            if not text.isdigit() or not 1 <= int(text) <= MAX_TIMES_PER_DAY:
                print(f"Please enter a whole number from 1 to "
                      f"{MAX_TIMES_PER_DAY}.")
                continue

            return int(text)

    @staticmethod
    def collect(drug: dict) -> dict:
        """Ask for all administration data of one drug."""
        print(f"\nID: {drug['id']}\n   {drug['description']}")

        return {
            "units_per_dose": DrugInstructions.ask_units_per_dose(),
            "times_per_day": DrugInstructions.ask_times_per_day(),
            "comments": input(
                "Comments (optional, press Enter to skip): "
            ).strip()
        }

    @staticmethod
    def format(administration: dict) -> str:
        """e.g. '1 unit(s) per dose, 3 time(s) a day'."""
        return (
            f"{administration.get('units_per_dose', '?')} unit(s) per dose, "
            f"{administration.get('times_per_day', '?')} time(s) a day"
        )


# ============================================================
# 9. DRUG SAFETY REVIEWER
# ============================================================

class DrugSafetyReviewer:
    """
    Manages the sequential safety review of one drug.

    Responsibilities:
        1. Display product description.
        2. Identify relevant safety sections.
        3. Skip empty sections.
        4. Skip previously ignored sections.
        5. Display populated sections with previous comments.
        6. Collect user decisions.
        7. Record review outcomes.

    General sections are always considered.
    Special-population sections are conditional on patient data.
    """

    # General safety sections in the required review sequence:
    # (JSON field name, display title).
    GENERAL_SECTIONS = [
        ("boxed_warning", "BOXED WARNING"),
        ("contraindications", "CONTRAINDICATIONS"),
        ("warnings_precautions", "WARNINGS AND PRECAUTIONS"),
        ("drug_interactions", "DRUG INTERACTIONS"),
    ]

    # Special-population sections, added only when relevant
    # to the patient (see Patient.relevant_sections).
    SPECIAL_SECTIONS = [
        ("pregnancy", "PREGNANCY"),
        ("lactation", "LACTATION"),
        ("pediatric_use", "PEDIATRIC USE"),
        ("geriatric_use", "GERIATRIC USE"),
        ("renal_impairment", "RENAL IMPAIRMENT"),
        ("hepatic_impairment", "HEPATIC IMPAIRMENT"),
    ]

    def __init__(
        self,
        patient: Patient,
        ignore_manager: IgnoreManager,
        history: ReviewHistory,
        comment_manager: CommentManager
    ) -> None:
        """
        The reviewer receives existing objects rather than creating
        its own, which keeps responsibilities separate and testable.
        """

        self.patient = patient
        self.ignore_manager = ignore_manager
        self.history = history
        self.comment_manager = comment_manager

    @staticmethod
    def display_section(title: str, content: Any) -> None:
        """Display a safety section exactly as stored in the JSON."""
        print("\n" + "=" * 70)
        print(title)
        print("=" * 70)
        print(content)
        print("=" * 70)

    def review_section(
        self,
        drug_id: str,
        record: dict,
        section: str,
        title: str
    ) -> str:
        """
        Review one safety section.

        Returns:
            'continue': proceed to the next safety section.
            'search':   return to the drug search.
        """

        # ----------------------------------------------------
        # STEP 1: RETRIEVE SECTION CONTENT
        # ----------------------------------------------------

        content = record.get(section)

        # Skip fields that are missing, empty, or not strings.
        if not isinstance(content, str) or not content.strip():
            return "continue"

        # ----------------------------------------------------
        # STEP 2: CHECK PREVIOUS IGNORE DECISIONS
        # ----------------------------------------------------

        ignored = self.ignore_manager.get_ignore(
            self.patient.patient_id, drug_id, section
        )

        if ignored:
            print(f"\n[{title} PREVIOUSLY IGNORED: {ignored['scope']}]")
            print(f"Reason: {ignored['reason']}")

            # Record that the previous ignore was applied in this session.
            self.history.record(
                self.patient, drug_id, section,
                "previously_ignored", ignored["reason"]
            )

            return "continue"

        # ----------------------------------------------------
        # STEP 3: DISPLAY SECTION AND PREVIOUS COMMENTS
        # ----------------------------------------------------

        self.display_section(title, content)

        comments = self.comment_manager.get_comments(
            self.patient.patient_id, drug_id, section
        )

        if comments:
            print("\nPREVIOUS COMMENTS:")
            for entry in comments:
                print(f" - [{entry['created_at'][:10]}] {entry['comment']}")   # date only

        # ----------------------------------------------------
        # STEP 4: COLLECT USER DECISION
        # ----------------------------------------------------

        while True:

            print("\nChoose an action:")
            print("1. Continue (keep showing this section in future reviews)")
            print("2. Return to drug search")
            print("3. Ignore for this patient")
            print("4. Ignore for all patients")

            choice = input("Your choice: ").strip()

            # ------------------------------------------------
            # OPTION 1: CONTINUE WITH OPTIONAL COMMENT
            # The section is not ignored; it and its comments
            # will be shown again next time.
            # ------------------------------------------------

            if choice == "1":

                comment = input(
                    "Comment (optional, press Enter to skip): "
                ).strip()

                if comment:
                    self.comment_manager.add_comment(
                        self.patient.patient_id, drug_id, section, comment
                    )
                    print("\nComment saved.")

                self.history.record(
                    self.patient, drug_id, section, "continued", comment
                )

                return "continue"

            # ------------------------------------------------
            # OPTION 2: RETURN TO DRUG SEARCH
            # The drug does NOT pass the review.
            # ------------------------------------------------

            elif choice == "2":

                self.history.record(
                    self.patient, drug_id, section, "returned_to_search"
                )

                return "search"

            # ------------------------------------------------
            # OPTION 3: IGNORE FOR THIS PATIENT
            # OPTION 4: IGNORE FOR ALL PATIENTS
            # ------------------------------------------------

            elif choice in ("3", "4"):

                reason = input(
                    "Please document the reason for ignoring: "
                ).strip()

                if not reason:
                    print("A reason is mandatory.")
                    continue

                scope = "patient" if choice == "3" else "all"

                self.ignore_manager.add_ignore(
                    patient_id=self.patient.patient_id,
                    drug_id=drug_id,
                    section=section,
                    scope=scope,
                    reason=reason
                )

                self.history.record(
                    self.patient, drug_id, section,
                    f"ignored_{scope}", reason
                )

                print("\nIgnore decision saved.")

                return "continue"

            # ------------------------------------------------
            # INVALID INPUT
            # ------------------------------------------------

            else:
                print("Invalid choice. Please select 1, 2, 3, or 4.")

    def review_drug(self, record: dict) -> bool:
        """
        Review the complete drug record.

        Returns:
            True:  all scheduled sections were processed (drug passed).
            False: user returned to drug search (drug did not pass).
        """

        drug_id = str(record["id"])

        # ----------------------------------------------------
        # STEP 1: DISPLAY PRODUCT DESCRIPTION
        # ----------------------------------------------------

        print("\n" + "#" * 70)
        print("PRODUCT DESCRIPTION")
        print("#" * 70)
        print(record.get("product_description", "Not available"))

        # ----------------------------------------------------
        # STEP 2: DETERMINE RELEVANT SECTIONS
        # ----------------------------------------------------

        sections = list(self.GENERAL_SECTIONS)      # always reviewed

        relevance = self.patient.relevant_sections()

        for field, title in self.SPECIAL_SECTIONS:
            if relevance.get(field, False):         # only if relevant to the patient
                sections.append((field, title))

        print("\nSections scheduled for review:\n")
        for _, title in sections:
            print(f" - {title}")

        # ----------------------------------------------------
        # STEP 3: REVIEW SECTIONS IN SEQUENCE
        # ----------------------------------------------------

        for section, title in sections:

            result = self.review_section(
                drug_id=drug_id,
                record=record,
                section=section,
                title=title
            )

            # Stop this drug's review if the user returns to search.
            if result == "search":
                return False

        # ----------------------------------------------------
        # STEP 4: REVIEW COMPLETED
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print("DRUG REVIEW COMPLETED")
        print("=" * 70)

        return True


# ============================================================
# 10. MAIN APPLICATION
# ============================================================

class DrugSafetyChecker:
    """
    Main application controller.

    Coordinates all other components and delegates file
    operations, patient handling, searching, ignore/comment
    storage, section review, prescriptions, the drug-drug
    interaction check and administration data to their classes.
    """

    def __init__(self) -> None:
        """
        Initialize all application components.
        The patient is selected once at the start of the session.
        """

        # Drug database access.
        self.repository = DrugRepository(DRUG_INDEX_FILE, ID_REGISTRY_FILE)

        # Patient selection / creation.
        self.patient_store = PatientStore(PATIENTS_FILE)
        self.patient = PatientManager.select_patient(self.patient_store)

        if not isinstance(self.patient, Patient):
            raise ValueError("Patient information was not collected correctly.")

        # Persistent decision stores.
        self.ignore_manager = IgnoreManager(IGNORED_FILE)
        self.comment_manager = CommentManager(COMMENTS_FILE)
        self.history = ReviewHistory(HISTORY_FILE)

        # Section-by-section reviewer.
        self.reviewer = DrugSafetyReviewer(
            self.patient,
            self.ignore_manager,
            self.history,
            self.comment_manager
        )

        # This session's prescription.
        self.prescription = PrescriptionManager(
            PRESCRIPTIONS_FILE, self.patient
        )

        # Drug-drug interaction check (index loaded only when used).
        self.ddi_checker = DDIChecker(
            DDIDatabase(DDI_INDEX_FILE, GITHUB_DDI_URL),
            DDI_REPORTS_DIR
        )

    # ---------------- input helpers ----------------

    @staticmethod
    def _ask_selection(count: int, empty_means_all: bool = False) -> list[int]:
        """
        Ask for item numbers (comma-separated) or 'all'. Enter means
        none (default) or all (empty_means_all=True).
        Returns 0-based indices in the order entered, without duplicates.
        """
        empty_text = "all" if empty_means_all else "none"

        while True:
            text = input(
                "\nEnter the numbers to include, separated by commas, "
                f"'all' for all, or press Enter for {empty_text}: "
            ).strip().lower()

            if not text:                            # Enter
                return list(range(count)) if empty_means_all else []

            if text == "all":
                return list(range(count))

            chosen = []
            seen = HashSet()                        # ignore repeated numbers
            valid = True

            for part in text.split(","):
                part = part.strip()
                if not part:
                    continue
                if not part.isdigit() or not 1 <= int(part) <= count:
                    print(f"Invalid number: {part}")
                    valid = False
                    break
                index = int(part) - 1               # 1-based -> 0-based
                if seen.add(index):
                    chosen.append(index)

            if valid:
                return chosen

    @staticmethod
    def _ask_add_more_or_finish() -> bool:
        """Returns True to return to the drug search, False to finish."""
        while True:
            print("\nWhat would you like to do next?")
            print("1. Add more drug products (return to drug search)")
            print("2. Finish drug selection")

            choice = input("Your choice: ").strip()

            if choice == "1":
                return True
            if choice == "2":
                return False

            print("Invalid choice. Please select 1 or 2.")

    @staticmethod
    def _ask_strength() -> Optional[StrengthQuery]:
        """Strength filter, or None for any strength."""
        while True:
            text = input(
                "Strength (e.g. 500, 500 mg, 12.5 mg; "
                "press Enter for any strength): "
            ).strip()

            if not text:                            # any strength
                return None

            try:
                return StrengthQuery.parse(text)
            except ValueError:
                print("Invalid strength. Examples: 500, 500 mg, 0.25 g")

    # ---------------- adding drugs ----------------

    def _add_to_prescription(self, drug_id: str, record: dict, fallback: str) -> None:
        """Add a drug that passed review, with its active ingredients."""

        description = record.get("product_description") or fallback
        ingredients = extract_active_ingredients(record)   # stage 1 of the DDI flow

        if self.prescription.add_drug(drug_id, description, ingredients):
            self.history.record(
                self.patient, drug_id, "all", "added_to_prescription"
            )
            print("\nDrug added to the prescription.")
        else:
            print("\nThis drug is already on the prescription.")

    def _review_and_add(self, drug_id: str, fallback_description: str) -> bool:
        """
        Retrieve a drug record, run the safety review, and add the
        drug to the prescription if it passed.

        Returns True if the drug passed the review.
        """
        try:
            record = self.repository.get_drug(drug_id)   # download from GitHub

        except (
            FileNotFoundError,
            ConnectionError,
            RuntimeError,
            ValueError
        ) as error:
            print(f"Could not load drug record: {error}")
            return False

        if not self.reviewer.review_drug(record):   # user returned to search
            print("\nThe drug was NOT added to the prescription.")
            return False

        self._add_to_prescription(drug_id, record, fallback_description)
        return True

    # ---------------- search modes ----------------

    def _search_by_id(self) -> None:
        """Exact product ID lookup; a found product goes straight to review."""
        drug_id = input("\nProduct ID: ").strip()

        if not drug_id:
            return

        product = self.repository.find_by_id(drug_id)   # O(1)

        if product is None:
            print(f"\nNo product with ID {drug_id}.")
            return

        print(f"\nFound: ID {product['id']}\n   {product['description']}")
        self._review_and_add(product["id"], product["description"])

    def _search_by_ingredient(self) -> list[dict[str, str]]:
        """Search by active ingredient, single/any, and strength."""
        index = self.repository.ingredient_index

        if not index.built:                         # first ingredient search
            print("\nBuilding the active-ingredient index (first use only)...")
            seconds = index.build(self.repository.products.items())
            print(f"Indexed {index.name_count} ingredients in "
                  f"{index.product_count} products ({seconds:.2f} s).")

        query = input("\nActive ingredient (full or partial name): ").strip()

        if not query:
            return []

        names = index.find_names(query)             # binary-search prefix match

        if not names:
            print(f"\nNo active ingredient matches '{query}'.")
            return []

        if len(names) > 1:                          # several ingredient names match
            if len(names) > MAX_RESULTS_SHOWN:
                print(f"\n{len(names)} ingredient names match '{query}'. "
                      "Please type more of the name.")
                return []

            print(f"\nIngredient names matching '{query}':")
            for number, name in enumerate(names, start=1):
                print(f"{number}. {name.upper()}")

            selection = self._ask_selection(len(names), empty_means_all=True)
            names = [names[i] for i in selection]

            if not names:
                return []

        single_only = PatientManager.ask_yes_no(
            "Only products where this is the ONLY active ingredient?"
        )

        strength = self._ask_strength()             # None = any

        print(
            f"\nSearching: {', '.join(n.upper() for n in names)} | "
            f"{'single-ingredient only' if single_only else 'single or combination'} | "
            f"strength: {strength.text if strength else 'any'}"
        )

        return index.search(names, strength, single_only)

    def _choose_and_review(self, results: list[dict[str, str]]) -> None:
        """Show search results; review (and add) the chosen product."""

        if not results:
            print("\nNo matching drugs found.")
            return

        shown = results[:MAX_RESULTS_SHOWN]         # limit the list

        print(f"\nFound {len(results)} matching record(s):\n")

        for index, drug in enumerate(shown, start=1):
            print(f"{index}. ID: {drug['id']}\n   {drug['description']}\n")

        if len(results) > MAX_RESULTS_SHOWN:
            print(
                f"Showing first {MAX_RESULTS_SHOWN} results. "
                "Refine your search."
            )

        print("0. Return to search")

        while True:

            choice = input("\nSelect a drug to review: ").strip()

            if choice == "0":
                return

            try:
                selected = int(choice)
                if not 1 <= selected <= len(shown):
                    raise ValueError
            except ValueError:
                print("Please select a valid result number.")
                continue

            self._review_and_add(
                shown[selected - 1]["id"],
                shown[selected - 1]["description"]
            )
            return

    # ---------------- workflow steps ----------------

    def offer_past_drugs(self) -> None:
        """
        List the drug products from the patient's earlier prescriptions
        and let the user include any or all of them. Every chosen
        product goes through the full safety review.
        """
        past = self.prescription.past_drugs(self.patient.patient_id)

        if not past:                                # new patient / no history
            return

        print("\n" + "=" * 70)
        print("PREVIOUSLY PRESCRIBED DRUG PRODUCTS")
        print("=" * 70)

        for number, drug in enumerate(past, start=1):
            print(f"{number}. ID: {drug['id']} "
                  f"(last prescribed {drug['last_prescribed'] or 'unknown'})")
            print(f"   {drug['description']}")

        selection = self._ask_selection(len(past))

        if not selection:
            print("\nNo previously prescribed products selected.")
            return

        for position, index in enumerate(selection, start=1):
            drug = past[index]

            print("\n" + "-" * 70)
            print(f"PREVIOUSLY PRESCRIBED PRODUCT {position} of "
                  f"{len(selection)}: ID {drug['id']}")
            print("-" * 70)

            self.history.record(
                self.patient, drug["id"], "all", "past_drug_selected"
            )

            self._review_and_add(drug["id"], drug["description"])   # full safety review

    def search_drugs(self) -> None:
        """
        Drug search loop. Returns when the user finishes the drug
        selection (option 0 or 'done').
        """

        while True:

            print("\n" + "=" * 70)
            print("DRUG SAFETY CHECKER - DRUG SEARCH")
            print("=" * 70)

            if self.prescription.drugs:
                print(f"Drug products on the prescription: "
                      f"{len(self.prescription.drugs)}")

            print("\nSearch by:")
            print("1. Product ID")
            print("2. Active ingredient and strength")
            print("0. Done - finish drug selection")

            choice = input("Your choice: ").strip().lower()

            if choice == "0" or choice in FINISH_WORDS:
                break

            if choice == "1":
                self._search_by_id()
            elif choice == "2":
                self._choose_and_review(self._search_by_ingredient())
            else:
                print("Invalid choice. Please select 0, 1 or 2.")

    def run_ddi_check(self) -> bool:
        """
        Offer the drug-drug interaction check when the prescription has
        at least DDI_MIN_PRODUCTS drug products, and remove the products
        whose active ingredients the user excludes.

        Returns True if the check was run.
        """

        drugs = self.prescription.drugs

        if len(drugs) < DDI_MIN_PRODUCTS:           # not enough products
            return False

        if not PatientManager.ask_yes_no(
            f"\nThe prescription has {len(drugs)} drug products. "
            "Run the drug-drug interaction (DDI) check?"
        ):
            self.history.record(self.patient, "all", "ddi", "ddi_check_skipped")
            return False

        removed_ids, excluded = self.ddi_checker.run(
            drugs, self.patient.patient_id, self.prescription.prescription_id
        )

        self.history.record(self.patient, "all", "ddi", "ddi_check_completed")

        if not removed_ids:
            print("\nNo drug products were excluded.")
            return True

        removed = self.prescription.remove_drugs(HashSet(removed_ids))
        reason = "Excluded active ingredient(s): " + ", ".join(excluded)

        for drug in removed:
            self.history.record(
                self.patient, drug["id"], "ddi", "excluded_by_ddi", reason
            )
            print(f"Removed: {drug['id']} - {drug['description']}")

        return True

    def select_drugs(self) -> None:
        """
        Drug selection loop: search and review drugs; when the user
        finishes, offer the DDI check. After a DDI check the user may
        return to the search (e.g. to replace excluded products) or
        finish the selection.
        """
        while True:
            self.search_drugs()

            if not self.run_ddi_check():            # check not run: finish
                break

            if self._ask_add_more_or_finish():      # back to search
                self.history.record(
                    self.patient, "all", "selection", "returned_to_search"
                )
                continue

            break                                   # finish

        self.history.record(self.patient, "all", "selection", "selection_finished")

    def collect_administration(self) -> None:
        """Ask for administration data for every drug on the prescription."""
        drugs = self.prescription.drugs

        if not drugs:
            return

        print("\n" + "=" * 70)
        print("ADMINISTRATION INSTRUCTIONS")
        print("=" * 70)

        for drug in drugs:
            administration = DrugInstructions.collect(drug)
            self.prescription.set_administration(drug["id"], administration)

            details = DrugInstructions.format(administration)
            if administration["comments"]:
                details += f"; {administration['comments']}"

            self.history.record(
                self.patient, drug["id"], "administration",
                "administration_set", details
            )

    def run(self) -> None:
        """Application entry point."""

        print("\nWELCOME TO THE DRUG SAFETY CHECKER")

        self.offer_past_drugs()                     # step 2

        self.select_drugs()                         # steps 3-12

        self.collect_administration()               # step 13

        self.prescription.display_summary()

        print("\nSession finished.")
        print("Review history has been saved.")


# ============================================================
# 11. APPLICATION ENTRY POINT
# ============================================================

# Start the application only when this file is executed directly,
# not when it is imported by another module.

if __name__ == "__main__":

    try:
        application = DrugSafetyChecker()           # selects the patient
        application.run()                           # runs the session

    except FileNotFoundError as error:
        print(f"\nRequired file or directory missing: {error}")

    except json.JSONDecodeError as error:
        print(f"\nInvalid JSON file: {error}")

    except KeyboardInterrupt:                       # Ctrl+C
        print("\n\nApplication interrupted by user.")