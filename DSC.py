"""
============================================================
DRUG SAFETY CHECKER
============================================================

Application for reviewing drug safety
information using an existing JSON drug database.


WORKFLOW
--------

1. Select a saved patient or enter a new patient.
2. Search for a drug by description or drug ID.
3. Select a drug from the search results.
4. Retrieve the corresponding drug record (from GitHub).
5. Display the product description.
6. Review general safety sections in sequence:
       - Boxed warning
       - Contraindications
       - Warnings and precautions
       - Drug interactions
7. Review special-population sections when relevant:
       - Pregnancy
       - Lactation
       - Pediatric use
       - Geriatric use
       - Renal impairment
       - Hepatic impairment
8. For each populated section, choose:
       - Continue (optional comment; the section keeps
         being shown in future reviews, with its comments)
       - Return to drug search
       - Ignore for this patient
       - Ignore for all patients
9. Record ignore reasons, comments and review history.
10. Add drugs that passed the review to a prescription
    (review_data/prescriptions.json).


GENERATED FILES (review_data/)
------------------------------

patients.json            Saved patients.
ignored_warnings.json    Ignore decisions (per patient / global).
section_comments.json    Comments written with 'Continue'.
review_history.json      Chronological log of every decision.
prescriptions.json       One prescription per session: patient ID,
                         date, IDs and descriptions of passed drugs.
"""


# ============================================================
# 1. IMPORTS
# ============================================================

import json

from dataclasses import dataclass, asdict

from datetime import datetime, timezone, date

from pathlib import Path

from typing import Any, Optional

from urllib.request import urlopen

from urllib.error import HTTPError, URLError


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Resolve the directory containing this Python script.
# All database paths are relative to this directory.
BASE_DIR = Path(__file__).resolve().parent

# Existing drug database files.
DRUG_INDEX_FILE = BASE_DIR / "drug_index.json"

ID_REGISTRY_FILE = BASE_DIR / "id_registry.json"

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
PEDIATRIC_AGE_LIMIT = 18

GERIATRIC_AGE_LIMIT = 65

REPRODUCTIVE_MIN_AGE = 12

REPRODUCTIVE_MAX_AGE = 60

# Maximum number of search results displayed at once.
MAX_RESULTS_SHOWN = 50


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

        if not path.exists():
            return default

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def save(path: Path, data: Any) -> None:
        """
        Save Python data as JSON.

        A temporary file is written first to reduce the risk
        of leaving an incomplete JSON file if saving is interrupted.
        """

        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = path.with_suffix(path.suffix + ".tmp")

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)

        # Replace the previous file with the completed temporary file.
        temporary_path.replace(path)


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
        return date.fromisoformat(self.date_of_birth)

    @property
    def age(self) -> int:
        """Age in whole years, calculated from date of birth."""
        today = date.today()
        born = self.birth_date
        return (
            today.year - born.year
            - ((today.month, today.day) < (born.month, born.day))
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
        if self.can_edit_reproductive:
            return False

        changed = (
            self.pregnancy is not False or self.lactation is not False
        )
        self.pregnancy = False
        self.lactation = False
        return changed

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
    """Loads and saves patients in review_data/patients.json."""

    def __init__(self, storage_file: Path) -> None:
        self.storage_file = storage_file
        raw = JSONStorage.load(storage_file, {})
        self.patients: dict[str, Patient] = {}

        for patient_id, data in raw.items():
            try:
                self.patients[patient_id] = Patient(**data)
            except (TypeError, ValueError):
                print(f"Skipping unreadable patient record: {patient_id}")

    def exists(self, patient_id: str) -> bool:
        return patient_id in self.patients

    def save(self, patient: Patient) -> None:
        """Add or update one patient and write the file."""
        self.patients[patient.patient_id] = patient
        JSONStorage.save(
            self.storage_file,
            {pid: asdict(p) for pid, p in self.patients.items()}
        )

    def sorted_list(self) -> list[Patient]:
        return sorted(
            self.patients.values(),
            key=lambda p: p.patient_id.lower()
        )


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

        while True:
            answer = input(question + suffix + ": ").strip().lower()

            if answer == "" and has_current:
                return current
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
                born = datetime.strptime(text, "%Y-%m-%d").date()
            except ValueError:
                print("Invalid format. Example: 1985-03-27")
                continue

            if born > date.today():
                print("Date of birth cannot be in the future.")
                continue

            if date.today().year - born.year > 120:
                print("Please check the year; age would exceed 120.")
                continue

            return born.isoformat()

    # ---------------- selecting ----------------

    @staticmethod
    def select_patient(store: PatientStore) -> Patient:
        """
        Main entry: list saved patients, select one (or add a new one),
        show details, offer editing. Returns the chosen Patient.
        """
        while True:
            patients = store.sorted_list()

            print("\n" + "=" * 60)
            print("SAVED PATIENTS")
            print("=" * 60)

            if patients:
                for number, p in enumerate(patients, start=1):
                    print(
                        f"{number}. ID: {p.patient_id} | "
                        f"Sex: {p.sex} | Age: {p.age}"
                    )
            else:
                print("(no saved patients)")

            print("0. Add a new patient")

            choice = input("\nSelect a patient number: ").strip()

            if choice == "0":
                patient = PatientManager.create_new(store)
            else:
                try:
                    index = int(choice)
                    if not 1 <= index <= len(patients):
                        raise ValueError
                except ValueError:
                    print("Please enter a valid number.")
                    continue

                patient = patients[index - 1]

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
    def create_new(store: PatientStore) -> Patient:
        """Collect a new patient's data and save it."""
        print("\n" + "=" * 60)
        print("NEW PATIENT")
        print("=" * 60)

        while True:
            patient_id = input("Patient ID: ").strip()

            if not patient_id:
                print("Patient ID is required.")
            elif store.exists(patient_id):
                print("That ID already exists. Choose a different ID.")
            else:
                break

        sex = ""
        while not sex:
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
            patient.apply_age_rules()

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
        - Load the drug indexes.
        - Build an ID-to-description lookup.
        - Search by description or drug ID.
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

        # ID -> description lookup.
        self.registry_by_id = self._build_registry()

    def _build_registry(self) -> dict[str, str]:
        """
        Build a dictionary mapping drug IDs to descriptions.

        Supports two possible registry formats:
            1. [{"id": "218001", "product_description": "..."}]
            2. {"218001": {...} or "description"}
        """

        result = {}

        if isinstance(self.id_registry, list):
            for item in self.id_registry:
                if isinstance(item, dict) and item.get("id"):
                    result[str(item["id"])] = item.get(
                        "product_description", ""
                    )

        elif isinstance(self.id_registry, dict):
            for drug_id, item in self.id_registry.items():
                if isinstance(item, dict):
                    description = item.get("product_description", "")
                else:
                    description = str(item)
                result[str(drug_id)] = description

        return result

    def search(self, query: str) -> list[dict[str, str]]:
        """
        Search for drugs by description or drug ID
        (exact/partial ID match, partial description match).

        Searches both the ID registry and the drug index.
        Duplicate drug IDs are removed automatically.

        Returns:
            Sorted list of {"id": ..., "description": ...}.
        """

        query = query.strip().lower()

        if not query:
            return []

        results = {}

        # ---------------- search ID registry ----------------

        for drug_id, description in self.registry_by_id.items():
            if query in drug_id.lower() or query in description.lower():
                results[drug_id] = description

        # ---------------- search drug index ----------------

        for description, drug_ids in self.drug_index.items():
            if query in description.lower():

                # Normalize a single ID into a list.
                if isinstance(drug_ids, str):
                    drug_ids = [drug_ids]

                for drug_id in drug_ids:
                    drug_id = str(drug_id)

                    # Prefer the registry description when available.
                    results[drug_id] = self.registry_by_id.get(
                        drug_id, description
                    )

        return [
            {"id": drug_id, "description": description}
            for drug_id, description in sorted(results.items())
        ]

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
            if error.code == 404:
                raise FileNotFoundError(
                    f"Drug record {drug_id}.json was not found on GitHub."
                ) from error
            raise RuntimeError(
                f"GitHub returned HTTP status {error.code}."
            ) from error

        except URLError as error:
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
            {"global": {}, "patients": {}}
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

        global_entry = self.data["global"].get(key)
        if global_entry:
            return {"scope": "all patients", **global_entry}

        patient_entry = self.data["patients"].get(patient_id, {}).get(key)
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

        JSONStorage.save(self.storage_file, self.data)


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
        self.history = JSONStorage.load(storage_file, [])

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

        self.history.append({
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
    via 'Return to drug search') are added.

    The file is saved after every added drug, so an interrupted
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
                {"id": "218001", "description": "gabapentin ..."}
            ]
        }
    ]
    """

    def __init__(self, storage_file: Path, patient: Patient) -> None:
        self.storage_file = storage_file

        # Load earlier prescriptions so they are kept.
        self.prescriptions = JSONStorage.load(storage_file, [])

        now = datetime.now(timezone.utc)

        self.current = {
            "prescription_id": (
                f"RX-{now:%Y%m%dT%H%M%S%fZ}-{patient.patient_id}"
            ),
            "patient_id": patient.patient_id,
            "date": date.today().isoformat(),
            "created_at": now.isoformat(),
            "drugs": []
        }

        # The prescription is added to the file only with its first drug.
        self._in_file = False

    def add_drug(self, drug_id: str, description: str) -> bool:
        """
        Add a drug that passed review and save immediately.

        Returns False if the drug is already on this prescription.
        """
        drug_id = str(drug_id)

        if any(d["id"] == drug_id for d in self.current["drugs"]):
            return False

        self.current["drugs"].append({
            "id": drug_id,
            "description": description
        })

        if not self._in_file:
            # Same dict object, so later additions update it in place.
            self.prescriptions.append(self.current)
            self._in_file = True

        JSONStorage.save(self.storage_file, self.prescriptions)
        return True

    def display_summary(self) -> None:
        """Print the current session's prescription."""
        print("\n" + "=" * 70)
        print("PRESCRIPTION")
        print("=" * 70)

        if not self.current["drugs"]:
            print("No drugs passed the review. No prescription saved.")
            print("=" * 70)
            return

        print(f"Prescription ID : {self.current['prescription_id']}")
        print(f"Patient ID      : {self.current['patient_id']}")
        print(f"Date            : {self.current['date']}")
        print("\nDrugs:")

        for number, drug in enumerate(self.current["drugs"], start=1):
            print(f"{number}. ID: {drug['id']}\n   {drug['description']}")

        print(f"\nSaved to: {self.storage_file}")
        print("=" * 70)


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
                print(f" - [{entry['created_at'][:10]}] {entry['comment']}")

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

        sections = list(self.GENERAL_SECTIONS)

        relevance = self.patient.relevant_sections()

        for field, title in self.SPECIAL_SECTIONS:
            if relevance.get(field, False):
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
    storage, section review and prescriptions to their classes.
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

    def _add_to_prescription(self, drug_id: str, record: dict, fallback: str) -> None:
        """Add a drug that passed review to the prescription."""

        description = record.get("product_description") or fallback

        if self.prescription.add_drug(drug_id, description):
            self.history.record(
                self.patient, drug_id, "all", "added_to_prescription"
            )
            print("\nDrug added to the prescription.")
        else:
            print("\nThis drug is already on the prescription.")

    def search_drugs(self) -> None:
        """
        Main drug search loop.

        Multiple drugs can be searched and reviewed for the same
        patient without entering the patient again.
        """

        while True:

            print("\n" + "=" * 70)
            print("DRUG SAFETY CHECKER")
            print("=" * 70)

            query = input(
                "\nEnter drug description or drug ID "
                "(or 'exit' to finish): "
            ).strip()

            if query.lower() in ("exit", "quit"):
                break

            # ------------------------------------------------
            # SEARCH DRUG DATABASE
            # ------------------------------------------------

            results = self.repository.search(query)

            if not results:
                print("\nNo matching drugs found.")
                continue

            # ------------------------------------------------
            # DISPLAY SEARCH RESULTS
            # ------------------------------------------------

            shown = results[:MAX_RESULTS_SHOWN]

            print(f"\nFound {len(results)} matching record(s):\n")

            for index, drug in enumerate(shown, start=1):
                print(f"{index}. ID: {drug['id']}\n   {drug['description']}\n")

            if len(results) > MAX_RESULTS_SHOWN:
                print(
                    f"Showing first {MAX_RESULTS_SHOWN} results. "
                    "Refine your search."
                )

            print("0. Return to search")

            # ------------------------------------------------
            # SELECT DRUG
            # ------------------------------------------------

            while True:

                choice = input("\nSelect a drug to review: ").strip()

                if choice == "0":
                    break

                # Validate the selection separately, so that a
                # ValueError from loading a record is not mistaken
                # for an invalid number.
                try:
                    selected = int(choice)
                    if not 1 <= selected <= len(shown):
                        raise ValueError
                except ValueError:
                    print("Please select a valid result number.")
                    continue

                drug_id = shown[selected - 1]["id"]

                try:
                    # Retrieve the complete drug record.
                    record = self.repository.get_drug(drug_id)

                except (
                    FileNotFoundError,
                    ConnectionError,
                    RuntimeError,
                    ValueError
                ) as error:
                    print(f"Could not load drug record: {error}")
                    break

                # Run the safety review; add to prescription if passed.
                if self.reviewer.review_drug(record):
                    self._add_to_prescription(
                        drug_id, record, shown[selected - 1]["description"]
                    )

                # Return to the search prompt after each review.
                break

    def run(self) -> None:
        """Application entry point."""

        print("\nWELCOME TO THE DRUG SAFETY CHECKER")

        self.search_drugs()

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
        application = DrugSafetyChecker()
        application.run()

    except FileNotFoundError as error:
        print(f"\nRequired file or directory missing: {error}")

    except json.JSONDecodeError as error:
        print(f"\nInvalid JSON file: {error}")

    except KeyboardInterrupt:
        print("\n\nApplication interrupted by user.")
