
"""
============================================================
DRUG SAFETY CHECKER
============================================================

Object-oriented application for reviewing drug safety
information using an existing JSON drug database.

PROJECT STRUCTURE
-----------------

Drug_Safety_Checker/
│
├── drug_index.json
├── id_registry.json
│
├── drug_records/
│   ├── 100101.json
│   ├── 218001.json
│   └── ...
│
├── drug_safety_checker.py
│
└── review_data/
    ├── ignored_warnings.json
    └── review_history.json


WORKFLOW
--------

1. Enter patient information.
2. Search for a drug by description or drug ID.
3. Select a drug from the search results.
4. Retrieve the corresponding drug record.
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
       - Continue
       - Return to drug search
       - Ignore for this patient
       - Ignore for all patients
9. Record ignore reasons and review history.

IMPORTANT
---------

This is a review workflow, not a validated clinical
decision-support system. An ignored warning is not
evidence that a drug or warning is clinically safe.
"""


# ============================================================
# 1. IMPORTS
# ============================================================

import json

from dataclasses import dataclass, asdict

from datetime import datetime, timezone

from pathlib import Path

from typing import Any, Optional


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Resolve the directory containing this Python script.
# All database paths are relative to this directory.
BASE_DIR = Path(__file__).resolve().parent

# Existing drug database files.
DRUG_INDEX_FILE = BASE_DIR / "drug_index.json"

ID_REGISTRY_FILE = BASE_DIR / "id_registry.json"

DRUG_RECORDS_DIR = BASE_DIR / "drug_records"

# Application-generated data.
# These files are kept separate from the original drug database.
DATA_DIR = BASE_DIR / "review_data"

IGNORED_FILE = DATA_DIR / "ignored_warnings.json"

HISTORY_FILE = DATA_DIR / "review_history.json"

# Age thresholds.
# These are configurable application defaults, not universal
# clinical definitions.
PEDIATRIC_AGE_LIMIT = 18

GERIATRIC_AGE_LIMIT = 65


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
            path:
                Path to the JSON file.

            default:
                Value returned if the file does not exist.

        Returns:
            Python dictionary, list, or another JSON-compatible
            object.
        """

        if not path.exists():
            return default

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def save(path: Path, data: Any) -> None:
        """
        Save Python data as JSON.

        Parameters:
            path:
                Destination file.

            data:
                Python dictionary or list to save.

        A temporary file is written first to reduce the risk
        of leaving an incomplete JSON file if saving is interrupted.
        """

        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = path.with_suffix(
            path.suffix + ".tmp"
        )

        with temporary_path.open("w", encoding="utf-8") as file:

            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False
            )

        # Replace the previous file with the completed temporary file.
        temporary_path.replace(path)


# ============================================================
# 4. PATIENT
# ============================================================

@dataclass
class Patient:
    """
    Represents one patient undergoing drug safety review.

    Attributes:
        patient_id:
            Unique patient identifier.

        sex:
            Patient's recorded sex.

        age:
            Patient's age in years.

        renal_impairment:
            True if renal impairment is present.

        hepatic_impairment:
            True if hepatic impairment is present.

        pregnancy:
            True if pregnant or possibly pregnant.
            False if not pregnant.
            None if unknown or not established.

        lactation:
            True if breastfeeding.
            False if not breastfeeding.
            None if unknown or not established.
    """

    patient_id: str

    sex: str

    age: int

    renal_impairment: bool

    hepatic_impairment: bool

    pregnancy: Optional[bool] = None

    lactation: Optional[bool] = None

    def relevant_sections(self) -> dict[str, bool]:
        """
        Determine which special-population sections are relevant.

        Returns:
            Dictionary mapping drug record field names to booleans.

        Example:
            {
                "pregnancy": False,
                "lactation": True,
                "pediatric_use": False,
                "geriatric_use": True,
                "renal_impairment": True,
                "hepatic_impairment": False
            }

        IMPORTANT:
            This determines which sections are presented.
            It does not determine drug safety or clinical relevance
            beyond the configured patient characteristics.
        """

        return {

            # Pregnancy information is presented only when
            # pregnancy is explicitly confirmed or possible.
            "pregnancy": self.pregnancy is True,

            # Lactation information is presented only when
            # breastfeeding is confirmed.
            "lactation": self.lactation is True,

            # Pediatric information.
            "pediatric_use": (
                self.age < PEDIATRIC_AGE_LIMIT
            ),

            # Geriatric information.
            "geriatric_use": (
                self.age >= GERIATRIC_AGE_LIMIT
            ),

            # Renal impairment information.
            "renal_impairment": self.renal_impairment,

            # Hepatic impairment information.
            "hepatic_impairment": self.hepatic_impairment
        }


# ============================================================
# 5. PATIENT MANAGER
# ============================================================

class PatientManager:
    """
    Collects patient information interactively.

    Separates data collection from the Patient data model.
    """

    @staticmethod
    def ask_yes_no(
        question: str,
        allow_unknown: bool = False
    ) -> Optional[bool]:
        """
        Ask a yes/no question and validate the answer.

        Parameters:
            question:
                Question displayed to the user.

            allow_unknown:
                If True, accepts unknown as a third answer.

        Returns:
            True, False, or None.
        """

        while True:

            suffix = (
                " (yes/no/unknown)"
                if allow_unknown
                else " (yes/no)"
            )

            answer = input(
                question + suffix + ": "
            ).strip().lower()

            if answer in ("yes", "y"):
                return True

            if answer in ("no", "n"):
                return False

            if allow_unknown and answer in (
                "unknown", "u", "unsure"
            ):
                return None

            print("Invalid answer. Please try again.")

    @staticmethod
    def collect() -> Patient:
        """
        Collect patient information and create a Patient object.

        Returns:
            Patient object containing all collected information.
        """

        print("\n" + "=" * 60)

        print("PATIENT INFORMATION")

        print("=" * 60)

        # ----------------------------------------------------
        # PATIENT ID
        # ----------------------------------------------------

        patient_id = input("Patient ID: ").strip()

        while not patient_id:

            patient_id = input(
                "Patient ID is required: "
            ).strip()

        # ----------------------------------------------------
        # SEX
        # ----------------------------------------------------

        sex = input("Sex: ").strip()

        while not sex:

            sex = input(
                "Please enter sex: "
            ).strip()

        # ----------------------------------------------------
        # AGE
        # ----------------------------------------------------

        while True:

            try:

                age = int(
                    input("Age in years: ")
                )

                if age < 0:
                    raise ValueError

                break

            except ValueError:

                print(
                    "Please enter a valid non-negative age."
                )

        # ----------------------------------------------------
        # RENAL IMPAIRMENT
        # ----------------------------------------------------

        renal = PatientManager.ask_yes_no(
            "Does the patient have renal impairment?"
        )

        # ----------------------------------------------------
        # HEPATIC IMPAIRMENT
        # ----------------------------------------------------

        hepatic = PatientManager.ask_yes_no(
            "Does the patient have hepatic impairment?"
        )

        # ----------------------------------------------------
        # PREGNANCY
        # ----------------------------------------------------

        pregnancy = PatientManager.ask_yes_no(
            "Is the patient pregnant or possibly pregnant?",
            allow_unknown=True
        )

        # ----------------------------------------------------
        # LACTATION
        # ----------------------------------------------------

        lactation = PatientManager.ask_yes_no(
            "Is the patient breastfeeding?",
            allow_unknown=True
        )

        # Create the patient object.
        return Patient(
            patient_id=patient_id,
            sex=sex,
            age=age,
            renal_impairment=renal,
            hepatic_impairment=hepatic,
            pregnancy=pregnancy,
            lactation=lactation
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
        drug_records/<drug_id>.json

    Responsibilities:
        - Load the drug indexes.
        - Build an ID-to-description lookup.
        - Search by description.
        - Search by drug ID.
        - Retrieve the complete drug record.
    """

    def __init__(
        self,
        index_file: Path,
        registry_file: Path,
        records_dir: Path
    ) -> None:
        """
        Initialize the repository and load the indexes.

        Loading the indexes once avoids repeatedly reading
        the same JSON files during every search.
        """

        self.index_file = index_file

        self.registry_file = registry_file

        self.records_dir = records_dir

        # Load description-based index.
        self.drug_index = JSONStorage.load(
            index_file,
            {}
        )

        # Load ID registry.
        self.id_registry = JSONStorage.load(
            registry_file,
            []
        )

        # Create an ID-to-description dictionary.
        self.registry_by_id = self._build_registry()

    def _build_registry(self) -> dict[str, str]:
        """
        Build a dictionary mapping drug IDs to descriptions.

        Supports two possible formats:

        1. List of dictionaries:
            [
                {
                    "id": "218001",
                    "product_description": "gabapentin ..."
                }
            ]

        2. Dictionary keyed by drug ID.

        Returns:
            Dictionary such as:
                {
                    "218001": "gabapentin ..."
                }
        """

        result = {}

        if isinstance(self.id_registry, list):

            for item in self.id_registry:

                if (
                    isinstance(item, dict)
                    and item.get("id")
                ):

                    drug_id = str(item["id"])

                    description = item.get(
                        "product_description",
                        ""
                    )

                    result[drug_id] = description

        elif isinstance(self.id_registry, dict):

            for drug_id, item in self.id_registry.items():

                if isinstance(item, dict):

                    description = item.get(
                        "product_description",
                        ""
                    )

                else:

                    description = str(item)

                result[str(drug_id)] = description

        return result

    def search(
        self,
        query: str
    ) -> list[dict[str, str]]:
        """
        Search for drugs by description or drug ID.

        Supports:
            - Exact ID matching.
            - Partial ID matching.
            - Partial description matching.

        Searches both the ID registry and drug index.

        Returns:
            List of matching drug IDs and descriptions.

        Duplicate drug IDs are removed automatically.
        """

        query = query.strip().lower()

        if not query:
            return []

        results = {}

        # ----------------------------------------------------
        # SEARCH ID REGISTRY
        # ----------------------------------------------------

        for drug_id, description in self.registry_by_id.items():

            # Exact ID match.
            if query == drug_id.lower():

                results[drug_id] = description

            # Partial ID match.
            elif query in drug_id.lower():

                results[drug_id] = description

            # Partial description match.
            elif query in description.lower():

                results[drug_id] = description

        # ----------------------------------------------------
        # SEARCH DRUG INDEX
        # ----------------------------------------------------

        for description, drug_ids in self.drug_index.items():

            if query in description.lower():

                # Normalize a single ID into a list.
                if isinstance(drug_ids, str):

                    drug_ids = [drug_ids]

                for drug_id in drug_ids:

                    drug_id = str(drug_id)

                    # Prefer the registry description.
                    # If unavailable, use the index description.
                    results[drug_id] = self.registry_by_id.get(
                        drug_id,
                        description
                    )

        # Convert dictionary to a sorted list.
        return [

            {
                "id": drug_id,
                "description": description
            }

            for drug_id, description in sorted(
                results.items()
            )
        ]

    def get_drug(
        self,
        drug_id: str
    ) -> dict[str, Any]:
        """
        Retrieve the complete JSON record for a drug.

        Parameters:
            drug_id:
                Selected drug identifier.

        Returns:
            Drug record as a Python dictionary.

        Example:
            get_drug("218001")

            Reads:
                drug_records/218001.json

        Raises:
            ValueError:
                If the ID is invalid or does not match the record.

            FileNotFoundError:
                If the record does not exist.
        """

        # Prevent path traversal and invalid filenames.
        if not drug_id.isdigit():

            raise ValueError(
                "Invalid drug ID."
            )

        record_path = (
            self.records_dir / f"{drug_id}.json"
        )

        if not record_path.exists():

            raise FileNotFoundError(
                f"Drug record {drug_id}.json was not found."
            )

        record = JSONStorage.load(record_path)

        if not isinstance(record, dict):

            raise ValueError(
                "Invalid drug record format."
            )

        # Confirm that the ID inside the record matches
        # the ID used to retrieve the file.
        if str(record.get("id", "")) != drug_id:

            raise ValueError(
                "Drug ID does not match record filename."
            )

        return record


# ============================================================
# 7. IGNORE MANAGER
# ============================================================

class IgnoreManager:
    """
    Manages ignored drug safety sections.

    Two ignore scopes are supported:

    GLOBAL:
        Applies to every patient.

    PATIENT:
        Applies only to one patient.

    Ignore decisions are stored separately from the drug records.

    Every ignore decision requires a documented reason.
    """

    def __init__(
        self,
        storage_file: Path
    ) -> None:

        self.storage_file = storage_file

        # Load existing ignore decisions.
        self.data = JSONStorage.load(
            storage_file,
            {
                "global": {},
                "patients": {}
            }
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

        Parameters:
            patient_id:
                Current patient ID.

            drug_id:
                Drug identifier.

            section:
                Safety section name.

        Returns:
            None if no previous ignore exists.

            Otherwise, a dictionary containing the reason
            and the scope of the previous decision.
        """

        # Unique key identifying the drug and safety section.
        #
        # Example:
        # 218001:pregnancy
        # 218001:contraindications
        key = f"{drug_id}:{section}"

        # ----------------------------------------------------
        # CHECK GLOBAL IGNORE
        # ----------------------------------------------------

        global_entry = self.data["global"].get(key)

        if global_entry:

            return {
                "scope": "all patients",
                **global_entry
            }

        # ----------------------------------------------------
        # CHECK PATIENT-SPECIFIC IGNORE
        # ----------------------------------------------------

        patient_entries = self.data["patients"].get(
            patient_id,
            {}
        )

        patient_entry = patient_entries.get(key)

        if patient_entry:

            return {
                "scope": f"patient {patient_id}",
                **patient_entry
            }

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
        Save an ignore decision.

        Parameters:
            patient_id:
                Patient associated with the decision.

            drug_id:
                Drug being reviewed.

            section:
                Safety section being ignored.

            scope:
                'patient' or 'all'.

            reason:
                Mandatory explanation.

        The decision is immediately saved to JSON.
        """

        if not reason.strip():

            raise ValueError(
                "An ignore reason is mandatory."
            )

        key = f"{drug_id}:{section}"

        # Common structure for every ignore decision.
        entry = {

            "drug_id": drug_id,

            "section": section,

            "reason": reason.strip(),

            "created_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        if scope == "all":

            # Global ignore.
            self.data["global"][key] = entry

        elif scope == "patient":

            # Create patient dictionary if it does not exist.
            self.data["patients"].setdefault(
                patient_id,
                {}
            )

            # Save patient-specific ignore.
            self.data["patients"][patient_id][key] = entry

        else:

            raise ValueError(
                "Invalid ignore scope."
            )

        # Persist the updated ignore decisions.
        JSONStorage.save(
            self.storage_file,
            self.data
        )


# ============================================================
# 8. REVIEW HISTORY
# ============================================================

class ReviewHistory:
    """
    Maintains a chronological history of review activities.

    Records:
        - Timestamp.
        - Patient information.
        - Drug ID.
        - Safety section.
        - User decision.
        - Reason, when applicable.

    History is preserved between application sessions.
    """

    def __init__(
        self,
        storage_file: Path
    ) -> None:

        self.storage_file = storage_file

        # Load previous review history.
        self.history = JSONStorage.load(
            storage_file,
            []
        )

    def record(
        self,
        patient: Patient,
        drug_id: str,
        section: str,
        decision: str,
        reason: str = ""
    ) -> None:
        """
        Record one review event.

        Parameters:
            patient:
                Patient associated with the review.

            drug_id:
                Drug being reviewed.

            section:
                Safety section.

            decision:
                Action taken.

            reason:
                Explanation if applicable.

        The complete patient snapshot is stored to preserve
        the information available at the time of review.
        """

        entry = {

            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "patient_id": patient.patient_id,

            # Convert Patient dataclass into a dictionary.
            "patient": asdict(patient),

            "drug_id": drug_id,

            "section": section,

            "decision": decision,

            "reason": reason
        }

        # Add the new event to the history list.
        self.history.append(entry)

        # Save the updated history.
        JSONStorage.save(
            self.storage_file,
            self.history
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
        4. Check previous ignore decisions.
        5. Display populated sections.
        6. Collect user decisions.
        7. Record review outcomes.

    General sections are always considered.

    Special-population sections are conditional on patient data.
    """

    # General safety sections in the required review sequence.
    #
    # Each tuple contains:
    #   First value: JSON field name.
    #   Second value: Display title.
    GENERAL_SECTIONS = [

        (
            "boxed_warning",
            "BOXED WARNING"
        ),

        (
            "contraindications",
            "CONTRAINDICATIONS"
        ),

        (
            "warnings_precautions",
            "WARNINGS AND PRECAUTIONS"
        ),

        (
            "drug_interactions",
            "DRUG INTERACTIONS"
        )
    ]

    # Special-population sections.
    #
    # These are only added to the review when the patient
    # characteristics indicate that the section is relevant.
    SPECIAL_SECTIONS = [

        (
            "pregnancy",
            "PREGNANCY"
        ),

        (
            "lactation",
            "LACTATION"
        ),

        (
            "pediatric_use",
            "PEDIATRIC USE"
        ),

        (
            "geriatric_use",
            "GERIATRIC USE"
        ),

        (
            "renal_impairment",
            "RENAL IMPAIRMENT"
        ),

        (
            "hepatic_impairment",
            "HEPATIC IMPAIRMENT"
        )
    ]

    def __init__(
        self,
        patient: Patient,
        ignore_manager: IgnoreManager,
        history: ReviewHistory
    ) -> None:
        """
        Initialize the reviewer.

        The reviewer receives existing objects rather than
        creating its own patient or persistence managers.

        This keeps responsibilities separate and makes
        the reviewer easier to test.
        """

        self.patient = patient

        self.ignore_manager = ignore_manager

        self.history = history

    @staticmethod
    def display_section(
        title: str,
        content: Any
    ) -> None:
        """
        Display a safety section.

        The original JSON content is printed without alteration.
        """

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
            'continue':
                Proceed to the next safety section.

            'search':
                Return to the drug search.

        Steps:
            1. Retrieve section content.
            2. Skip missing or empty content.
            3. Check previous ignore decisions.
            4. Display content.
            5. Collect user decision.
            6. Save decision and reason.
        """

        # ----------------------------------------------------
        # STEP 1: RETRIEVE SECTION CONTENT
        # ----------------------------------------------------

        content = record.get(section)

        # Skip fields that are missing, empty, or not strings.
        #
        # The current implementation expects these sections
        # to contain text strings.
        if (
            not isinstance(content, str)
            or not content.strip()
        ):

            return "continue"

        # ----------------------------------------------------
        # STEP 2: CHECK PREVIOUS IGNORE DECISIONS
        # ----------------------------------------------------

        ignored = self.ignore_manager.get_ignore(
            self.patient.patient_id,
            drug_id,
            section
        )

        if ignored:

            print(
                f"\n[PREVIOUSLY IGNORED: {ignored['scope']}]"
            )

            print(
                f"Reason: {ignored['reason']}"
            )

            # Record that the previous ignore was applied
            # during this particular review session.
            self.history.record(
                self.patient,
                drug_id,
                section,
                "previously_ignored",
                ignored["reason"]
            )

            return "continue"

        # ----------------------------------------------------
        # STEP 3: DISPLAY SECTION
        # ----------------------------------------------------

        self.display_section(
            title,
            content
        )

        # ----------------------------------------------------
        # STEP 4: COLLECT USER DECISION
        # ----------------------------------------------------

        while True:

            print("\nChoose an action:")

            print("1. Continue to the next section")

            print("2. Return to drug search")

            print("3. Ignore for this patient")

            print("4. Ignore for all patients")

            choice = input(
                "Your choice: "
            ).strip()

            # ------------------------------------------------
            # OPTION 1: CONTINUE
            # ------------------------------------------------

            if choice == "1":

                self.history.record(
                    self.patient,
                    drug_id,
                    section,
                    "reviewed"
                )

                return "continue"

            # ------------------------------------------------
            # OPTION 2: RETURN TO DRUG SEARCH
            # ------------------------------------------------

            elif choice == "2":

                self.history.record(
                    self.patient,
                    drug_id,
                    section,
                    "returned_to_search"
                )

                return "search"

            # ------------------------------------------------
            # OPTION 3: IGNORE FOR THIS PATIENT
            # OPTION 4: IGNORE FOR ALL PATIENTS
            # ------------------------------------------------

            elif choice in ("3", "4"):

                # Collect mandatory reason.
                reason = input(
                    "Please document the reason for ignoring: "
                ).strip()

                if not reason:

                    print(
                        "A reason is mandatory."
                    )

                    continue

                # Determine ignore scope.
                scope = (
                    "patient"
                    if choice == "3"
                    else "all"
                )

                # Save ignore decision.
                self.ignore_manager.add_ignore(
                    patient_id=self.patient.patient_id,
                    drug_id=drug_id,
                    section=section,
                    scope=scope,
                    reason=reason
                )

                # Record the decision in review history.
                self.history.record(
                    self.patient,
                    drug_id,
                    section,
                    f"ignored_{scope}",
                    reason
                )

                print(
                    "\nIgnore decision saved."
                )

                return "continue"

            # ------------------------------------------------
            # INVALID INPUT
            # ------------------------------------------------

            else:

                print(
                    "Invalid choice. Please select 1, 2, 3, or 4."
                )

    def review_drug(
        self,
        record: dict
    ) -> bool:
        """
        Review the complete drug record.

        Parameters:
            record:
                Complete drug JSON record.

        Returns:
            True:
                All scheduled sections have been processed.

            False:
                User requested to return to drug search.
        """

        # Retrieve drug ID from the record.
        drug_id = str(record["id"])

        # ----------------------------------------------------
        # STEP 1: DISPLAY PRODUCT DESCRIPTION
        # ----------------------------------------------------

        print("\n" + "#" * 70)

        print("PRODUCT DESCRIPTION")

        print("#" * 70)

        print(
            record.get(
                "product_description",
                "Not available"
            )
        )

        # ----------------------------------------------------
        # STEP 2: DETERMINE RELEVANT SECTIONS
        # ----------------------------------------------------

        # Start with general sections.
        sections = list(
            self.GENERAL_SECTIONS
        )

        # Obtain patient-specific relevance information.
        relevance = self.patient.relevant_sections()

        # Append only relevant special-population sections.
        for field, title in self.SPECIAL_SECTIONS:

            if relevance.get(field, False):

                sections.append(
                    (field, title)
                )

        # Display the planned review sequence.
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

            # Stop the current drug review if the user
            # requests a return to the search interface.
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

    This class coordinates all other components.

    It does not directly implement:
        - JSON file operations.
        - Patient data collection.
        - Drug index searching.
        - Ignore decision storage.
        - Individual safety section review.

    Instead, it delegates these responsibilities to
    their respective classes.
    """

    def __init__(self) -> None:
        """
        Initialize all application components.

        Patient information is collected once at the beginning
        of the application session.
        """

        # ----------------------------------------------------
        # DRUG REPOSITORY
        # ----------------------------------------------------

        self.repository = DrugRepository(
            DRUG_INDEX_FILE,
            ID_REGISTRY_FILE,
            DRUG_RECORDS_DIR
        )

        # ----------------------------------------------------
        # PATIENT
        # ----------------------------------------------------

        self.patient = PatientManager.collect()

        # ----------------------------------------------------
        # IGNORE MANAGER
        # ----------------------------------------------------

        self.ignore_manager = IgnoreManager(
            IGNORED_FILE
        )

        # ----------------------------------------------------
        # REVIEW HISTORY
        # ----------------------------------------------------

        self.history = ReviewHistory(
            HISTORY_FILE
        )

        # ----------------------------------------------------
        # DRUG SAFETY REVIEWER
        # ----------------------------------------------------

        self.reviewer = DrugSafetyReviewer(
            self.patient,
            self.ignore_manager,
            self.history
        )

    def search_drugs(self) -> None:
        """
        Main drug search loop.

        Allows multiple drugs to be searched and reviewed
        for the same patient.

        The patient information is not requested again
        after each drug review.
        """

        while True:

            print("\n" + "=" * 70)

            print("DRUG SAFETY CHECKER")

            print("=" * 70)

            # Collect search query.
            query = input(
                "\nEnter drug description or drug ID "
                "(or 'exit' to finish): "
            ).strip()

            # Exit application.
            if query.lower() in ("exit", "quit"):

                break

            # ------------------------------------------------
            # SEARCH DRUG DATABASE
            # ------------------------------------------------

            results = self.repository.search(query)

            if not results:

                print(
                    "\nNo matching drugs found."
                )

                continue

            # ------------------------------------------------
            # DISPLAY SEARCH RESULTS
            # ------------------------------------------------

            print(
                f"\nFound {len(results)} matching record(s):\n"
            )

            # Limit display to 50 results.
            for index, drug in enumerate(
                results[:50],
                start=1
            ):

                print(
                    f"{index}. ID: {drug['id']}\n"
                    f"   {drug['description']}\n"
                )

            if len(results) > 50:

                print(
                    "Showing first 50 results. "
                    "Refine your search."
                )

            print("0. Return to search")

            # ------------------------------------------------
            # SELECT DRUG
            # ------------------------------------------------

            while True:

                choice = input(
                    "\nSelect a drug to review: "
                ).strip()

                # Return to search query.
                if choice == "0":

                    break

                try:

                    selected = int(choice)

                    # Validate selection.
                    if not 1 <= selected <= min(
                        len(results),
                        50
                    ):

                        raise ValueError

                    # Obtain selected drug ID.
                    drug_id = results[
                        selected - 1
                    ]["id"]

                    # ------------------------------------------------
                    # RETRIEVE COMPLETE DRUG RECORD
                    # ------------------------------------------------

                    record = self.repository.get_drug(
                        drug_id
                    )

                    # ------------------------------------------------
                    # START SAFETY REVIEW
                    # ------------------------------------------------

                    self.reviewer.review_drug(
                        record
                    )

                    # Return to search after review.
                    break

                except ValueError:

                    print(
                        "Please select a valid result number."
                    )

                except (
                    FileNotFoundError,
                    json.JSONDecodeError
                ) as error:

                    print(
                        f"Could not load drug record: {error}"
                    )

                    break

                except Exception as error:

                    print(
                        f"Unexpected error: {error}"
                    )

                    break

    def run(self) -> None:
        """
        Application entry point.

        Starts the drug search workflow and displays
        a closing message after the user exits.
        """

        print(
            "\nWELCOME TO THE DRUG SAFETY CHECKER"
        )

        self.search_drugs()

        print(
            "\nSession finished."
        )

        print(
            "Review history has been saved."
        )


# ============================================================
# 11. APPLICATION ENTRY POINT
# ============================================================

# This condition ensures that the application starts only
# when this file is executed directly.
#
# If this file is imported by another Python module,
# the application will not automatically start.

if __name__ == "__main__":

    try:

        # Create the main application object.
        application = DrugSafetyChecker()

        # Start the application.
        application.run()

    except FileNotFoundError as error:

        print(
            f"\nRequired file or directory missing: {error}"
        )

    except json.JSONDecodeError as error:

        print(
            f"\nInvalid JSON file: {error}"
        )

    except KeyboardInterrupt:

        print(
            "\n\nApplication interrupted by user."
        )
