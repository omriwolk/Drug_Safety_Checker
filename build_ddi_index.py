"""
============================================================
BUILD DDI INDEX
============================================================

Creates ddi_index.json: a compact index of the files in the
repository's DDI/ folder, used by the DDI check for O(1) lookups.

The DDI folder is excluded from the local sparse checkout, so the
file names are read from git's tree objects (git ls-tree): nothing
is downloaded and the DDI files do not need to exist on disk.

Run again after 'git pull' whenever DDI/ changes:
    python3 build_ddi_index.py

Output format:
{
    "names": ["Abacavir", "Abametapir (topical)", ...],
    "edges": [a0, b0, a1, b1, ...]
}
Edge k is the file DDI/<names[a_k]>__<names[b_k]>.json, with the
names in exactly the order used in the file name.

(This is an offline build tool, so it uses Python built-ins freely;
the from-scratch structures are used by the application itself.)
"""

import json                                         # write the index
import subprocess                                   # run git
import sys                                          # exit code
from pathlib import Path                            # file paths

BASE_DIR = Path(__file__).resolve().parent          # project folder
OUTPUT_FILE = BASE_DIR / "ddi_index.json"           # index file to create

DDI_PREFIX = "DDI/"                                 # folder inside the repository
SEPARATOR = "__"                                    # between the two names
SUFFIX = ".json"                                    # file extension


def list_ddi_files() -> list[str]:
    """Return every path under DDI/ in HEAD, read from git (NUL-separated)."""
    result = subprocess.run(
        ["git", "-C", str(BASE_DIR), "ls-tree", "-z", "--name-only",
         "HEAD", DDI_PREFIX],                       # list DDI/ entries without checkout
        capture_output=True,                        # collect the output
        check=True                                  # raise if git fails
    )
    return [p for p in result.stdout.decode("utf-8").split("\0") if p]   # -z: NUL-separated


def main() -> int:
    try:
        paths = list_ddi_files()
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"Could not read the DDI listing from git: {error}")
        return 1                                    # failure exit code

    pairs = []                                      # (drug_a, drug_b) in file order
    skipped = []                                    # unexpected entries

    for path in paths:
        name = path[len(DDI_PREFIX):] if path.startswith(DDI_PREFIX) else path

        if not name.endswith(SUFFIX):               # not a .json file
            skipped.append(path)
            continue

        parts = name[:-len(SUFFIX)].split(SEPARATOR)   # "A__B" -> ["A", "B"]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            skipped.append(path)
            continue

        pairs.append((parts[0], parts[1]))

    names = sorted({n for pair in pairs for n in pair}, key=str.lower)   # unique names
    ids = {name: i for i, name in enumerate(names)}                      # name -> id

    # Warn about names that differ only by letter case
    # (the app looks names up case-insensitively).
    seen_lower = {}
    for name in names:
        other = seen_lower.setdefault(name.lower(), name)
        if other != name:
            print(f"Warning: '{name}' and '{other}' differ only by case.")

    edges = []                                      # flat list of id pairs
    for drug_a, drug_b in pairs:
        edges.append(ids[drug_a])
        edges.append(ids[drug_b])

    OUTPUT_FILE.write_text(
        json.dumps({"names": names, "edges": edges},
                   ensure_ascii=False, separators=(",", ":")),   # compact JSON
        encoding="utf-8"
    )

    print(f"Wrote {OUTPUT_FILE.name}: {len(names)} ingredients, "
          f"{len(pairs)} interaction files.")

    if skipped:
        print(f"Skipped {len(skipped)} unexpected entries, e.g. {skipped[:3]}")

    return 0                                        # success


if __name__ == "__main__":
    sys.exit(main())                                # run when executed directly