"""
Downloads a fresh copy of PokeAPI's CSV data via tarball (not git) into
../pokeapi/data/v2/csv, overwriting what's there. Used by refresh_pipeline.py
before it checks for changes.

Uses curl/tar rather than git clone specifically because git's
--filter=blob:none partial-clone flag requires Git 2.19+, and not
everyone's machine has that (this bit us earlier in this project).
"""

import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
POKEAPI_DIR = HERE.parent / "pokeapi"
TARBALL_URL = "https://github.com/PokeAPI/pokeapi/archive/refs/heads/master.tar.gz"
TARBALL_PATH = HERE.parent / "pokeapi.tar.gz"


def main():
    print(f"Downloading {TARBALL_URL} ...")
    urllib.request.urlretrieve(TARBALL_URL, TARBALL_PATH)

    print("Extracting data/v2/csv ...")
    POKEAPI_DIR.mkdir(exist_ok=True)
    with tarfile.open(TARBALL_PATH, "r:gz") as tar:
        members = [m for m in tar.getmembers() if "/data/v2/csv/" in m.name]
        for member in members:
            # Strip the leading "pokeapi-master/" so files land at
            # pokeapi/data/v2/csv/... instead of pokeapi/pokeapi-master/data/v2/csv/...
            member.name = member.name.split("/", 1)[1]
            tar.extract(member, POKEAPI_DIR)

    TARBALL_PATH.unlink()

    csv_count = len(list((POKEAPI_DIR / "data" / "v2" / "csv").glob("*.csv")))
    print(f"Done. {csv_count} CSV files at {POKEAPI_DIR / 'data' / 'v2' / 'csv'}")


if __name__ == "__main__":
    main()
