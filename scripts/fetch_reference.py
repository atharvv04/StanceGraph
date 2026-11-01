"""Fetch the named public releases used in the bounded reference analysis."""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

from stancegraph.cli import write_json


PARLAMINT = "https://raw.githubusercontent.com/clarin-eric/ParlaMint/v5.0"
FILES = {
    "eder.zip": (
        "https://codeload.github.com/franzeder/dna-example/zip/refs/heads/main",
        "aefe797ad25f41b970039688c1631c8f148b5df55b816800eee65f328bf21874"),
    "debatenet.tgz": (
        "https://zenodo.org/records/23207390/files/debatenet-full.tgz",
        "a5f174d85a004352bd4a0a7a501edcf61e1bd9721ff384804f893e0663dad2b7"),
    "mardy.zip": (
        "https://codeload.github.com/mardy-spp/mardy_acl2019/zip/refs/heads/master",
        "8f7eeeeac86483ee34cffe282aa7abf6ce83f869ccb9f9320f3165003aa1de15"),
    "nuclear.rds": ("https://dataverse.harvard.edu/api/access/datafile/6439931",
                    "48fa30c209aed63006e0d6d68fe9dc3ef744c47849c7383eea912526e27970eb"),
    "nuclear-actors.csv": ("https://dataverse.harvard.edu/api/access/datafile/6439932",
                           "306f91d795fe53b4ae78027858dd2f5da76c41b4c0f14413da361e9561130178"),
    "nuclear.R": ("https://dataverse.harvard.edu/api/access/datafile/6443773",
                  "4c86a47c2f2099796cb0c0793d58eda08c48f57329afa12f838050b493c0c19d"),
    "ches.csv": (
        "https://github.com/chesdata/chesdata.github.io/releases/download/ches-trend/1999-2024_CHES_dataset_meansV2.csv",
        "254384ab9f542bbaa62ec7e0dc36f2d0cc0471629c2c9587d0ecaed34914a033"),
    "pm-org.xml": (f"{PARLAMINT}/Samples/ParlaMint-NL/ParlaMint-NL-listOrg.xml",
                   "c6e8e2d76e2f124720310a3522249f70a59d4376d2d9f87f8524250ae9e5846b"),
    "pm-person.xml": (f"{PARLAMINT}/Samples/ParlaMint-NL/ParlaMint-NL-listPerson.xml",
                      "fb338f7f54c174adf5f3a89c3fe723aa7f7b1226a30333342a06137527a7a0d6"),
    "pm-parties.tsv": (f"{PARLAMINT}/Build/Sources-TSV/CHES/CHES2ParlaMint-parties.tsv",
                       "7ca0dbc4706a0f99cc39989f8ec9fb5ef7f5612df37f752029413b8e020be05f"),
    "pm-nl-metadata.zip": ("https://data.crossda.hr/api/access/datafile/530",
                          "034575c526dae851d9571b8e19f37b8bb3dcfba97369abb74ecd540a3a12517a"),
    "angst.zip": ("https://zenodo.org/api/records/14713808/files/replication_files.zip/content",
                  "3a4d5d00c3e0dff61f679489caf2e2bc90a918f6e02a0e21f93a9c88e5855659"),
}


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for name, (url, expected) in FILES.items():
        path = folder / name
        if path.exists():
            content = path.read_bytes()
        else:
            request = Request(url, headers={"User-Agent": "StanceGraph research reproducibility"})
            with urlopen(request, timeout=45) as response:
                content = response.read(20_000_001)
            if len(content) > 20_000_000 or sha256(content).hexdigest() != expected:
                raise ValueError(f"upstream file differs from the frozen {name} release")
            path.write_bytes(content)
        actual = sha256(content).hexdigest()
        if actual != expected:
            raise ValueError(f"local file differs from the frozen {name} release")
        receipts[name] = {"url": url, "sha256": actual, "bytes": len(content)}
        print(f"{name}: {len(content)} bytes verified")
    db = "dna_example_UKIraqWar2003.dna"
    with ZipFile(folder / "eder.zip") as source:
        path = folder / db
        data = source.read(f"dna-example-main/{db}")
        if not path.exists():
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError("local Eder database differs from the source archive")
        receipts[db] = {"path_in_archive": f"dna-example-main/{db}", "sha256": sha256(data).hexdigest(),
                        "bytes": len(data)}
    write_json(folder / "receipts.json", receipts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    fetch(parser.parse_args().inputs)
