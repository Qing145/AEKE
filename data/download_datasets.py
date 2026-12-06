#!/usr/bin/env python3
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
import shutil
import sys

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw_sources"
RAW.mkdir(parents=True, exist_ok=True)

SOURCES = [
    (
        "FB15K-237",
        "https://download.microsoft.com/download/8/7/0/8700516A-AB3D-4850-B4BB-805C515AECE1/FB15K-237.2.zip",
        RAW / "FB15K-237.2.zip",
    ),
    (
        "MMKB",
        "https://codeload.github.com/mniepert/mmkb/zip/refs/heads/master",
        RAW / "mmkb-master.zip",
    ),
]

def download(url: str, destination: Path):
    if destination.exists() and destination.stat().st_size > 1024:
        print(f"[skip] {destination.name} already exists")
        return
    print(f"[download] {url}")
    req = Request(url, headers={"User-Agent": "AEKE-dataset-fetcher/1.0"})
    with urlopen(req, timeout=60) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)
    if destination.stat().st_size < 1024:
        raise RuntimeError(f"Downloaded file is unexpectedly small: {destination}")

def extract(archive: Path, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {archive.name}")
    with ZipFile(archive) as zf:
    
        dest_resolved = destination.resolve()
        for member in zf.infolist():
            target = (destination / member.filename).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise RuntimeError(f"Unsafe archive member: {member.filename}")
        zf.extractall(destination)

def main():
    try:
        for _, url, path in SOURCES:
            download(url, path)

        extract(RAW / "FB15K-237.2.zip", RAW / "FB15K-237")
        extract(RAW / "mmkb-master.zip", RAW / "MMKB")

        out_zip = BASE / "data" / "AEKE_raw_datasets.zip"
        with ZipFile(out_zip, "w", compression=8, compresslevel=6) as zf:
            for file in RAW.rglob("*"):
                if file.is_file() and file.suffix.lower() != ".zip":
                    zf.write(file, file.relative_to(BASE / "data"))
        print(f"\nDone. Raw dataset archive: {out_zip}")
        print("Please verify entity-ID mappings and attribute-file schemas before training.")
    except Exception as exc:
        print(f"\nDownload failed: {exc}", file=sys.stderr)
        print("Check network access and retry; no partial dataset is treated as complete.", file=sys.stderr)
        raise

if __name__ == "__main__":
    main()
