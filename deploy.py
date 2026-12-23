#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHUNK = 8 * 1024 * 1024
DEFAULT_ARCHIVE = ROOT / "g_data.zip"
DEFAULT_MANIFEST = ROOT / "g_manifest.txt"
DEFAULT_URL_FILE = ROOT / "g_data_url.txt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(CHUNK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path):
    if not path.exists():
        raise SystemExit(f"missing manifest: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        rows.append((digest, rel))
    if not rows:
        raise SystemExit(f"empty manifest: {path}")
    return rows


def read_url(cli_url: str | None) -> str:
    if cli_url:
        return cli_url.strip()
    env_url = os.environ.get("G_DATA_URL", "").strip()
    if env_url:
        return env_url
    if DEFAULT_URL_FILE.exists():
        return DEFAULT_URL_FILE.read_text(encoding="utf-8").strip()
    return ""


def present_rows(rows):
    ready = []
    missing = []
    for digest, rel in rows:
        path = ROOT / rel
        if path.is_file() and sha256_file(path) == digest:
            ready.append(rel)
        else:
            missing.append(rel)
    return ready, missing


def download(url: str, dest: Path):
    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "ETs-as-energy-sponge-deploy"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response:
        status = getattr(response, "status", 200)
        if existing and status != 206:
            existing = 0
            part.unlink(missing_ok=True)
        mode = "ab" if existing else "wb"
        total = response.headers.get("Content-Length")
        total_size = existing + int(total) if total else None
        done = existing
        with part.open(mode) as out:
            while True:
                block = response.read(CHUNK)
                if not block:
                    break
                out.write(block)
                done += len(block)
                if total_size:
                    print(f"\rdownload {done / 1024 ** 3:.2f}/{total_size / 1024 ** 3:.2f} GB", end="", flush=True)
                else:
                    print(f"\rdownload {done / 1024 ** 3:.2f} GB", end="", flush=True)
    print()
    part.replace(dest)


def extract_archive(archive: Path, expected: set[str]):
    extracted = []
    with zipfile.ZipFile(archive) as zf:
        names = [name for name in zf.namelist() if name in expected]
        if not names:
            raise SystemExit(f"{archive.name} has none of the expected G.npy files")
        for i, rel in enumerate(names, 1):
            target = ROOT / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(rel) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
            extracted.append(rel)
            print(f"[{i}/{len(names)}] {rel}", flush=True)
    return extracted


def verify(rows, rels):
    wanted = set(rels)
    bad = []
    for digest, rel in rows:
        if rel not in wanted:
            continue
        path = ROOT / rel
        if not path.is_file() or sha256_file(path) != digest:
            bad.append(rel)
    if bad:
        raise SystemExit("checksum mismatch: " + ", ".join(bad))


def report(ready, missing):
    print(f"deployed {len(ready)} G.npy files")
    if missing:
        print("not in the current archive:")
        for rel in missing:
            print(f"  {rel}")
        print("G.npy files for the other experiments will be uploaded tomorrow.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="")
    parser.add_argument("--archive", default="")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    rows = load_manifest(Path(args.manifest))
    ready, missing = present_rows(rows)
    if not args.force and not missing:
        print(f"already deployed: {len(rows)} G.npy files")
        return

    archive = Path(args.archive) if args.archive else DEFAULT_ARCHIVE
    if args.archive:
        if not archive.is_file():
            raise SystemExit(f"archive not found: {archive}")
    elif not archive.is_file():
        url = read_url(args.url)
        if not url:
            raise SystemExit("set --url, G_DATA_URL, or g_data_url.txt, or pass --archive")
        print(f"downloading {url}")
        download(url, archive)

    extracted = extract_archive(archive, {rel for _, rel in rows})
    verify(rows, extracted)
    ready, missing = present_rows(rows)
    report(ready, missing)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
