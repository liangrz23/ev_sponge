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
ARCHIVES = ("g_data1.zip", "g_data2.zip")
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


def read_urls(cli_urls) -> list[str]:
    if cli_urls:
        urls = [u.strip() for u in cli_urls]
    else:
        env1 = os.environ.get("G_DATA_URL1", "").strip()
        env2 = os.environ.get("G_DATA_URL2", "").strip()
        if env1 or env2:
            urls = [env1, env2]
        elif DEFAULT_URL_FILE.exists():
            urls = [line.strip() for line in DEFAULT_URL_FILE.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.strip().startswith("#")]
        else:
            urls = []
    if len(urls) != 2 or not all(urls):
        raise SystemExit("set two URLs with --url, G_DATA_URL1/G_DATA_URL2, or g_data_url.txt")
    return urls


def files_ready(rows) -> bool:
    for digest, rel in rows:
        path = ROOT / rel
        if not path.is_file() or sha256_file(path) != digest:
            return False
    return True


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
                    print(f"\r{dest.name} {done / 1024 ** 3:.2f}/{total_size / 1024 ** 3:.2f} GB", end="", flush=True)
                else:
                    print(f"\r{dest.name} {done / 1024 ** 3:.2f} GB", end="", flush=True)
    print()
    part.replace(dest)


def extract_archive(archive: Path, expected: set[str], seen: set[str]):
    with zipfile.ZipFile(archive) as zf:
        names = [name for name in zf.namelist() if name in expected]
        if not names:
            raise SystemExit(f"{archive.name} has none of the expected G.npy files")
        for rel in names:
            target = ROOT / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(rel) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
            seen.add(rel)
            print(f"[{len(seen)}/{len(expected)}] {rel}", flush=True)


def verify(rows):
    bad = []
    for digest, rel in rows:
        path = ROOT / rel
        if not path.is_file() or sha256_file(path) != digest:
            bad.append(rel)
    if bad:
        raise SystemExit("checksum mismatch: " + ", ".join(bad))


def resolve_archives(cli_archives) -> list[Path]:
    if cli_archives:
        archives = [Path(p) for p in cli_archives]
        if len(archives) != 2:
            raise SystemExit("pass two archives: --archive g_data1.zip g_data2.zip")
        for archive in archives:
            if not archive.is_file():
                raise SystemExit(f"archive not found: {archive}")
        return archives
    return [ROOT / name for name in ARCHIVES]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", nargs=2, default=None)
    parser.add_argument("--archive", nargs=2, default=None)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    rows = load_manifest(Path(args.manifest))
    if not args.force and files_ready(rows):
        print(f"already deployed: {len(rows)} G.npy files")
        return

    archives = resolve_archives(args.archive)
    if not args.archive:
        missing = [archive for archive in archives if not archive.is_file()]
        if missing:
            urls = read_urls(args.url)
            for archive, url in zip(archives, urls):
                if archive.is_file():
                    continue
                print(f"downloading {archive.name}")
                download(url, archive)

    expected = {rel for _, rel in rows}
    seen = set()
    for archive in archives:
        extract_archive(archive, expected, seen)
    missing = sorted(expected - seen)
    if missing:
        raise SystemExit("archive missing: " + ", ".join(missing))
    verify(rows)
    print(f"deployed {len(rows)} G.npy files")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
