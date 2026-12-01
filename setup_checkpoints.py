#!/usr/bin/env python3
"""Download and/or extract HQSMem checkpoints directly into their exact expected paths.

Users never need to manually unzip or move files between folders.

Usage examples:
  # Check which checkpoints are currently present vs. missing:
  python setup_checkpoints.py --status

  # Download from the default URL(s) configured in checkpoints_manifest.json:
  python setup_checkpoints.py

  # Download from a specific zip URL (direct HTTP/HTTPS, Hugging Face, or Google Drive):
  python setup_checkpoints.py --url https://example.com/hqsmem_checkpoints.zip

  # Or install from an already-downloaded local zip file:
  python setup_checkpoints.py --zip ~/Downloads/hqsmem_checkpoints.zip

  # Also download SAM 2 / SAM 2.1 weights directly from Meta's official CDN:
  python setup_checkpoints.py --sam2-official
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = REPO_ROOT / "checkpoints_manifest.json"
KNOWN_TOP_DIRS = {"dqasot", "DMAOT-VOTS2023", "segment-anything-2-real-time"}


def load_manifest() -> dict:
    """Load checkpoints_manifest.json from the repository root."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Missing {MANIFEST_PATH}. Run `python scripts/package_checkpoints.py --manifest-only` first."
        )
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def format_size(num_bytes: int) -> str:
    """Format byte count as a human-readable string."""
    for unit in ("B", "KiB", "MiB", "GiB"):
        if num_bytes < 1024 or unit == "GiB":
            return f"{num_bytes:.1f} {unit}" if unit != "B" else f"{num_bytes} B"
        num_bytes /= 1024
    return f"{num_bytes:.1f} GiB"


def normalize_direct_url(url: str) -> str:
    """Normalize common share links (Dropbox, Hugging Face blob) into direct download URLs."""
    parsed = urlparse(url)
    if "dropbox.com" in parsed.netloc:
        if "dl=0" in url:
            return url.replace("dl=0", "dl=1")
        if "dl=1" not in url:
            sep = "&" if parsed.query else "?"
            return f"{url}{sep}dl=1"
    if "huggingface.co" in parsed.netloc and "/blob/" in url:
        return url.replace("/blob/", "/resolve/", 1)
    return url


def extract_gdrive_id(url: str) -> Optional[str]:
    """Extract a Google Drive file ID from a share URL if present."""
    patterns = [
        r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)",
        r"drive\.google\.com/open\?id=([a-zA-Z0-9_-]+)",
        r"drive\.google\.com/uc\?.*id=([a-zA-Z0-9_-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def download_url(url: str, dest_path: Path) -> None:
    """Download a file from HTTP/HTTPS or Google Drive to dest_path."""
    gdrive_id = extract_gdrive_id(url)
    if gdrive_id:
        download_gdrive(gdrive_id, dest_path)
        return

    direct_url = normalize_direct_url(url)
    print(f"Downloading {direct_url} -> {dest_path.name}")
    req = urllib.request.Request(direct_url, headers={"User-Agent": "HQSMem-Setup/1.0"})
    with urllib.request.urlopen(req) as resp, dest_path.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        last_pct = -1
        while chunk := resp.read(4 * 1024 * 1024):
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                if pct != last_pct and pct % 5 == 0:
                    last_pct = pct
                    print(
                        f"  ... {pct:3d}% ({format_size(downloaded)} / {format_size(total)})",
                        flush=True,
                    )
    print(f"  Saved {dest_path.name} ({format_size(dest_path.stat().st_size)})")


def download_gdrive(file_id: str, dest_path: Path) -> None:
    """Download a Google Drive file using gdown if available."""
    try:
        import gdown  # type: ignore

        print(f"Downloading Google Drive file {file_id} via gdown...")
        out = gdown.download(id=file_id, output=str(dest_path), quiet=False)
        if not out or not dest_path.exists():
            raise RuntimeError("gdown failed to download the file.")
        return
    except ImportError:
        pass

    if shutil.which("gdown"):
        print(f"Downloading Google Drive file {file_id} via gdown CLI...")
        subprocess.run(
            ["gdown", "--id", file_id, "-O", str(dest_path)],
            check=True,
        )
        return

    raise RuntimeError(
        "Google Drive links for large checkpoint zips require `gdown`.\n"
        "Install it with: pip install gdown\n"
        f"Or download manually from https://drive.google.com/file/d/{file_id}/view "
        f"and run:\n  python setup_checkpoints.py --zip /path/to/downloaded.zip"
    )


def resolve_archive_member(member_name: str, expected_paths: set[str]) -> Optional[str]:
    """Map a zip member name to a safe relative path inside REPO_ROOT.

    Automatically strips a top-level wrapper folder if the zip was created by
    compressing a parent folder (e.g., 'hqsmem_checkpoints/dqasot/...').
    """
    posix = member_name.replace("\\", "/").lstrip("/")
    if not posix or posix.endswith("/"):
        return None
    parts = [p for p in posix.split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        raise ValueError(f"Unsafe path in zip archive: {member_name}")

    candidate = "/".join(parts)
    if candidate in expected_paths:
        return candidate

    # Strip top-level wrapper directory if parts[1] starts a known repo directory
    if len(parts) >= 2 and parts[1] in KNOWN_TOP_DIRS:
        stripped = "/".join(parts[1:])
        if stripped in expected_paths or not expected_paths:
            return stripped

    # Fallback: allow paths rooted at a known subdirectory when manifest is empty
    if parts[0] in KNOWN_TOP_DIRS:
        return candidate

    # Last resort: match by unique filename if user zipped files without folders
    matches = [p for p in expected_paths if Path(p).name == parts[-1]]
    if len(matches) == 1:
        return matches[0]
    return None


def extract_zip_into_repo(
    zip_path: Path, expected_paths: set[str], force: bool = False
) -> int:
    """Extract checkpoints from zip_path directly to their target paths in REPO_ROOT."""
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"Not a valid zip archive: {zip_path}")

    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        for info in members:
            target_rel = resolve_archive_member(info.filename, expected_paths)
            if not target_rel:
                continue
            target_path = REPO_ROOT / target_rel
            if target_path.exists() and not force and target_path.stat().st_size == info.file_size:
                print(f"  [skip] {target_rel} (already present)")
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"  [extract] {target_rel} ({format_size(info.file_size)})")
            with zf.open(info, "r") as src, target_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            extracted += 1
    return extracted


def replicate_deduplicated_files(manifest: dict, force: bool = False) -> int:
    """Copy identical SHA-256 checkpoints to any missing sibling target paths."""
    by_hash: Dict[str, List[dict]] = {}
    for entry in manifest.get("checkpoints", []):
        sha = entry.get("sha256")
        if sha:
            by_hash.setdefault(sha, []).append(entry)

    copied = 0
    for entries in by_hash.values():
        if len(entries) < 2:
            continue
        existing = [
            REPO_ROOT / e["path"]
            for e in entries
            if (REPO_ROOT / e["path"]).exists()
            and (REPO_ROOT / e["path"]).stat().st_size == e["size"]
        ]
        if not existing:
            continue
        source = existing[0]
        for entry in entries:
            dest = REPO_ROOT / entry["path"]
            if dest == source:
                continue
            if dest.exists() and not force and dest.stat().st_size == entry["size"]:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"  [duplicate -> place] {entry['path']} (from {source.relative_to(REPO_ROOT)})")
            shutil.copy2(source, dest)
            copied += 1
    return copied


def download_sam2_official(manifest: dict, force: bool = False) -> int:
    """Download SAM 2 / SAM 2.1 weights that have an official_url in the manifest."""
    downloaded = 0
    for entry in manifest.get("checkpoints", []):
        url = entry.get("official_url")
        if not url:
            continue
        dest = REPO_ROOT / entry["path"]
        if dest.exists() and not force and dest.stat().st_size == entry["size"]:
            print(f"  [skip] {entry['path']} (already present)")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        try:
            download_url(url, tmp_dest)
            tmp_dest.replace(dest)
            downloaded += 1
        finally:
            if tmp_dest.exists():
                tmp_dest.unlink()
    return downloaded


def print_status(manifest: dict, verify: bool = False) -> int:
    """Print present/missing status for all manifest checkpoints. Returns missing count."""
    missing = 0
    for entry in manifest.get("checkpoints", []):
        path = REPO_ROOT / entry["path"]
        expected_size = entry["size"]
        if not path.exists():
            state = "MISSING"
            missing += 1
        elif path.stat().st_size != expected_size:
            state = f"SIZE_MISMATCH ({format_size(path.stat().st_size)})"
            missing += 1
        elif verify and entry.get("sha256") and sha256_file(path) != entry["sha256"]:
            state = "HASH_MISMATCH"
            missing += 1
        else:
            state = "OK"
        print(f"  [{state:13s}] {entry['path']} ({format_size(expected_size)})")

    total = len(manifest.get("checkpoints", []))
    print(f"\nSummary: {total - missing}/{total} checkpoints ready ({missing} missing/invalid).")
    return missing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and auto-place HQSMem model checkpoints."
    )
    parser.add_argument(
        "--url",
        action="append",
        default=[],
        help="Zip URL(s) to download and extract into place (overrides manifest bundle_urls).",
    )
    parser.add_argument(
        "--zip",
        action="append",
        type=Path,
        default=[],
        help="Already-downloaded local zip file(s) to extract into place.",
    )
    parser.add_argument(
        "--sam2-official",
        action="store_true",
        help="Download missing SAM 2 / SAM 2.1 weights directly from Meta's official CDN.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show which checkpoints are present or missing without downloading.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify SHA-256 checksums when checking status.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing checkpoint files.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep downloaded temporary zip files instead of deleting them after extraction.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = load_manifest()
    expected_paths = {e["path"] for e in manifest.get("checkpoints", [])}

    if args.status:
        missing = print_status(manifest, verify=args.verify)
        return 0 if missing == 0 else 1

    urls: List[str] = args.url if args.url else manifest.get("bundle_urls", [])

    if not args.zip and not urls and not args.sam2_official:
        print(
            "No checkpoint zip URL is configured yet in checkpoints_manifest.json.\n"
            "Provide one with:\n"
            "  python setup_checkpoints.py --url <HOSTED_ZIP_URL>\n"
            "or extract a local zip with:\n"
            "  python setup_checkpoints.py --zip /path/to/hqsmem_checkpoints.zip\n"
            "or fetch SAM 2 weights from Meta's CDN with:\n"
            "  python setup_checkpoints.py --sam2-official\n"
            "\nCurrent checkpoint status:"
        )
        print_status(manifest, verify=args.verify)
        return 1

    for local_zip in args.zip:
        print(f"Extracting local archive {local_zip}...")
        extract_zip_into_repo(local_zip.expanduser().resolve(), expected_paths, force=args.force)

    if urls:
        with tempfile.TemporaryDirectory(prefix="hqsmem_ckpts_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for idx, url in enumerate(urls, start=1):
                zip_dest = tmp_root / f"bundle_{idx}.zip"
                download_url(url, zip_dest)
                extract_zip_into_repo(zip_dest, expected_paths, force=args.force)
                if args.keep_zip:
                    kept = REPO_ROOT / f"hqsmem_bundle_{idx}.zip"
                    shutil.move(str(zip_dest), str(kept))
                    print(f"Kept archive at {kept}")

    replicate_deduplicated_files(manifest, force=args.force)

    if args.sam2_official:
        print("Checking/downloading SAM 2 checkpoints from official Meta URLs...")
        download_sam2_official(manifest, force=args.force)

    print("\nFinal checkpoint status:")
    missing = print_status(manifest, verify=args.verify)
    return 0 if missing == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
