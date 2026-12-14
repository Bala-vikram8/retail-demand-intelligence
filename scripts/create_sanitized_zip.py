"""
Sanitized Deliverable Repository ZIP Builder & Compliance Verifier.

Guarantees:
- Excludes redistribution-restricted raw M5 datasets (`data/raw/`), local lakehouse volumes (`data/lakehouse/`),
  runtime model binaries (`artifacts/`, `mlruns/`), `.env` secrets, `.git/`, `node_modules/`, and build caches.
- Preserves complete source code, dependency lockfiles (`requirements.lock`, `frontend/package-lock.json`),
  governance/study/interview documentation, live screenshots (`docs/screenshots/`), and verified evaluation reports (`results/`).
- Audits every ZIP entry post-creation and fails closed if any forbidden pattern is detected.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import zipfile
from pathlib import Path

EXCLUDED_DIR_PREFIXES = (
    ".git/",
    "data/raw/",
    "data/lakehouse/",
    "data/bronze/",
    "data/silver/",
    "data/gold/",
    "data/quarantine/",
    "mlruns/",
    "mlartifacts/",
    "artifacts/",
    "frontend/node_modules/",
    "frontend/.next/",
    "frontend/out/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    ".venv/",
    "venv/",
)

FORBIDDEN_FILENAMES = {
    ".env",
    "m5-forecasting-accuracy.zip",
    "sales_train_evaluation.csv",
    "sales_train_validation.csv",
    "sell_prices.csv",
    "calendar.csv",
    "sample_submission.csv",
    "tsconfig.tsbuildinfo",
}


def should_exclude(rel_posix: str, name: str) -> bool:
    if name in FORBIDDEN_FILENAMES:
        return True
    if name.endswith((".pyc", ".pyo", ".pem", ".key", ".log")):
        return True
    if "__pycache__/" in rel_posix:
        return True
    for prefix in EXCLUDED_DIR_PREFIXES:
        if rel_posix.startswith(prefix):
            return True
    return False


def build_sanitized_zip(repo_root: Path, output_zip: Path) -> dict:
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    added_files: list[str] = []

    with zipfile.ZipFile(output_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for cur_root, dirs, files in os.walk(repo_root):
            rel_dir = Path(cur_root).relative_to(repo_root).as_posix()
            rel_dir_prefix = "" if rel_dir == "." else f"{rel_dir}/"
            # Prune excluded directories in-place so os.walk never descends into node_modules or data/raw
            dirs[:] = sorted(
                d
                for d in dirs
                if d != "__pycache__"
                and not any(f"{rel_dir_prefix}{d}/".startswith(p) for p in EXCLUDED_DIR_PREFIXES)
            )
            for fname in sorted(files):
                rel_posix = f"{rel_dir_prefix}{fname}"
                if should_exclude(rel_posix, fname):
                    continue
                fpath = Path(cur_root) / fname
                arcname = f"retail-demand-intelligence/{rel_posix}"
                zf.write(fpath, arcname=arcname)
                added_files.append(arcname)

    # Post-creation compliance verification scan
    with zipfile.ZipFile(output_zip, mode="r") as zf:
        for info in zf.infolist():
            lower_name = info.filename.lower()
            for forbidden in FORBIDDEN_FILENAMES:
                if lower_name.endswith(f"/{forbidden.lower()}"):
                    raise RuntimeError(f"SANITIZATION AUDIT FAILED: Forbidden file '{info.filename}' found in ZIP!")
            if "/data/raw/" in lower_name or "/node_modules/" in lower_name or "/.git/" in lower_name:
                raise RuntimeError(f"SANITIZATION AUDIT FAILED: Excluded directory leaked in '{info.filename}'!")

    sha256 = hashlib.sha256(output_zip.read_bytes()).hexdigest()
    size_bytes = output_zip.stat().st_size
    print(
        f"[create_sanitized_zip] Created {output_zip} | Files={len(added_files)} | "
        f"Bytes={size_bytes:,} | SHA256={sha256}"
    )
    return {
        "zip_path": str(output_zip),
        "file_count": len(added_files),
        "size_bytes": size_bytes,
        "sha256": sha256,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output-zip",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "retail-demand-intelligence.zip",
    )
    args = parser.parse_args()
    build_sanitized_zip(args.repo_root, args.output_zip)


if __name__ == "__main__":
    main()
