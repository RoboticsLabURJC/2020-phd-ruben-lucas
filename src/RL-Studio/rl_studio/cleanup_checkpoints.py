#!/usr/bin/env python3
"""Clean up intermediate RL checkpoint files while keeping best and latest models."""

import argparse
import os
import re
from pathlib import Path
from typing import Tuple

DEFAULT_CHECKPOINTS_DIR = "/home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/checkpoints"
PROTECTED_NAMES = {"best_model.zip", "best_mode.zip"}
STEP_PATTERN = re.compile(r"(\d+)_steps")


def model_sort_key(file_path: Path) -> Tuple[int, float]:
    """Sort key prioritizing parsed step count, then modification time."""
    match = STEP_PATTERN.search(file_path.name)
    steps = int(match.group(1)) if match else -1
    return (steps, file_path.stat().st_mtime)


def cleanup_checkpoints(root_dir: Path, dry_run: bool = False) -> Tuple[int, int, int]:
    """Delete intermediate checkpoints in each directory under root_dir.

    Keeps any file named 'best_model.zip' or 'best_mode.zip' and the last
    model (highest step count / newest mtime) in each directory.

    Returns:
        Tuple of (files_deleted, files_kept, bytes_freed).
    """
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {root_dir}")

    files_deleted = 0
    files_kept = 0
    bytes_freed = 0

    for dirpath, _, filenames in os.walk(root_dir):
        if not filenames:
            continue

        current_dir = Path(dirpath)
        all_files = [current_dir / name for name in filenames if (current_dir / name).is_file()]
        if not all_files:
            continue

        protected = {f for f in all_files if f.name in PROTECTED_NAMES}
        candidates = [f for f in all_files if f not in protected]

        if candidates:
            last_model = max(candidates, key=model_sort_key)
            protected.add(last_model)

        files_kept += len(protected)

        for file_path in all_files:
            if file_path in protected:
                continue
            size = file_path.stat().st_size
            if dry_run:
                print(f"[DRY-RUN] Would delete: {file_path}")
            else:
                file_path.unlink()
            files_deleted += 1
            bytes_freed += size

    return files_deleted, files_kept, bytes_freed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Delete intermediate checkpoints while keeping best_model.zip/best_mode.zip and the last model in each folder."
    )
    parser.add_argument(
        "folder",
        nargs="?",
        default=DEFAULT_CHECKPOINTS_DIR,
        help=f"Target checkpoints directory (default: {DEFAULT_CHECKPOINTS_DIR})",
    )
    parser.add_argument(
        "--dry-run",
        "-n",
        action="store_true",
        help="Show what would be deleted without removing any files.",
    )
    args = parser.parse_args()

    target = Path(args.folder).expanduser().resolve()
    deleted, kept, freed = cleanup_checkpoints(target, dry_run=args.dry_run)
    freed_mb = freed / (1024 * 1024)
    freed_gb = freed / (1024 * 1024 * 1024)
    action = "Would delete" if args.dry_run else "Deleted"
    print(f"Target: {target}")
    print(f"{action} {deleted} files ({freed_mb:.2f} MB / {freed_gb:.2f} GB); kept {kept} files.")


if __name__ == "__main__":
    main()
