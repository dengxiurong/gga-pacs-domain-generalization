"""Build or execute a PACS experiment recipe using the integrated training CLI."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def build_command(
    method: str, recipe: dict[str, Any], seed: int, data_dir: Path
) -> list[str]:
    """Return a CLI command without performing training."""
    command = [
        sys.executable,
        str(ROOT / "train_all.py"),
        f"pacs_{method}_seed{seed}",
        "--data_dir",
        str(data_dir),
        "--seed",
        str(seed),
    ]
    for key, value in recipe.items():
        if key == "deterministic":
            if value:
                command.append("--deterministic")
        else:
            command.extend((f"--{key}", str(value)))
    return command


def main() -> None:
    """Preview a stored recipe or run it after explicit opt-in."""
    recipes = json.loads((ROOT / "configs/pacs_r18.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=sorted(recipes))
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    command = build_command(
        args.method, recipes[args.method], args.seed, args.data_dir.resolve()
    )
    print(shlex.join(command), flush=True)
    if args.execute:
        if not (args.data_dir / "PACS").is_dir():
            parser.error("--data-dir must contain the PACS directory")
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
