"""Validate committed notebook syntax and labeling table structure without private data."""

from __future__ import annotations

import ast
import csv
import sys
from pathlib import Path

import nbformat
from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "보행불편_라벨링.csv": [
        "image_name", "obstacle", "surface_condition", "location",
        "visual_evidence", "possible_impact", "limitation",
    ],
    "실험기록.csv": [
        "date", "model", "checkpoint_or_adapter", "prompt_version", "image_name",
        "observed_issue", "visual_evidence_correct", "impact_reasonable",
        "unsupported_claims", "notes",
    ],
}


def main() -> int:
    errors: list[str] = []
    notebooks = sorted(ROOT.glob("*.ipynb"))
    if not notebooks:
        errors.append("No project notebook found in the repository root.")
    transformer = TransformerManager()
    for path in notebooks:
        try:
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            for number, cell in enumerate(notebook.cells, start=1):
                if cell.cell_type != "code":
                    continue
                ast.parse(transformer.transform_cell(cell.source), filename=f"{path.name}:cell{number}")
                if cell.outputs or cell.execution_count is not None:
                    errors.append(f"{path.name}: cell {number}: clear execution outputs before committing.")
            print(f"OK notebook: {path.name}")
        except (ValueError, SyntaxError, nbformat.ValidationError, OSError) as exc:
            errors.append(f"{path.name}: {exc}")

    for filename, expected in TABLES.items():
        try:
            with (ROOT / filename).open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, strict=True)
                if reader.fieldnames != expected:
                    errors.append(f"{filename}: unexpected column names or order.")
                    continue
                count = 0
                for row in reader:
                    count += 1
                    if None in row or any(value is None for value in row.values()):
                        errors.append(f"{filename}: line {reader.line_num}: wrong field count.")
                    elif not row["image_name"].strip():
                        errors.append(f"{filename}: line {reader.line_num}: image_name is required.")
            print(f"OK CSV: {filename}, {count} rows (empty templates are allowed)")
        except (OSError, UnicodeError, csv.Error) as exc:
            errors.append(f"{filename}: {exc}")

    python_files = sorted(
        path
        for folder in ("src", "scripts", "tests")
        for path in (ROOT / folder).rglob("*.py")
    )
    for path in python_files:
        try:
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except (OSError, UnicodeError, SyntaxError) as exc:
            errors.append(str(exc))
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
