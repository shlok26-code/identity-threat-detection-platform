"""Small, non-destructive LANL gzip and format preflight. Does NOT verify full archive CRC."""
import argparse
import csv
import json
from pathlib import Path
from identity_threat.external.lanl_parser import open_text


def check_file(path: str | Path, n_fields: int, max_rows: int = 10) -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing required dataset file: {p}")
    if p.stat().st_size == 0:
        raise ValueError(f"Empty dataset file: {p}")
    if p.suffix not in ('.gz', '.txt'):
        raise ValueError(f"Expected .gz or .txt: {p}")
    inspected, last = 0, -1
    try:
        with open_text(p) as f:
            for line_number, row in enumerate(csv.reader(f), start=1):
                if not row or row[0].startswith('#'):
                    continue
                if len(row) != n_fields:
                    raise ValueError(f"{p} line {line_number}: expected {n_fields} fields; got {len(row)}")
                try:
                    second = int(row[0])
                except ValueError as e:
                    raise ValueError(f"{p} line {line_number}: elapsed timestamp not an integer") from e
                if second < 0 or second < last:
                    raise ValueError(f"{p} line {line_number}: negative or out-of-order timestamp")
                last = second
                inspected += 1
                if inspected >= max_rows:
                    break
    except (OSError, EOFError) as e:
        raise ValueError(f"Cannot read gzip/text archive {p}: {e}") from e
    if not inspected:
        raise ValueError(f"No event rows found in {p}")
    return {"path": str(p), "bytes_on_disk": p.stat().st_size,
            "sampled_rows_checked": inspected, "first_rows_passed_schema": True,
            "full_archive_integrity_verified": False}


def main():
    parser = argparse.ArgumentParser(description='Check first records in downloaded LANL cyber1 files')
    parser.add_argument('--folder', default='data/external/lanl')
    args = parser.parse_args()
    folder = Path(args.folder)
    result = {name: check_file(folder / name, fields) for name, fields in
              (("auth.txt.gz", 9), ("redteam.txt.gz", 4))}
    print(json.dumps(result, indent=2))
    print('Preflight succeeded. Only the first records were read; this is NOT a full CRC or SHA-256 check.')


if __name__ == '__main__':
    main()
