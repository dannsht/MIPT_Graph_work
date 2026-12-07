"""Reversible, verified CSV partitions with bounded row memory."""

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory


VERSION = 1


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _local_file(directory, name, suffix):
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(suffix):
        raise ValueError(f"Invalid file name in CSV partition manifest: {name!r}")
    path = (directory / name).resolve()
    if path.parent != directory.resolve():
        raise ValueError(f"CSV partition path is outside the bundle: {name!r}")
    return path


def _temporary_destination(output):
    destination = Path(output).resolve()
    if destination.exists():
        raise ValueError(f"Choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination, TemporaryDirectory(prefix=".csv-partition-", dir=destination.parent)


def _publish(pending, destination):
    if not pending.resolve().is_relative_to(destination.parent) or destination.exists():
        raise ValueError(f"Cannot publish the CSV partition operation into {destination}")
    pending.rename(destination)


def _write_part(path, header, rows, limit):
    with path.open("wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, filename="") as zipped:
        with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow(header)
            count = 0
            for count, row in enumerate(rows, start=1):
                if len(row) != len(header):
                    raise ValueError(f"CSV row has {len(row)} values, expected {len(header)}")
                writer.writerow(row)
                if count == limit:
                    return count
            return count


def pack_csv(source, output, rows_per_part=100_000):
    """Pack one CSV file or the top-level CSV files of an export directory."""
    if type(rows_per_part) is not int or rows_per_part < 1:
        raise ValueError("rows_per_part must be a positive integer")
    source = Path(source).resolve()
    inputs = sorted(source.glob("*.csv")) if source.is_dir() else [source]
    if not inputs or any(not item.is_file() or item.suffix.lower() != ".csv" for item in inputs):
        raise ValueError("Input must be a CSV or a directory containing CSV files")
    output, temporary = _temporary_destination(output)
    manifest = {"schema": VERSION, "rows_per_part": rows_per_part, "tables": []}
    with temporary as workspace:
        pending = Path(workspace) / "bundle"
        pending.mkdir()
        for table_index, file in enumerate(inputs):
            with file.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader, None)
                if not header:
                    raise ValueError(f"CSV header is missing: {file}")
                table = {"name": file.name, "header": header, "rows": 0, "parts": []}
                while True:
                    part_name = f"table-{table_index:04d}-{len(table['parts']):06d}.csv.gz"
                    part = pending / part_name
                    count = _write_part(part, header, reader, rows_per_part)
                    if not count:
                        part.unlink()
                        break
                    table["parts"].append({"name": part_name, "rows": count, "sha256": _digest(part)})
                    table["rows"] += count
                    if count < rows_per_part:
                        break
                manifest["tables"].append(table)
        (pending / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        _publish(pending, output)
    return {"tables": len(manifest["tables"]), "rows": sum(row["rows"] for row in manifest["tables"])}


def restore_csv(bundle, output):
    """Restore the regular CSVs after checking part hashes, headers and row counts."""
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != VERSION:
        raise ValueError("Unsupported CSV partition bundle version")
    output, temporary = _temporary_destination(output)
    with temporary as workspace:
        pending = Path(workspace) / "csv"
        pending.mkdir()
        for table in manifest["tables"]:
            destination = _local_file(pending, table["name"], ".csv")
            with destination.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(table["header"])
                total = 0
                for descriptor in table["parts"]:
                    part = _local_file(bundle, descriptor["name"], ".csv.gz")
                    if _digest(part) != descriptor["sha256"]:
                        raise ValueError(f"Invalid checksum for {part.name}")
                    with gzip.open(part, "rt", encoding="utf-8", newline="") as data:
                        reader = csv.reader(data)
                        if next(reader, None) != table["header"]:
                            raise ValueError(f"Invalid CSV header in {part.name}")
                        count = 0
                        for row in reader:
                            if len(row) != len(table["header"]):
                                raise ValueError(f"Invalid row width in {part.name}")
                            writer.writerow(row)
                            count += 1
                    if count != descriptor["rows"]:
                        raise ValueError(f"Invalid CSV record count in {part.name}")
                    total += count
                if total != table["rows"]:
                    raise ValueError(f"Invalid total row count for {table['name']}")
        _publish(pending, output)
    return {"tables": len(manifest["tables"]), "rows": sum(row["rows"] for row in manifest["tables"])}
