"""Build and validate a disk-backed, chronological FraudGuard dataset cache.

Run inside the Airflow container:
    python scripts/prepared_data_cache.py build
    python scripts/prepared_data_cache.py validate

The cache is written to FRAUDGUARD_CACHE_DIR, defaulting to
<project>/data/prepared_cache. In Docker, mount a writable named volume at
/opt/airflow/project/prepared_cache and set FRAUDGUARD_CACHE_DIR accordingly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRANSACTION_PATH = PROJECT_ROOT / "data" / "raw" / "train_transaction.csv"
IDENTITY_PATH = PROJECT_ROOT / "data" / "raw" / "train_identity.csv"
FEATURE_PATH = PROJECT_ROOT / "docs" / "validated_selected_features.csv"

TIME_COLUMN = "TransactionDT"
TARGET_COLUMN = "isFraud"
JOIN_COLUMN = "TransactionID"

CHUNK_SIZE = int(os.getenv("FRAUDGUARD_CACHE_CHUNK_SIZE", "100000"))
CACHE_ROOT = Path(
    os.getenv(
        "FRAUDGUARD_CACHE_DIR",
        str(PROJECT_ROOT / "data" / "prepared_cache"),
    )
)
CACHE_FORMAT_VERSION = 1
SPLIT_NAMES = ("train", "validation", "test")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("fraudguard.prepared_data_cache")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_feature_names() -> list[str]:
    if not FEATURE_PATH.is_file() or FEATURE_PATH.stat().st_size == 0:
        raise FileNotFoundError(f"Feature manifest missing or empty: {FEATURE_PATH}")

    manifest = pd.read_csv(FEATURE_PATH, usecols=["feature"])
    if manifest["feature"].isna().any():
        raise ValueError("Feature manifest contains missing feature names.")

    names = manifest["feature"].astype(str).tolist()
    if not names or any(not name.strip() for name in names):
        raise ValueError("Feature manifest is empty or contains blank names.")
    if len(names) != len(set(names)):
        raise ValueError("Feature manifest contains duplicate feature names.")
    return names


def discover_columns(feature_names: list[str]) -> tuple[list[str], list[str]]:
    transaction_columns = set(pd.read_csv(TRANSACTION_PATH, nrows=0).columns)
    identity_columns = set(pd.read_csv(IDENTITY_PATH, nrows=0).columns)

    required_transaction = {JOIN_COLUMN, TIME_COLUMN, TARGET_COLUMN}
    missing_transaction = required_transaction - transaction_columns
    if missing_transaction:
        raise ValueError(
            f"Transaction CSV is missing required columns: "
            f"{sorted(missing_transaction)}"
        )

    if JOIN_COLUMN not in identity_columns:
        raise ValueError(f"Identity CSV is missing {JOIN_COLUMN}.")

    missing_features = set(feature_names) - transaction_columns - identity_columns
    if missing_features:
        raise ValueError(
            f"Selected features missing from both datasets: "
            f"{sorted(missing_features)}"
        )

    transaction_features = {
        name for name in feature_names if name in transaction_columns
    }
    identity_features = {
        name
        for name in feature_names
        if name in identity_columns and name not in transaction_columns
    }

    transaction_usecols = sorted(
        required_transaction | transaction_features
    )
    identity_usecols = sorted({JOIN_COLUMN} | identity_features)
    return transaction_usecols, identity_usecols


def count_transaction_rows() -> int:
    """Count records using a narrow, chunked read; avoids loading feature data."""
    rows = 0
    for chunk in pd.read_csv(
        TRANSACTION_PATH,
        usecols=[JOIN_COLUMN],
        chunksize=CHUNK_SIZE,
    ):
        rows += len(chunk)
    if rows == 0:
        raise ValueError("Transaction CSV contains no records.")
    return rows


def calculate_boundaries(total_rows: int) -> dict[str, dict[str, int]]:
    train_end = int(total_rows * 0.70)
    validation_end = int(total_rows * 0.85)
    return {
        "train": {"start": 0, "end": train_end},
        "validation": {"start": train_end, "end": validation_end},
        "test": {"start": validation_end, "end": total_rows},
    }


def make_cache_identity(
    transaction_hash: str,
    identity_hash: str,
    feature_hash: str,
) -> str:
    identity = {
        "format_version": CACHE_FORMAT_VERSION,
        "transaction_sha256": transaction_hash,
        "identity_sha256": identity_hash,
        "feature_manifest_sha256": feature_hash,
    }
    encoded = json.dumps(identity, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]



def discover_arrow_schema(
    transaction_usecols: list[str],
    identity_usecols: list[str],
    identity_df: pd.DataFrame,
) -> pa.Schema:
    """Discover a stable Arrow schema across all merged CSV chunks."""
    unified_schema: pa.Schema | None = None

    for chunk_number, transaction_chunk in enumerate(
        pd.read_csv(
            TRANSACTION_PATH,
            usecols=transaction_usecols,
            chunksize=CHUNK_SIZE,
        ),
        start=1,
    ):
        merged = transaction_chunk.merge(
            identity_df,
            on=JOIN_COLUMN,
            how="left",
            validate="one_to_one",
            sort=False,
        )

        table = pa.Table.from_pandas(merged, preserve_index=False)

        if unified_schema is None:
            unified_schema = table.schema
        else:
            try:
                unified_schema = pa.unify_schemas(
                    [unified_schema, table.schema]
                )
            except pa.ArrowInvalid as exc:
                raise TypeError(
                    f"Incompatible Arrow schema in chunk {chunk_number}: {exc}"
                ) from exc

        del merged, transaction_chunk, table

    if unified_schema is None:
        raise ValueError("Could not discover an Arrow schema: no data chunks.")

    logger.info("Unified Arrow schema discovered: %d columns", len(unified_schema))
    return unified_schema


def _write_frame(
    frame: pd.DataFrame,
    split_name: str,
    writers: dict[str, pq.ParquetWriter],
    output_dir: Path,
    schema: pa.Schema,
) -> None:
    if frame.empty:
        return

    table = pa.Table.from_pandas(frame, preserve_index=False)

    # Cast every chunk to the schema discovered across the complete dataset.
    table = table.cast(schema)

    writer = writers.get(split_name)

    if writer is None:
        writer = pq.ParquetWriter(
            output_dir / f"{split_name}.parquet",
            schema,
            compression="zstd",
            use_dictionary=True,
        )
        writers[split_name] = writer

    writer.write_table(table, row_group_size=CHUNK_SIZE)



def build_cache(force: bool = False) -> Path:
    for path in (TRANSACTION_PATH, IDENTITY_PATH, FEATURE_PATH):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required input missing or empty: {path}")

    if CHUNK_SIZE <= 0:
        raise ValueError("FRAUDGUARD_CACHE_CHUNK_SIZE must be positive.")

    logger.info("Fingerprinting source files...")
    transaction_hash = sha256_file(TRANSACTION_PATH)
    identity_hash = sha256_file(IDENTITY_PATH)
    feature_hash = sha256_file(FEATURE_PATH)
    feature_names = read_feature_names()

    cache_key = make_cache_identity(
        transaction_hash, identity_hash, feature_hash
    )
    final_dir = CACHE_ROOT / cache_key

    if final_dir.exists() and not force:
        validate_cache(final_dir)
        logger.info("Valid cache already exists: %s", final_dir)
        return final_dir

    if final_dir.exists() and force:
        raise FileExistsError(
            f"Cache already exists at {final_dir}. It will not be overwritten "
            "automatically; remove that specific cache directory deliberately "
            "if a forced rebuild is required."
        )

    transaction_usecols, identity_usecols = discover_columns(feature_names)

    logger.info("Counting transaction rows...")
    total_rows = count_transaction_rows()
    boundaries = calculate_boundaries(total_rows)
    expected_rows = {
        name: bounds["end"] - bounds["start"]
        for name, bounds in boundaries.items()
    }

    logger.info(
        "Rows=%d; split sizes=%s; chunk size=%d",
        total_rows,
        expected_rows,
        CHUNK_SIZE,
    )

    logger.info("Loading identity lookup...")
    identity_df = pd.read_csv(
        IDENTITY_PATH,
        usecols=identity_usecols,
    )
    if identity_df[JOIN_COLUMN].duplicated().any():
        raise ValueError("Duplicate TransactionIDs in identity data.")

    logger.info("Discovering stable Arrow schema...")
    arrow_schema = discover_arrow_schema(
        transaction_usecols,
        identity_usecols,
        identity_df,
    )

    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{cache_key}.building-", dir=CACHE_ROOT)
    )

    writers: dict[str, pq.ParquetWriter] = {}
    observed_rows = {name: 0 for name in SPLIT_NAMES}
    global_offset = 0
    previous_transaction_dt: Any = None
    seen_transaction_ids: set[Any] = set()
    expected_dtypes: dict[str, str] | None = None

    try:
        for chunk_number, transaction_chunk in enumerate(
            pd.read_csv(
                TRANSACTION_PATH,
                usecols=transaction_usecols,
                chunksize=CHUNK_SIZE,
            ),
            start=1,
        ):
            if transaction_chunk[JOIN_COLUMN].isna().any():
                raise ValueError("Transaction data contains missing TransactionIDs.")

            if transaction_chunk[JOIN_COLUMN].duplicated().any():
                raise ValueError("Duplicate TransactionIDs within transaction chunk.")

            current_ids = set(transaction_chunk[JOIN_COLUMN].tolist())
            if seen_transaction_ids.intersection(current_ids):
                raise ValueError("Duplicate TransactionIDs across transaction chunks.")
            seen_transaction_ids.update(current_ids)

            times = transaction_chunk[TIME_COLUMN]
            if times.isna().any():
                raise ValueError(f"{TIME_COLUMN} contains missing values.")
            if not times.is_monotonic_increasing:
                raise ValueError(
                    f"{TIME_COLUMN} is not monotonic within chunk {chunk_number}."
                )
            if (
                previous_transaction_dt is not None
                and times.iloc[0] < previous_transaction_dt
            ):
                raise ValueError(
                    f"{TIME_COLUMN} ordering breaks between chunks at "
                    f"chunk {chunk_number}."
                )
            previous_transaction_dt = times.iloc[-1]

            merged = transaction_chunk.merge(
                identity_df,
                on=JOIN_COLUMN,
                how="left",
                validate="one_to_one",
                sort=False,
            )

            if len(merged) != len(transaction_chunk):
                raise AssertionError("Identity merge changed transaction row count.")

            if expected_dtypes is None:
                expected_dtypes = merged[feature_names].dtypes.astype(str).to_dict()
            else:
                actual_dtypes = merged[feature_names].dtypes.astype(str).to_dict()
                if actual_dtypes != expected_dtypes:
                    changes = {
                        name: (expected_dtypes[name], actual_dtypes[name])
                        for name in feature_names
                        if expected_dtypes[name] != actual_dtypes[name]
                    }
                    raise TypeError(f"Merged chunk dtype mismatch: {changes}")

            chunk_start = global_offset
            chunk_end = chunk_start + len(merged)

            for split_name, bounds in boundaries.items():
                overlap_start = max(chunk_start, bounds["start"])
                overlap_end = min(chunk_end, bounds["end"])
                if overlap_start >= overlap_end:
                    continue

                local_start = overlap_start - chunk_start
                local_end = overlap_end - chunk_start
                split_frame = merged.iloc[local_start:local_end]

                _write_frame(
                    split_frame,
                    split_name,
                    writers,
                    temp_dir,
                    arrow_schema,
                )
                observed_rows[split_name] += len(split_frame)

            global_offset = chunk_end

            if chunk_number % 5 == 0:
                logger.info(
                    "Processed %d rows; split rows so far=%s",
                    global_offset,
                    observed_rows,
                )

            del merged, transaction_chunk

        if global_offset != total_rows:
            raise AssertionError(
                f"Second pass read {global_offset} rows; first pass counted "
                f"{total_rows}."
            )

        for writer in writers.values():
            writer.close()
        writers.clear()

        if observed_rows != expected_rows:
            raise AssertionError(
                f"Split row counts differ: expected={expected_rows}, "
                f"observed={observed_rows}"
            )

        for split_name in SPLIT_NAMES:
            path = temp_dir / f"{split_name}.parquet"
            if not path.is_file():
                raise AssertionError(f"Missing Parquet output: {path}")
            parquet_rows = pq.ParquetFile(path).metadata.num_rows
            if parquet_rows != expected_rows[split_name]:
                raise AssertionError(
                    f"{split_name} Parquet row count {parquet_rows} != "
                    f"{expected_rows[split_name]}"
                )

        metadata = {
            "cache_format_version": CACHE_FORMAT_VERSION,
            "cache_key": cache_key,
            "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "source_files": {
                "train_transaction.csv": {
                    "sha256": transaction_hash,
                    "bytes": TRANSACTION_PATH.stat().st_size,
                },
                "train_identity.csv": {
                    "sha256": identity_hash,
                    "bytes": IDENTITY_PATH.stat().st_size,
                },
                "validated_selected_features.csv": {
                    "sha256": feature_hash,
                    "bytes": FEATURE_PATH.stat().st_size,
                },
            },
            "versions": {
                "python": __import__("sys").version.split()[0],
                "pandas": pd.__version__,
                "pyarrow": pa.__version__,
            },
            "columns": {
                "join": JOIN_COLUMN,
                "time": TIME_COLUMN,
                "target": TARGET_COLUMN,
                "features": feature_names,
                "feature_dtypes": expected_dtypes,
            },
            "total_rows": total_rows,
            "split_strategy": "chronological_70_15_15",
            "boundaries": boundaries,
            "split_rows": observed_rows,
            "parquet": {
                f"{name}.parquet": {
                    "rows": expected_rows[name],
                    "bytes": (temp_dir / f"{name}.parquet").stat().st_size,
                }
                for name in SPLIT_NAMES
            },
        }

        metadata_path = temp_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        # Validate the temporary build before publishing it.
        validate_cache(temp_dir, expected_cache_key=cache_key)

        # Publish by renaming a completed directory on the same filesystem.
        temp_dir.rename(final_dir)
        logger.info("Prepared-data cache published: %s", final_dir)
        return final_dir

    except Exception:
        for writer in writers.values():
            try:
                writer.close()
            except Exception:
                pass
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def validate_cache(
    cache_dir: Path | str,
    expected_cache_key: str | None = None,
) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    metadata_path = cache_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Cache metadata missing: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if metadata.get("cache_format_version") != CACHE_FORMAT_VERSION:
        raise ValueError("Unsupported cache format version.")

    if expected_cache_key and metadata.get("cache_key") != expected_cache_key:
        raise ValueError("Cache key does not match expected source fingerprint.")

    if cache_dir.name != metadata.get("cache_key") and not cache_dir.name.startswith("."):
        raise ValueError("Cache directory name does not match metadata cache key.")

    for split_name in SPLIT_NAMES:
        path = cache_dir / f"{split_name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing cache split: {path}")

        parquet_file = pq.ParquetFile(path)
        expected = metadata["split_rows"][split_name]
        actual = parquet_file.metadata.num_rows
        if actual != expected:
            raise ValueError(
                f"{split_name} row count mismatch: expected={expected}, actual={actual}"
            )

    if sum(metadata["split_rows"].values()) != metadata["total_rows"]:
        raise ValueError("Cached split counts do not sum to total rows.")

    return metadata


def current_cache_path() -> Path:
    feature_names = read_feature_names()
    del feature_names  # Manifest is validated; its fingerprint is authoritative.
    key = make_cache_identity(
        sha256_file(TRANSACTION_PATH),
        sha256_file(IDENTITY_PATH),
        sha256_file(FEATURE_PATH),
    )
    return CACHE_ROOT / key

def load_cached_splits(split_names: list[str]) -> dict[str, pd.DataFrame]:
    """Load only requested splits from a source-matched prepared cache."""
    if not split_names:
        raise ValueError("At least one split must be requested.")

    if len(split_names) != len(set(split_names)):
        raise ValueError("Duplicate split names requested.")

    invalid = set(split_names) - set(SPLIT_NAMES)
    if invalid:
        raise ValueError(f"Invalid split names: {sorted(invalid)}")

    cache_path = current_cache_path()
    metadata = validate_cache(cache_path)

    expected_columns = {
        JOIN_COLUMN,
        TIME_COLUMN,
        TARGET_COLUMN,
        *metadata["columns"]["features"],
    }

    frames = {}

    for split_name in split_names:
        path = cache_path / f"{split_name}.parquet"
        frame = pd.read_parquet(path)

        expected_rows = metadata["split_rows"][split_name]

        if len(frame) != expected_rows:
            raise ValueError(
                f"{split_name} row count mismatch: "
                f"expected={expected_rows}, actual={len(frame)}"
            )

        missing_columns = expected_columns - set(frame.columns)

        if missing_columns:
            raise ValueError(
                f"{split_name} is missing columns: "
                f"{sorted(missing_columns)}"
            )

        if not frame.columns.is_unique:
            raise ValueError(
                f"{split_name} contains duplicate columns."
            )

        frames[split_name] = frame

    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("build", "validate"),
        help="Build the cache or validate the current source-matched cache.",
    )
    args = parser.parse_args()

    if args.command == "build":
        cache_path = build_cache()
        print(cache_path)
    else:
        cache_path = current_cache_path()
        metadata = validate_cache(cache_path)
        print(
            json.dumps(
                {
                    "status": "valid",
                    "cache_path": str(cache_path),
                    "cache_key": metadata["cache_key"],
                    "split_rows": metadata["split_rows"],
                    "versions": metadata["versions"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
