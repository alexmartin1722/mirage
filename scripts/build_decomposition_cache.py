#!/usr/bin/env python3
"""Decompose every prediction sentence once, for reuse by every metric.

The drivers otherwise decompose live on each invocation, so CiteF1 and InfoF1 --
and the reference and collection settings of each -- would each generate their
own claims. Temperature-zero decomposition still drifts in wording, which would
confound any comparison between those runs with a decomposition difference. This
builds one artifact keyed by exact sentence text so every run consumes byte
identical claims.

Identity fallbacks are never cached: a truncated or unparseable response must
surface as a build failure rather than silently becoming "the sentence itself".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

def _repo_root() -> "Path":
    """Repo root, found by marker rather than by depth.

    This script may be invoked from anywhere, so locating the repo by a fixed
    parents[N] hop is fragile; find it by marker files instead.
    """
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").exists() and (candidate / "mirage").is_dir():
            return candidate
    return here.parents[1]


REPO = _repo_root()
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mirage.decomposition import (  # noqa: E402
    DECOMPOSITION_RESPONSE_PARSER,
    decompose_claims_per_sentence,
)
from mirage.prompts import DECOMP_PROMPT  # noqa: E402


SCHEMA = "mirage-prediction-decomposition-cache-v1"


class CacheError(RuntimeError):
    """The artifact cannot be built without silently degrading a decomposition."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=1, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def collect_sentences(prediction_paths: list[Path]) -> tuple[dict[str, str], dict[str, Any]]:
    """Map sentence SHA-256 to its exact text, plus per-file coverage counts."""
    unique: dict[str, str] = {}
    occurrences = 0
    per_file: dict[str, int] = {}
    for path in prediction_paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise CacheError(f"could not read prediction {path}: {error}") from error
        count = 0
        for topic_id, record in sorted(payload.items()):
            if not isinstance(record, dict):
                raise CacheError(f"{path}:{topic_id} is not a prediction object")
            for raw in record.get("sentences") or []:
                text = raw if isinstance(raw, str) else str(raw.get("text", ""))
                if not text.strip():
                    continue
                occurrences += 1
                count += 1
                digest = sha256_text(text)
                previous = unique.setdefault(digest, text)
                if previous != text:
                    raise CacheError(f"SHA-256 collision for prediction sentence in {path}")
        per_file[path.name] = count
    return unique, {"sentence_occurrences": occurrences, "per_file": per_file}


def build(args: argparse.Namespace) -> int:
    prediction_paths = sorted(Path(args.predictions_dir).glob("*.json"))
    if not prediction_paths:
        raise CacheError(f"no prediction files under {args.predictions_dir}")
    unique, coverage = collect_sentences(prediction_paths)

    configuration = {
        "api_model": args.api_model,
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "decontextualize": False,
        "prompt_text": DECOMP_PROMPT,
        "prompt_sha256": sha256_text(DECOMP_PROMPT),
        "response_parser": DECOMPOSITION_RESPONSE_PARSER,
        "keyed_by": "sha256_of_exact_sentence_text",
        "identity_fallbacks_cached": False,
    }
    artifact: dict[str, Any] = {
        "schema_version": SCHEMA,
        "created_by": "scripts/build_decomposition_cache.py",
        "configuration": configuration,
        "configuration_sha256": sha256_text(
            json.dumps(configuration, sort_keys=True, ensure_ascii=False)
        ),
        "inputs": {
            "predictions_dir": str(Path(args.predictions_dir).resolve()),
            "files": [
                {"name": p.name, "sha256": sha256_file(p)} for p in prediction_paths
            ],
        },
        "entries": {},
        "coverage": dict(coverage),
        "status": "running",
    }

    output = Path(args.output)
    if args.resume and output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous.get("configuration_sha256") != artifact["configuration_sha256"]:
            raise CacheError("cannot resume: decomposition configuration changed")
        artifact["entries"] = {
            digest: entry
            for digest, entry in (previous.get("entries") or {}).items()
            if digest in unique
        }

    pending = [d for d in sorted(unique) if d not in artifact["entries"]]
    print(
        f"unique sentences {len(unique)}; cached {len(artifact['entries'])}; "
        f"to decompose {len(pending)}",
        flush=True,
    )

    def checkpoint(status: str) -> None:
        artifact["status"] = status
        artifact["coverage"]["sentences_selected"] = len(unique)
        artifact["coverage"]["sentences_cached"] = len(artifact["entries"])
        artifact["coverage"]["sentences_remaining"] = len(unique) - len(artifact["entries"])
        atomic_write(output, artifact)

    started = time.monotonic()
    for round_index in range(args.max_rounds):
        if not pending:
            break
        failures: list[str] = []
        for start in range(0, len(pending), args.checkpoint_size):
            batch = pending[start:start + args.checkpoint_size]
            sentences = [unique[d] for d in batch]
            claims, metadata = decompose_claims_per_sentence(
                sentences,
                [[s] for s in sentences],
                api_base=args.api_base,
                api_model=args.api_model,
                temperature=0.0,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
                return_metadata=True,
                prompt_text=DECOMP_PROMPT,
            )
            metadata = metadata or [None] * len(batch)
            for digest, sentence, produced, meta in zip(batch, sentences, claims, metadata):
                record = meta if isinstance(meta, dict) else {}
                # An identity fallback means the model or the parser failed. It
                # must not enter the artifact, or every consumer would silently
                # verify the whole sentence instead of its claims.
                if record.get("identity_fallback"):
                    failures.append(digest)
                    continue
                artifact["entries"][digest] = {
                    "sentence": sentence,
                    "sentence_sha256": digest,
                    "claims": [str(c) for c in produced],
                    "status": str(record.get("status") or "parsed"),
                    "attempts": int(record.get("attempts") or 1),
                    "identity_output": bool(record.get("identity_output", False)),
                }
            checkpoint("running")
            print(
                f"round {round_index + 1}: cached {len(artifact['entries'])}/{len(unique)}"
                f"  failures this round {len(failures)}",
                flush=True,
            )
            if time.monotonic() - started > args.max_elapsed_seconds:
                checkpoint("running")
                raise CacheError("exceeded the invocation budget; rerun with --resume")
        pending = failures
    if pending:
        checkpoint("failed")
        raise CacheError(
            f"{len(pending)} sentence(s) never produced a parsed decomposition; "
            f"first: {unique[pending[0]][:120]!r}"
        )

    multi = sum(1 for e in artifact["entries"].values() if len(e["claims"]) > 1)
    artifact["coverage"]["sentences_split_into_multiple_claims"] = multi
    artifact["coverage"]["total_claims"] = sum(
        len(e["claims"]) for e in artifact["entries"].values()
    )
    checkpoint("complete")
    art = json.loads(output.read_text(encoding="utf-8"))
    art["artifact_sha256"] = sha256_text(json.dumps(art, sort_keys=True, ensure_ascii=False))
    atomic_write(output, art)
    print(
        f"complete: {output} ({len(artifact['entries'])} sentences, "
        f"{artifact['coverage']['total_claims']} claims, {multi} split)",
        flush=True,
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", default="data/ragtime/predictions")
    parser.add_argument("--output", required=True)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--api-model", default="qwen-27b")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--checkpoint-size", type=int, default=256)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--max-elapsed-seconds", type=float, default=72000)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        raise SystemExit(build(parse_args()))
    except CacheError as error:
        raise SystemExit(f"ERROR: {error}")
