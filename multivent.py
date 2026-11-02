"""Helpers for evaluating on the microvent (and multivent-raw) reference format.

The microvent reference (``annotations/reference.json``) differs from the
wikivideo / MAGMaR reference that ``infof1.py`` and ``citef1.py`` were written
against:

wikivideo / MAGMaR (old)::

    {
      "<topic_id>": {
        "article": "<prose ground truth>",
        "claims_to_supporting_videos": {
          "<claim text>": {"supporting_videos": ["<video_id>", ...], ...}
        }
      }
    }

microvent (new)::

    {
      "version": "1.0",
      "topics": [
        {
          "topic_id": "<topic_id>",
          "article": "<prose>" | null,        # null for 14/23 topics
          "chunks": ["<chunk_id>", ...],
          "claims": [
            {"claim_id": "...", "text": "<claim text>",
             "evidence": {"<chunk_id>": ["video-text", "audio-speech", ...]}}
          ]
        }
      ]
    }

Two facts about the microvent schema drive the normalization below:

1. There is no separate prose ground truth. Where ``article`` is present it is
   *exactly* the gold claim texts concatenated with spaces; where it is null the
   claim set is the only ground truth. So we always build the reference context
   as ``" ".join(claim texts)`` -- this reproduces the real article where one
   exists and fills in the null ones identically.

2. The reference is chunk-keyed throughout: topic ``chunks`` lists and per-claim
   ``evidence`` keys are ``chunk_id`` strings (``f"{video_id}_{idx:04d}"``), the
   same identifiers prediction citations use. Videos are shipped as
   ``{chunk_id}.mp4`` inside ``videos/shard_*.tar``, so a chunk_id resolves to
   a single file with no catalog lookup. Reference-mode evaluation only needs
   the bare ``chunk_id`` strings; collection-mode evaluation needs real
   ``.mp4`` paths, which the bash driver extracts into ``$TMPDIR`` first.
"""

import os
import json
import logging
from collections import OrderedDict
from typing import Dict, List, Optional, Set, Tuple

from mirage.decomposition import decompose_claims_per_sentence

logger = logging.getLogger(__name__)


def _normalize_claim_set(key: str, topic_data: dict, claims: list) -> tuple:
    """Normalize a single claim set (topic or query-scoped) into the internal format.

    Returns ``(key, normalized_dict)``.
    """
    claims_to_chunks: "OrderedDict[str, List[str]]" = OrderedDict()
    chunks_to_claims: "OrderedDict[str, List[str]]" = OrderedDict()
    claim_texts: List[str] = []
    reference_claims: List[str] = []

    claims_to_modalities: "OrderedDict[str, set]" = OrderedDict()
    chunks_to_modalities: "OrderedDict[str, set]" = OrderedDict()

    for claim in claims:
        text = claim["text"]
        claim_texts.append(text)
        evidence = claim.get("evidence") or {}
        supporting_chunks = list(evidence.keys())

        if supporting_chunks:
            reference_claims.append(text)
            bucket = claims_to_chunks.setdefault(text, [])
            for chunk_id, modality_labels in evidence.items():
                if chunk_id not in bucket:
                    bucket.append(chunk_id)
                rev = chunks_to_claims.setdefault(chunk_id, [])
                if text not in rev:
                    rev.append(text)
                for label in (modality_labels or []):
                    claims_to_modalities.setdefault(text, set()).add(label)
                    chunks_to_modalities.setdefault(chunk_id, set()).add(label)

    article = topic_data.get("article")
    if not article:
        article = " ".join(claim_texts)

    structured_context = "; ".join(
        f"{chunk_id}: {' '.join(clist)}"
        for chunk_id, clist in chunks_to_claims.items()
    )

    return key, {
        "article": article,
        "structured_context": structured_context,
        "chunks": list(topic_data.get("chunks", [])),
        "reference_claims": reference_claims,
        "claims_to_chunks": claims_to_chunks,
        "chunks_to_claims": chunks_to_claims,
        "claims_to_modalities": {c: sorted(m) for c, m in claims_to_modalities.items()},
        "chunks_to_modalities": {c: sorted(m) for c, m in chunks_to_modalities.items()},
    }


def load_reference(path: str) -> "OrderedDict[str, dict]":
    """Load a microvent reference into a keyed dict.

    Supports two schemas:

    - **topics** (original): ``{"topics": [{"topic_id", "claims", ...}]}``
      Returns ``{topic_id: normalized}``.

    - **claim_sets** (QC'd): ``{"claim_sets": [{"topic": {...}, "claims": [...]}]}``
      When claims carry ``meta.query_id``, the dict is keyed by query_id
      (for query- and persona-scoped references where multiple claim sets
      share one topic). Otherwise keyed by topic_id.

    Each value has: ``article``, ``structured_context``, ``chunks``,
    ``reference_claims``, ``claims_to_chunks``, ``chunks_to_claims``,
    ``claims_to_modalities``, ``chunks_to_modalities``.
    """
    with open(path) as f:
        raw = json.load(f)

    reference: "OrderedDict[str, dict]" = OrderedDict()

    if isinstance(raw, dict) and "claim_sets" in raw:
        for cs in raw["claim_sets"]:
            topic_data = cs["topic"]
            claims = cs["claims"]
            topic_id = topic_data["topic_id"]

            per_query_key = None
            if claims and isinstance(claims[0].get("meta"), dict):
                meta = claims[0]["meta"]
                per_query_key = meta.get("query_id") or meta.get("persona_id")
                if per_query_key is not None:
                    per_query_key = str(per_query_key)

            key = per_query_key if per_query_key else topic_id
            _, normalized = _normalize_claim_set(key, topic_data, claims)
            reference[key] = normalized
    else:
        topics = raw["topics"] if isinstance(raw, dict) and "topics" in raw else raw
        for topic in topics:
            topic_id = topic["topic_id"]
            _, normalized = _normalize_claim_set(topic_id, topic, topic["claims"])
            reference[topic_id] = normalized

    return reference


def load_query_to_persona(path: str) -> Dict[str, str]:
    """Read ``annotations/queries.jsonl`` into ``{query_id: persona_id}``.

    Persona-granularity references key their claim sets by ``persona_id``, which
    is neither a ``topic_id`` nor a ``query_id``. Several queries share one
    persona, so this is many-to-one by design: every query of a persona is
    scored against that persona's claims.
    """
    mapping: Dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            persona = row.get("persona")
            if isinstance(persona, dict) and persona.get("persona_id") is not None:
                mapping[str(row["query_id"])] = str(persona["persona_id"])
    return mapping


def resolve_reference_key(reference, query_id, topic_id=None, persona_id=None):
    """Return the key a query's claim set lives under, or None.

    References come keyed by ``topic_id`` (query/event/video granularity), by
    ``query_id``, or by ``persona_id`` (persona granularity). Trying only the
    first two makes a persona reference resolve *nothing* while still producing
    a score -- an empty reference scores as zero recall rather than raising, so
    the failure is silent. Try all three.
    """
    for key in (topic_id, query_id, persona_id):
        if key is not None and key in reference:
            return key
    return None


def resolve_reference_entry(reference, query_id, topic_id=None, persona_id=None):
    """Find a query's claim set whatever the reference is keyed by.

    References come keyed by ``topic_id`` (query/event/video granularity),
    by ``query_id``, or by ``persona_id`` (persona granularity). Trying only the
    first two makes a persona reference resolve *nothing* while still returning
    a score -- an empty reference scores as zero recall rather than raising, so
    the failure is silent. Try all three.
    """
    key = resolve_reference_key(reference, query_id, topic_id, persona_id)
    return reference[key] if key is not None else None


def load_query_to_topic(path: str) -> Dict[str, str]:
    """Read ``annotations/queries.jsonl`` into ``{query_id: topic_id}``.

    microvent predictions are keyed by ``query_id`` (``"1"``..``"31"``) while the
    reference is keyed by ``topic_id``; several queries can share one topic.

    Handles both old flat format (``row["topic_id"]``) and new nested format
    (``row["topic"]["topic_id"]``).
    """
    mapping: Dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row["query_id"])
            if "topic_id" in row:
                mapping[qid] = row["topic_id"]
            elif "topic" in row and isinstance(row["topic"], dict):
                mapping[qid] = row["topic"]["topic_id"]
    return mapping


def parse_prediction_entry(entry):
    """Normalize one microvent prediction entry into per-sentence structures.

    The microvent prediction format keys each ``query_id`` to a list of
    ``{"text": <sentence>, "citations": [<chunk_id>...], "claims": [<str>...]}``.

    If ``claims`` is present on an entry, those pre-decomposed atomic claims are
    used directly.  Otherwise the sentence text is treated as a single claim
    (callers can decompose later via ``decompose_claims_per_sentence``).

    Returns ``(prediction_text, sentences, claims_per_sentence, citations_per_sentence, pre_decomposed_indices)``
    """
    sentences: List[str] = []
    claims_per_sentence: List[List[str]] = []
    citations_per_sentence: List[List[str]] = []
    pre_decomposed_indices: set = set()
    for i, sent in enumerate(entry):
        text = sent.get("text", "")
        sentences.append(text)
        if "claims" in sent and isinstance(sent["claims"], list) and sent["claims"]:
            raw = sent["claims"]
            normalized = [
                c.get("decontextualized_claim") or c.get("claim") or str(c)
                if isinstance(c, dict) else str(c)
                for c in raw
            ]
            claims_per_sentence.append(normalized)
            pre_decomposed_indices.add(i)
        else:
            claims_per_sentence.append([text])
        citations_per_sentence.append(list(sent.get("citations", [])))
    if pre_decomposed_indices:
        logger.info("Using pre-decomposed claims for %d/%d sentences",
                     len(pre_decomposed_indices), len(sentences))
    prediction_text = " ".join(sentences)
    return prediction_text, sentences, claims_per_sentence, citations_per_sentence, pre_decomposed_indices


def resolve_chunk_paths(
    chunk_ids: List[str],
    video_dir: str,
    warn: bool = True,
) -> List[str]:
    """Resolve ``chunk_id`` strings to extracted ``{chunk_id}.mp4`` paths.

    ``video_dir`` is the directory the collection driver's bash wrapper untarred
    the shards into. Missing files are dropped (with a warning) so a partial
    extraction still runs. Order is preserved and duplicates removed.
    """
    paths: List[str] = []
    for chunk_id in chunk_ids:
        path = os.path.join(video_dir, f"{chunk_id}.mp4")
        if not os.path.exists(path):
            if warn:
                print(f"Warning: extracted video {path} does not exist; skipping.")
            continue
        if path not in paths:
            paths.append(path)
    return paths
