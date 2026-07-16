"""Shared utilities for the evaluation driver scripts.

Consolidates model-config resolution, argparse setup, dedup reporting,
and output writing that was previously duplicated across driver scripts.
"""

import argparse
import logging
import os
import json
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple, Union

logger = logging.getLogger(__name__)


def resolve_model_config(
    args: argparse.Namespace,
) -> Tuple[str, str, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Map ``args.model_name`` to verifier strings and optional config dicts.

    Returns ``(text_verifier, video_verifier, api_config, unli_config)``.
    """
    api_config: Optional[Dict[str, Any]] = None
    unli_config: Optional[Dict[str, Any]] = None
    name = args.model_name

    if name == "qwen_72b":
        text_verifier = "Qwen/Qwen2.5-72B-Instruct"
        video_verifier = "Qwen/Qwen2.5-VL-72B-Instruct"
    elif name == "qwen_7b":
        text_verifier = "Qwen/Qwen2.5-7B-Instruct"
        video_verifier = "Qwen/Qwen2.5-VL-7B-Instruct"
    elif name == "qwen_3_5":
        text_verifier = "Qwen/Qwen3.5-9B"
        video_verifier = "Qwen/Qwen3.5-9B"
    elif name.lower() == "clue":
        text_verifier = video_verifier = "CLUE"
        unli_config = {
            "model_path": args.model_path,
            "lora_path": args.lora_path,
        }
    elif name.lower() == "clue_api":
        text_verifier = video_verifier = "CLUE_API"
        api_config = {
            "api_base": args.api_base,
        }
        collection_mod = getattr(args, "collection_modality", None)
        if collection_mod and collection_mod != "all":
            api_config["collection_modality"] = collection_mod
    elif name.lower() == "qwen3_omni":
        text_verifier = video_verifier = "API"
        api_config = {
            "api_base": args.api_base,
            "api_model": getattr(args, "api_model", None) or "Qwen/Qwen3-Omni-30B-A3B-Instruct",
            "api_key": args.api_key,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "enable_thinking": args.enable_thinking,
            "fps": args.fps,
            "text_only_output": True,
            "supports_audio": True,
            "stream": getattr(args, "stream", False),
        }
    elif name.lower() == "api":
        text_verifier = video_verifier = "API"
        api_config = {
            "api_base": args.api_base,
            "api_model": args.api_model,
            "api_key": args.api_key,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "enable_thinking": args.enable_thinking,
            "fps": args.fps,
            "stream": getattr(args, "stream", False),
        }
    else:
        text_verifier = "Qwen/Qwen2.5-3B-Instruct"
        video_verifier = "Qwen/Qwen2.5-VL-3B-Instruct"

    return text_verifier, video_verifier, api_config, unli_config


def load_config(path: str) -> dict:
    """Load a JSON eval config and return it as a flat dict of CLI-style keys."""
    with open(path) as f:
        return json.load(f)


def parse_args_with_config(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Parse CLI args with optional --config file support.

    Does a two-pass parse: first extracts --config to load defaults,
    then reparses so CLI args override config values. Config values
    satisfy ``required=True`` and are validated against ``choices``.
    """
    # Temporarily suppress required checks so the first pass can succeed
    # even when required args are only provided via config.
    required_actions = []
    for action in parser._actions:
        if action.required:
            required_actions.append(action)
            action.required = False

    preliminary, _ = parser.parse_known_args()

    # Restore required flags — config loading may clear some of them below.
    for action in required_actions:
        action.required = True

    raw_config = {}
    if getattr(preliminary, "config", None):
        config = load_config(preliminary.config)
        raw_config = config
        dest_to_action = {a.dest: a for a in parser._actions}
        valid_config = {}
        nested_keys = set()
        unknown_keys = []
        for k, v in config.items():
            if k in dest_to_action:
                valid_config[k] = v
            elif isinstance(v, dict):
                nested_keys.add(k)
            else:
                unknown_keys.append(k)
        if unknown_keys:
            logger.warning("Config keys not recognized (ignored): %s", ", ".join(unknown_keys))
        for k, v in valid_config.items():
            action = dest_to_action[k]
            if action.choices is not None and v not in action.choices:
                parser.error(f"config key '{k}' has invalid value '{v}' (choices: {action.choices})")
            if action.required:
                action.required = False
        parser.set_defaults(**valid_config)
    args = parser.parse_args()
    args._raw_config = raw_config
    return args


def add_common_args(parser: argparse.ArgumentParser, model_name_default: str = "qwen_7b") -> None:
    """Add CLI arguments shared by all evaluation drivers."""
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to a JSON config file. Keys match CLI arg names (without --). "
             "CLI args override config values.",
    )
    parser.add_argument(
        "--eval_type",
        choices=["reference", "collection"],
        default="reference",
        help="Reference evaluates against the reference text. "
             "Collection evaluates against the video collection.",
    )
    parser.add_argument("--model_name", type=str, default=model_name_default)
    parser.add_argument("--model_path", type=str, default=None, help="Path to the model for CLUE")
    parser.add_argument("--lora_path", type=str, default=None, help="Path to the lora for CLUE")
    parser.add_argument("--api_base", type=str, default="http://localhost:8000/v1",
                        help="Base URL of the remote vLLM server (used when --model_name api)")
    parser.add_argument("--api_model", type=str, default=None,
                        help="Model ID on the remote server (used when --model_name api)")
    parser.add_argument("--api_key", type=str, default="dummy",
                        help="API key for the remote server (used when --model_name api)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (used when --model_name api)")
    parser.add_argument("--max_tokens", type=int, default=10,
                        help="Max tokens to generate (used when --model_name api)")
    parser.add_argument("--enable_thinking", action="store_true", default=False,
                        help="Enable chain-of-thought thinking mode (used when --model_name api)")
    parser.add_argument("--fps", type=float, default=1.0,
                        help="Frames per second for video sampling (used when --model_name api)")
    parser.add_argument("--stream", action="store_true", default=False,
                        help="Use streaming mode for API calls (required by some proxy endpoints)")
    parser.add_argument("--dump_claim_verdicts", action="store_true", default=False,
                        help="Write per-claim verification verdicts to a separate JSON file")
    parser.add_argument(
        "--collection_modality",
        choices=["video", "audio", "av", "all"],
        default=None,
        help="Override the modality used for collection scoring (e.g. 'audio' to "
             "verify claims against the audio track instead of video frames). "
             "'all' runs video, audio, and av sequentially in one invocation. "
             "Only affects CLUE_API scorer.",
    )
    parser.add_argument(
        "--precision_only", action="store_true", default=False,
        help="Skip recall computation (collection eval only). Recall is copied "
             "from the reference score file (--ref_scores) so the output still has P/R/F1.",
    )
    parser.add_argument(
        "--ref_scores", type=str, default=None,
        help="Path to reference score JSON (used with --precision_only to copy recall values).",
    )
    parser.add_argument(
        "--claim_context",
        choices=["full", "sentence", "none", "decontextualize"],
        default="full",
        help="How much context accompanies each claim during verification. "
             '"full" (default) passes the entire source text. '
             '"sentence" passes only the source sentence the claim came from. '
             '"none" omits claim context entirely. '
             '"decontextualize" resolves coreferences during decomposition '
             "(implies --decompose_claims) and then verifies without context.",
    )
    parser.add_argument(
        "--precision_claim_context",
        choices=["full", "sentence", "none", "decontextualize"],
        default=None,
        help="Override --claim_context for the precision direction only.",
    )
    parser.add_argument(
        "--recall_claim_context",
        choices=["full", "sentence", "none", "decontextualize"],
        default=None,
        help="Override --claim_context for the recall direction only.",
    )
    parser.add_argument(
        "--verification_strategy",
        choices=["full_text", "paired", "claim_window", "sentence_window"],
        default="full_text",
        help="How to structure the verification context when it exceeds model "
             "limits. 'full_text' (default) passes the entire reference/prediction "
             "text. 'paired' verifies claim-to-claim (supported if ANY single "
             "claim matches). 'claim_window' groups claims into windows of "
             "--window_size and checks each. 'sentence_window' groups sentences "
             "into windows of --window_size.",
    )
    parser.add_argument(
        "--precision_verification_strategy",
        choices=["full_text", "paired", "claim_window", "sentence_window"],
        default=None,
        help="Override --verification_strategy for the precision direction only.",
    )
    parser.add_argument(
        "--recall_verification_strategy",
        choices=["full_text", "paired", "claim_window", "sentence_window"],
        default=None,
        help="Override --verification_strategy for the recall direction only.",
    )
    parser.add_argument(
        "--window_size", type=int, default=100,
        help="Number of claims or sentences per window for claim_window / "
             "sentence_window verification strategies (default: 100).",
    )
    parser.add_argument(
        "--decompose_claims", action="store_true", default=False,
        help="Decompose predicted sentences into atomic claims before scoring. "
             "Uses the Qwen API (--api_base / --api_model). Predictions that "
             'already include a "claims" field per sentence are left as-is.',
    )
    parser.add_argument(
        "--decomp_concurrency", type=int, default=32,
        help="Parallel API requests for claim decomposition (default: 32).",
    )
    parser.add_argument(
        "--decomp_max_tokens", type=int, default=1024,
        help="Max tokens for decomposition / decontextualization LLM calls (default: 1024).",
    )
    parser.add_argument(
        "--deduplicate_claims",
        choices=["none", "exact", "semantic"],
        default="none",
        help='Deduplication mode for predicted claims. '
             '"none" keeps all claims (default). '
             '"exact" removes claims with identical text. '
             '"semantic" uses the scorer LLM to detect paraphrased duplicates.',
    )
    parser.add_argument(
        "--max_claims", type=int, default=None,
        help="Truncate predicted and reference claims to at most N per query (gist mode).",
    )


COLLECTION_MODALITIES = ["video", "audio", "av"]

# ---------------------------------------------------------------------------
# Modality tree — configurable hierarchy for per-modality breakdowns.
#
# Each key is a bucket name.  Leaf nodes (no ``children``) match directly
# against evidence labels in the reference.  Internal nodes aggregate their
# children: ``require_all=false`` (default) matches claims with evidence in
# ANY child; ``require_all=true`` matches only when ALL children have evidence
# (e.g. the ``audiovisual`` join).
#
# Override by adding ``modality_tree`` to the ``--config`` JSON file.
# ---------------------------------------------------------------------------

DEFAULT_MODALITY_TREE: Dict[str, Any] = {
    "audio": {"children": ["audio-speech", "audio-non-speech"]},
    "video": {"children": ["video-text", "video-non-text"]},
    "audiovisual": {"children": ["audio", "video"], "require_all": True},
}


class ModalityConfig:
    """Resolve a modality tree into the label sets needed for scoring."""

    def __init__(self, tree: Optional[Dict[str, Any]] = None):
        self.tree = tree or DEFAULT_MODALITY_TREE
        self._leaf_cache: Dict[str, Set[str]] = {}

    def _resolve_leaves(self, name: str) -> Set[str]:
        """Recursively resolve *name* to its set of leaf evidence labels."""
        if name in self._leaf_cache:
            return self._leaf_cache[name]
        node = self.tree.get(name)
        if node is None or "children" not in node:
            self._leaf_cache[name] = {name}
            return {name}
        leaves: Set[str] = set()
        for child in node["children"]:
            leaves |= self._resolve_leaves(child)
        self._leaf_cache[name] = leaves
        return leaves

    @property
    def leaves(self) -> Set[str]:
        """All leaf evidence labels (union across the whole tree)."""
        out: Set[str] = set()
        for name in self.tree:
            out |= self._resolve_leaves(name)
        return out

    @property
    def all_buckets(self) -> List[str]:
        """Every bucket name (leaves + internal nodes), sorted."""
        buckets = set(self.tree.keys())
        for node in self.tree.values():
            if isinstance(node, dict):
                for child in node.get("children", []):
                    buckets.add(child)
        return sorted(buckets)

    @property
    def modality_choices(self) -> List[str]:
        """Valid values for the ``--modality`` CLI arg."""
        return ["all"] + self.all_buckets

    def target_set(self, modality: str) -> Set[str]:
        """Expand a modality name to the set of leaf labels it covers."""
        return self._resolve_leaves(modality)

    def is_require_all(self, name: str) -> bool:
        node = self.tree.get(name)
        if node is None or not isinstance(node, dict):
            return False
        return bool(node.get("require_all"))

    def child_label_sets(self, name: str) -> Optional[List[Set[str]]]:
        """For a require_all node, return the leaf sets of each child."""
        node = self.tree.get(name)
        if node is None or not isinstance(node, dict) or not node.get("require_all"):
            return None
        return [self._resolve_leaves(c) for c in node.get("children", [])]

    @property
    def label_to_scorer_modality(self) -> Dict[str, str]:
        """Map each leaf label to its nearest parent family name.

        Used to check whether a scorer supports the modalities needed for
        collection-mode evaluation.
        """
        mapping: Dict[str, str] = {}
        for name, node in self.tree.items():
            if not isinstance(node, dict) or node.get("require_all"):
                continue
            for leaf in self._resolve_leaves(name):
                mapping.setdefault(leaf, name)
        return mapping


_DEFAULT_MODALITY_CONFIG = ModalityConfig()

# Legacy aliases — keep module-level constants so old imports don't break.
MODALITY_FAMILIES = {k: _DEFAULT_MODALITY_CONFIG._resolve_leaves(k)
                     for k, v in DEFAULT_MODALITY_TREE.items()
                     if isinstance(v, dict) and not v.get("require_all")}
ALL_MODALITIES = _DEFAULT_MODALITY_CONFIG.leaves
EVIDENCE_MODALITY_TO_SCORER_MODALITY = _DEFAULT_MODALITY_CONFIG.label_to_scorer_modality

SCORER_SUPPORTED_MODALITIES: Dict[str, Set[str]] = {
    "API": {"text", "video", "audio"},
    "CLUE": {"text", "video", "audio"},
    "CLUE_API": {"text", "video", "audio", "av"},
    "Qwen/Qwen2.5-3B-Instruct": {"text"},
    "Qwen/Qwen2.5-7B-Instruct": {"text"},
    "Qwen/Qwen2.5-72B-Instruct": {"text"},
    "Qwen/Qwen2.5-VL-3B-Instruct": {"video"},
    "Qwen/Qwen2.5-VL-7B-Instruct": {"video"},
    "Qwen/Qwen2.5-VL-72B-Instruct": {"video"},
    "Qwen/Qwen3.5-9B": {"text", "video"},
}


def get_modality_config(args: Optional[argparse.Namespace] = None) -> "ModalityConfig":
    """Build a :class:`ModalityConfig` from parsed args.

    Reads ``modality_tree`` from the raw config JSON (stored on *args* by
    :func:`parse_args_with_config`) if present, otherwise returns the default.
    """
    raw = getattr(args, "_raw_config", None) if args else None
    tree = raw.get("modality_tree") if raw else None
    if tree:
        return ModalityConfig(tree)
    return _DEFAULT_MODALITY_CONFIG


def validate_scorer_modality(
    scorer_name: str, modality: str, eval_type: str,
    modality_config: Optional["ModalityConfig"] = None,
) -> None:
    """Warn if the scorer can't handle the requested modality in collection mode."""
    if eval_type != "collection" or modality == "all":
        return
    mc = modality_config or _DEFAULT_MODALITY_CONFIG
    target_labels = mc.target_set(modality)
    l2s = mc.label_to_scorer_modality
    needed_scorer_mods = {l2s[l] for l in target_labels if l in l2s}
    supported = SCORER_SUPPORTED_MODALITIES.get(scorer_name)
    if supported is None:
        logger.warning("Unknown scorer '%s' — cannot verify modality support; proceeding anyway", scorer_name)
        return
    unsupported = needed_scorer_mods - supported
    if unsupported:
        raise SystemExit(
            f"Scorer '{scorer_name}' does not support modalities {unsupported} "
            f"needed for --modality={modality} in collection eval. "
            f"Supported: {supported}. Use a different scorer (e.g. CLUE for audio)."
        )


def add_modality_args(parser: argparse.ArgumentParser) -> None:
    """Add --modality and --modality_exclusive to a driver.

    The ``--modality`` choices are not validated at parse time so that custom
    modality trees (loaded from ``--config``) can introduce new bucket names.
    Validation happens later via :func:`get_modality_config`.
    """
    parser.add_argument(
        "--modality",
        default="all",
        help="Filter reference claims to a specific modality. "
             '"all" keeps all claims (default). '
             'Valid values come from the modality_tree in the config.',
    )
    parser.add_argument(
        "--modality_exclusive",
        action="store_true",
        default=False,
        help="When set, only include claims EXCLUSIVELY supported by the "
             "specified modality (no evidence from other modalities).",
    )


def _target_modality_set(modality: str, modality_config: Optional["ModalityConfig"] = None) -> set:
    """Expand a --modality value to the set of matching leaf labels."""
    mc = modality_config or _DEFAULT_MODALITY_CONFIG
    return mc.target_set(modality)


def filter_claims_by_modality(
    claims: List[str],
    claims_to_modalities: Dict[str, List[str]],
    modality: str,
    exclusive: bool = False,
    modality_config: Optional["ModalityConfig"] = None,
) -> List[str]:
    """Filter a list of reference claims by modality.

    Non-exclusive (default): keep claims that have ANY evidence in the target modality.
    Exclusive: keep claims whose evidence is ENTIRELY within the target modality.
    """
    if modality == "all":
        return claims
    target = _target_modality_set(modality, modality_config)
    result = []
    for claim in claims:
        claim_mods = set(claims_to_modalities.get(claim, []))
        if not claim_mods:
            continue
        if exclusive:
            if claim_mods.issubset(target):
                result.append(claim)
        else:
            if claim_mods & target:
                result.append(claim)
    return result


def filter_claims_to_chunks_by_modality(
    claims_to_chunks: Dict[str, List[str]],
    claims_to_modalities: Dict[str, List[str]],
    modality: str,
    exclusive: bool = False,
    modality_config: Optional["ModalityConfig"] = None,
) -> Dict[str, List[str]]:
    """Filter a claims_to_chunks dict by modality (for CiteF1 reference)."""
    if modality == "all":
        return claims_to_chunks
    target = _target_modality_set(modality, modality_config)
    result = {}
    for claim, chunks in claims_to_chunks.items():
        claim_mods = set(claims_to_modalities.get(claim, []))
        if not claim_mods:
            continue
        if exclusive:
            if claim_mods.issubset(target):
                result[claim] = chunks
        else:
            if claim_mods & target:
                result[claim] = chunks
    return result


def _recall_bucket(
    recall_judgments: List[Dict[str, Any]],
    claims_to_modalities: Dict[str, List[str]],
    match_labels: Union[Set[str], List[Set[str]]],
    precision: float,
    *,
    require_all: bool = False,
) -> Dict[str, Any]:
    """Compute precision/recall/f1 for a subset of recall judgments.

    When *require_all* is False (default), *match_labels* is a single set and
    a claim matches if ANY of its evidence modalities are in that set.
    When True, *match_labels* is a list of sets and a claim must have evidence
    in ALL of the sets (used for join nodes like audiovisual).
    """
    if require_all:
        matching = [
            j for j in recall_judgments
            if all(
                bool(set(claims_to_modalities.get(j["claim"], [])) & labels)
                for labels in match_labels
            )
        ]
    else:
        matching = [
            j for j in recall_judgments
            if bool(set(claims_to_modalities.get(j["claim"], [])) & match_labels)
        ]
    if not matching:
        return {"precision": precision, "recall": None, "f1": None, "ref_claims": 0}
    supported = sum(1 for j in matching if j.get("supported"))
    recall = supported / len(matching)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "ref_claims": len(matching)}


def compute_modality_breakdown(
    score_entry: Dict[str, Any],
    claims_to_modalities: Dict[str, List[str]],
    modality_config: Optional["ModalityConfig"] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute per-modality metrics from recall verdicts.

    Walks the modality tree to produce one bucket per node:

    - **Leaf** nodes (e.g. ``audio-speech``) match the exact evidence label.
    - **Internal** nodes (e.g. ``audio``) aggregate children with OR (any child).
    - **Join** nodes (e.g. ``audiovisual``, ``require_all=true``) require evidence
      in ALL children simultaneously.

    Precision is modality-agnostic (predicted claims have no modality label),
    so every bucket shares the overall precision; only recall is sliced.

    Requires recall_judgments in score_entry (return_all_judgments=True).
    Returns {bucket: {"precision", "recall", "f1", "ref_claims"}} or empty
    dict if verdicts are unavailable.
    """
    recall_judgments = score_entry.get("recall_judgments")
    if not recall_judgments:
        return {}

    mc = modality_config or _DEFAULT_MODALITY_CONFIG
    precision = score_entry.get("precision", 0.0)
    breakdown: Dict[str, Dict[str, Any]] = {}

    for bucket in mc.all_buckets:
        child_sets = mc.child_label_sets(bucket)
        if child_sets is not None:
            breakdown[bucket] = _recall_bucket(
                recall_judgments, claims_to_modalities,
                child_sets, precision, require_all=True,
            )
        else:
            breakdown[bucket] = _recall_bucket(
                recall_judgments, claims_to_modalities,
                mc.target_set(bucket), precision,
            )

    return breakdown


def build_dedup_report_entry(
    mode: str,
    original_claims: List[str],
    final_claims: Union[List[str], Dict[str, List[str]]],
    before_semantic_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Build a single topic's dedup report dict."""
    counts = Counter(original_claims)
    entry: Dict[str, Any] = {
        "mode": mode,
        "total_instances": len(original_claims),
        "after_dedup": len(final_claims),
        "exact_duplicates": {c: n for c, n in counts.items() if n > 1},
    }
    if isinstance(final_claims, dict):
        entry["claims_kept"] = list(final_claims.keys())
    else:
        entry["removed_instances"] = len(original_claims) - len(final_claims)
        entry["claims_kept"] = list(final_claims)
    if before_semantic_keys is not None:
        kept = set(final_claims.keys()) if isinstance(final_claims, dict) else set(final_claims)
        entry["unique_before_semantic"] = len(before_semantic_keys)
        entry["claims_removed_semantic"] = sorted(set(before_semantic_keys) - kept)
    else:
        if not isinstance(final_claims, dict):
            entry["claims_removed_semantic"] = sorted(set(original_claims) - set(final_claims))
    return entry


def extract_scores_and_verdicts(
    scores: List[Dict[str, Any]],
    topics: List[str],
    dump_claim_verdicts: bool,
    per_modality_data: Optional[Dict[str, Dict[str, List[str]]]] = None,
    modality_config: Optional["ModalityConfig"] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Optional[Dict[str, Dict[str, Any]]]]:
    """Split raw metric output into scores dict and optional verdicts dict.

    When per_modality_data is provided (mapping topic -> claims_to_modalities),
    computes and attaches a ``per_modality`` breakdown to each topic's scores.
    """
    output_scores: Dict[str, Dict[str, Any]] = {}
    claim_verdicts: Dict[str, Dict[str, Any]] = {}
    for i, topic in enumerate(topics):
        score_entry = scores[i]
        if per_modality_data and topic in per_modality_data:
            breakdown = compute_modality_breakdown(
                score_entry, per_modality_data[topic], modality_config,
            )
            if breakdown:
                score_entry["per_modality"] = breakdown
        if dump_claim_verdicts:
            claim_verdicts[topic] = {
                "precision_judgments": score_entry.pop("precision_judgments", None),
                "recall_judgments": score_entry.pop("recall_judgments", None),
            }
        else:
            score_entry.pop("precision_judgments", None)
            score_entry.pop("recall_judgments", None)
        output_scores[topic] = score_entry
    return output_scores, claim_verdicts if dump_claim_verdicts else None


def _build_output_filename(
    prediction_path: str,
    eval_type: str,
    model_name: str,
    metric_name: str,
    extra_flags: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a descriptive output filename from run configuration."""
    base = os.path.basename(prediction_path).replace(".json", "")
    parts = [base, eval_type, metric_name, model_name.replace("/", "-")]
    if extra_flags:
        for key in sorted(extra_flags):
            val = extra_flags[key]
            if val is None:
                continue
            # Skip flags at their default/no-op values
            if key == "modality" and val == "all":
                continue
            if key == "deduplicate_claims" and val == "none":
                continue
            if key in ("claim_context", "precision_claim_context", "recall_claim_context") and val == "full":
                continue
            if key in ("verification_strategy", "precision_verification_strategy", "recall_verification_strategy") and val == "full_text":
                continue
            if key == "window_size" and val == 100:
                continue
            if key == "collection_modality" and val is None:
                continue
            parts.append(f"{key}-{val}")
    return "_".join(parts) + ".json"


def write_outputs(
    output_dir: str,
    prediction_path: str,
    eval_type: str,
    model_name: str,
    metric_name: str,
    output_scores: Dict[str, Any],
    claim_verdicts: Optional[Dict[str, Any]] = None,
    dedup_report: Optional[Dict[str, Any]] = None,
    extra_flags: Optional[Dict[str, Any]] = None,
    decomp_report: Optional[Dict[str, Any]] = None,
) -> None:
    """Write score JSON, optional claim-verdicts JSON, dedup-report JSON, and decomp-report JSON."""
    output_file_name = _build_output_filename(
        prediction_path, eval_type, model_name, metric_name, extra_flags,
    )
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, output_file_name)
    with open(out_path, "w") as f:
        json.dump(output_scores, f, indent=4)
    logger.info("wrote to %s", out_path)

    if claim_verdicts:
        verdicts_path = os.path.join(output_dir, output_file_name.replace(".json", "_claim_verdicts.json"))
        with open(verdicts_path, "w") as f:
            json.dump(claim_verdicts, f, indent=4)
        logger.info("wrote claim verdicts to %s", verdicts_path)

    if dedup_report:
        dedup_path = os.path.join(output_dir, output_file_name.replace(".json", "_dedup_report.json"))
        with open(dedup_path, "w") as f:
            json.dump(dedup_report, f, indent=4)
        logger.info("wrote dedup report to %s", dedup_path)

    if decomp_report:
        decomp_path = os.path.join(output_dir, output_file_name.replace(".json", "_decomp_report.json"))
        with open(decomp_path, "w") as f:
            json.dump(decomp_report, f, indent=4)
        logger.info("wrote decomp report to %s", decomp_path)
