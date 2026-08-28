"""Central binary-verdict types and strict response handling.

Metric code should consume :class:`BinaryDecision` objects rather than
interpreting model output itself.  Generative backends may still expose their
raw ``score`` method for non-binary tasks such as semantic deduplication; this
module adapts that legacy interface when a backend has not yet implemented
``score_binary``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import inspect
import math
import re
from typing import Any, Dict, List, Optional


class BinaryDecisionError(RuntimeError):
    """Raised when a verifier cannot produce a valid binary decision."""


@dataclass(frozen=True)
class BinaryDecision:
    """One validated binary verifier decision.

    ``supported`` remains binary in this evaluation layer.  Optional logit
    metadata is provenance only; metric formulas continue to average Boolean
    decisions until scalar scoring is introduced separately.
    """

    supported: bool
    method: str
    status: str = "ok"
    raw_text: Optional[str] = None
    yes_logprob: Optional[float] = None
    no_logprob: Optional[float] = None
    probability_yes: Optional[float] = None
    logit_margin: Optional[float] = None
    logits_mode: Optional[str] = None
    attempts: int = 1
    #: Set only when the two label logprobs were bit-identical and a documented
    #: policy resolved them.  ``None`` means the margin decided the verdict.
    tie_resolution: Optional[str] = None

    def __post_init__(self) -> None:
        if type(self.supported) is not bool:
            raise BinaryDecisionError("BinaryDecision.supported must be a bool.")
        if not isinstance(self.method, str) or not self.method.strip():
            raise BinaryDecisionError("BinaryDecision.method must be a non-empty string.")
        if not isinstance(self.status, str) or not self.status.strip():
            raise BinaryDecisionError("BinaryDecision.status must be a non-empty string.")
        if type(self.attempts) is not int or self.attempts < 1:
            raise BinaryDecisionError("BinaryDecision.attempts must be a positive integer.")
        if self.raw_text is not None and not isinstance(self.raw_text, str):
            raise BinaryDecisionError("BinaryDecision.raw_text must be a string or None.")
        if self.logits_mode is not None and self.logits_mode not in {
            "forced_pair",
            "top_logprobs",
        }:
            raise BinaryDecisionError(
                "BinaryDecision.logits_mode must be forced_pair, top_logprobs, "
                "or None."
            )
        if self.tie_resolution is not None:
            if self.tie_resolution != "conservative_negative":
                raise BinaryDecisionError(
                    "BinaryDecision.tie_resolution must be conservative_negative "
                    "or None."
                )
            if self.supported:
                raise BinaryDecisionError(
                    "A conservative_negative tie cannot be a supported verdict."
                )

        for field_name in ("yes_logprob", "no_logprob", "logit_margin"):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise BinaryDecisionError(
                    f"BinaryDecision.{field_name} must be a finite number or None."
                )

        if self.probability_yes is not None:
            value = self.probability_yes
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                raise BinaryDecisionError(
                    "BinaryDecision.probability_yes must be in [0, 1] or None."
                )

    def to_dict(self) -> Dict[str, Any]:
        """Return compact JSON-ready provenance for a claim judgment."""

        return {
            key: value
            for key, value in asdict(self).items()
            if value is not None
        }


_BARE_TOKEN_RE = re.compile(r"^\s*(yes|no)\s*$", re.IGNORECASE)
_TAGGED_TOKEN_RE = re.compile(
    r"^\s*<response>\s*(yes|no)\s*(?:</response>|<response>)\s*$",
    re.IGNORECASE,
)


def parse_generated_token(
    value: Any,
    *,
    attempts: int = 1,
    method: str = "generated_token",
) -> BinaryDecision:
    """Strictly parse one generated ``yes``/``no`` decision.

    Bare tokens and anchored response tags are accepted.  The latter supports
    both proper ``</response>`` closing tags and the legacy repeated
    ``<response>`` closer used by the original prompts.  Prose, punctuation,
    strings containing both labels, and substring matches are rejected.
    """

    if not isinstance(value, str):
        raise BinaryDecisionError(
            "Generated binary verdict must be a string containing only yes or no; "
            f"got {type(value).__name__}."
        )

    match = _BARE_TOKEN_RE.fullmatch(value) or _TAGGED_TOKEN_RE.fullmatch(value)
    if match is None:
        preview = value[:200].replace("\n", "\\n")
        raise BinaryDecisionError(
            "Malformed generated binary verdict; expected exactly yes/no or an "
            f"anchored response tag, got {preview!r}."
        )

    label = match.group(1).casefold()
    return BinaryDecision(
        supported=label == "yes",
        method=method,
        raw_text=value,
        attempts=attempts,
    )


def _expected_response_count(expected_count: Optional[int], kwargs: Dict[str, Any]) -> int:
    if expected_count is None:
        prompts = kwargs.get("prompts")
        claims = kwargs.get("claims")
        if prompts is not None:
            expected_count = len(prompts)
        elif claims is not None:
            expected_count = len(claims)
        else:
            raise BinaryDecisionError(
                "expected_count is required when neither prompts nor claims are provided."
            )
    if type(expected_count) is not int or expected_count < 0:
        raise BinaryDecisionError("expected_count must be a non-negative integer.")
    return expected_count


def _validate_numeric_decision(value: Any) -> BinaryDecision:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BinaryDecisionError(
            "Native binary score must be a finite number in [0, 1]; "
            f"got {type(value).__name__}."
        )
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise BinaryDecisionError(
            f"Native binary score must be finite and in [0, 1]; got {value!r}."
        )
    return BinaryDecision(
        supported=score > 0.5,
        method="native",
        probability_yes=score,
    )


def request_binary_decisions(
    scorer: Any,
    *,
    expected_count: Optional[int] = None,
    **kwargs: Any,
) -> List[BinaryDecision]:
    """Request and validate a batch of binary decisions from ``scorer``.

    New backends implement ``score_binary`` and return ``BinaryDecision``
    objects.  Legacy/mock scorers fall back to ``score``: numeric responses are
    validated as native probabilities and strings use strict token parsing.
    Exact batch cardinality is mandatory so missing or spurious responses can
    never alter a metric silently.
    """

    expected = _expected_response_count(expected_count, kwargs)
    # ``MagicMock`` and some proxy objects manufacture arbitrary attributes on
    # access.  Static lookup ensures we prefer only a genuinely implemented or
    # explicitly assigned binary method, while legacy mocks still use score().
    static_binary_method = inspect.getattr_static(scorer, "score_binary", None)
    binary_method = (
        getattr(scorer, "score_binary")
        if static_binary_method is not None
        else None
    )
    if callable(binary_method):
        raw_results = binary_method(**kwargs)
    else:
        score_method = getattr(scorer, "score", None)
        if not callable(score_method):
            raise BinaryDecisionError(
                "Scorer must implement score_binary(...) or score(...)."
            )
        raw_results = score_method(**kwargs)

    if not isinstance(raw_results, (list, tuple)):
        raise BinaryDecisionError(
            "Binary scorer must return an ordered sequence (list or tuple) with "
            "one result per request."
        )
    if len(raw_results) != expected:
        raise BinaryDecisionError(
            "Binary scorer returned the wrong number of results: "
            f"expected {expected}, got {len(raw_results)}."
        )

    decisions: List[BinaryDecision] = []
    for index, result in enumerate(raw_results):
        try:
            if isinstance(result, BinaryDecision):
                decision = result
            elif isinstance(result, str):
                decision = parse_generated_token(result)
            else:
                decision = _validate_numeric_decision(result)
            if decision.status != "ok":
                raise BinaryDecisionError(
                    f"Binary scorer returned non-ok status {decision.status!r}."
                )
        except BinaryDecisionError as exc:
            raise BinaryDecisionError(
                f"Invalid binary decision at batch index {index}: {exc}"
            ) from exc
        decisions.append(decision)
    return decisions
