
"""
Requirement Governance Module
=============================

Provides deterministic validation and traceability auditing
for software requirements extracted by an LLM.

The LLM proposes a structured requirement model.
This module decides whether the model satisfies local
structural rules before it can be used downstream.

Important:
- Schema validation does not prove semantic correctness.
- Lexical traceability is only an audit heuristic.
- Unsupported requirements are flagged for review.
"""
from agent.diagnostics import observed_governance

import re
from agent.technology_constraints import analysis_constraint_errors
from typing import Any, Dict, List, Set


REQUIRED_FIELDS = (
    "functional_reqs",
    "actors",
    "entities",
    "business_rules",
    "responsibilities",
    "constraints",
    "technical_challenges",
    "quality_requirements",
    "uncertainties",
)


PLACEHOLDERS = {
    "actor name",
    "domain entity name",
    "quality attribute",
    "explicit or implied",
    "a concrete behavior required by the user",
    "rule the software must enforce",
    "restriction or technical constraint",
    "genuinely important ambiguity",
    "logical responsibility area",
}


STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "will",
    "must",
    "should",
    "have",
    "into",
    "user",
    "system",
    "software",
    "application",
    "support",
    "provide",
    "allow",
    "using",
    "each",
    "when",
    "where",
}


def _tokens(text: str) -> Set[str]:
    """Extract meaningful tokens for a lexical audit."""

    return {
        token
        for token in re.findall(
            r"[a-z0-9]+",
            text.lower(),
        )
        if len(token) >= 3
        and token not in STOPWORDS
    }


def _walk_strings(
    value: Any,
    path: str = "analysis",
):
    """Recursively enumerate strings in structured data."""

    if isinstance(value, str):
        yield path, value

    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_strings(
                child,
                f"{path}[{index}]",
            )

    elif isinstance(value, dict):
        for key, child in value.items():
            if key != "validation":
                yield from _walk_strings(
                    child,
                    f"{path}.{key}",
                )


@observed_governance
def govern_requirements(
    requirement: str,
    analysis: Dict[str, Any],
    schema_validation: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Validate a candidate requirement model.

    Parameters
    ----------
    requirement:
        Original natural-language software requirement.

    analysis:
        Structured candidate extracted by the LLM.

    schema_validation:
        Result from the existing analyzer's schema validator.

    Returns
    -------
    dict:
        A governance verdict containing:
        - valid
        - errors
        - warnings
        - traceability
        - limitations
    """

    errors: List[str] = list(
        schema_validation.get("errors", [])
    )

    warnings: List[str] = list(
        schema_validation.get("warnings", [])
    )

    # Preserve the verdict from the existing schema validator.
    if schema_validation.get("valid") is False:
        errors.append(
            "Existing requirement schema validation failed."
        )

    # Validate the original input.
    if (
        not isinstance(requirement, str)
        or not requirement.strip()
    ):
        errors.append(
            "Original software requirement is empty."
        )

    # Validate the candidate object.
    if not isinstance(analysis, dict):
        errors.append(
            "Requirement analysis must be a JSON object."
        )
        analysis = {}

    # Validate required sections.
    for field in REQUIRED_FIELDS:
        if field not in analysis:
            errors.append(
                f"Missing required field: {field}"
            )

        elif not isinstance(analysis[field], list):
            errors.append(
                f"Field '{field}' must be a list."
            )

    if not analysis.get("functional_reqs"):
        errors.append(
            "At least one functional requirement is required."
        )

    errors.extend(analysis_constraint_errors(requirement, analysis))

    original_tokens = _tokens(
        requirement if isinstance(requirement, str) else ""
    )

    traceability = []

    # Inspect candidate values.
    for path, value in _walk_strings(analysis):
        cleaned = value.strip()

        if not cleaned:
            continue

        # Reject known template placeholders.
        if (
            cleaned.lower() in PLACEHOLDERS
            or cleaned.startswith(
                ("TODO", "<", "{")
            )
        ):
            errors.append(
                f"Template placeholder at {path}: "
                f"{cleaned[:80]}"
            )

        # Audit requirement-related statements.
        if re.fullmatch(
            r"analysis\.(?:functional_reqs\[\d+\]|constraints\[\d+\]\.constraint|business_rules\[\d+\]\.rule)",
            path,
        ):
            shared_tokens = sorted(
                _tokens(cleaned) & original_tokens
            )

            needs_review = not bool(shared_tokens)

            traceability.append({
                "path": path,
                "text": cleaned,
                "lexical_evidence": shared_tokens,
                "review_required": needs_review,
            })

            if needs_review:
                warnings.append(
                    f"{path}: no lexical evidence found "
                    "in the original requirement; "
                    "semantic review is recommended."
                )

    # Remove duplicate messages while preserving order.
    errors = list(dict.fromkeys(errors))
    warnings = list(dict.fromkeys(warnings))

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "traceability": traceability,
        "limitations": [
            (
                "Lexical overlap does not prove that an "
                "extracted requirement is semantically correct."
            ),
            (
                "The absence of lexical overlap does not "
                "necessarily indicate hallucination."
            ),
            (
                "Completeness, contradictions, and implicit "
                "requirements require additional validation."
            ),
        ],
    }
