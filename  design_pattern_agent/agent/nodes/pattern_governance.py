
"""
Local GoF Design Pattern Governance
===================================

Validates LLM-proposed design-pattern decisions against:

1. The configured GoF catalog.
2. The original software requirement.
3. The accepted requirement analysis.
4. The accepted conceptual architecture.
5. The existing Pattern Reasoner output contract.

This module does not call an LLM or generate source code.

A zero-pattern decision is valid when adequately justified.

Lexical grounding is an audit heuristic, not a semantic proof.
"""
from agent.diagnostics import observed_governance

import re
from agent.coverage import tokens as coverage_tokens, ACTIONS
from typing import Any

from agent.patterns.catalog import (
    DESIGN_PATTERNS,
    PATTERN_DEFINITIONS,
)


MAX_SELECTED_PATTERNS = 3
MAX_REJECTED_CANDIDATES = 3

REQUIRED_PATTERN_STRINGS = (
    "name",
    "application_area",
    "problem",
    "why_it_fits",
    "why_plain_design_is_insufficient",
    "integration",
)

REQUIRED_PARTICIPANT_STRINGS = (
    "gof_role",
    "application_participant",
    "responsibility",
)

STOPWORDS = {
    "about", "above", "across", "after", "again",
    "against", "allow", "allows", "also", "among",
    "another", "application", "applications", "are",
    "because", "been", "before", "being", "between",
    "both", "can", "component", "components",
    "could", "design", "different", "does",
    "each", "ensure", "every", "from", "have",
    "into", "just", "more", "must", "need",
    "needs", "only", "other", "over", "pattern",
    "patterns", "provide", "provides", "required",
    "requirement", "requirements", "should",
    "software", "some", "such", "system", "than",
    "that", "their", "them", "there", "these",
    "this", "those", "through", "under", "used",
    "user", "users", "using", "when", "where",
    "which", "while", "with", "would",
}

GENERIC_EVIDENCE = {
    "improves maintainability",
    "improves flexibility",
    "improves scalability",
    "reduces coupling",
    "increases reusability",
    "follows solid principles",
    "follows best practices",
    "provides extensibility",
    "makes code cleaner",
    "supports future changes",
    "this pattern is useful",
    "the pattern is appropriate",
}

PLACEHOLDERS = {
    "string",
    "requirement-grounded evidence",
    "concrete design problem being solved",
    "why this pattern solves that concrete problem",
    "why straightforward design is meaningfully worse",
    "gof participant role",
    "logical participant in this application",
    "how this participant fulfills the pattern role",
    "how the pattern fits naturally into the existing architecture",
    "concrete application-specific benefit",
    "concrete application-specific cost or complexity",
    "existing application area from this requirement",
    "exact gof pattern name from the provided catalog",
}


def _normalize(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.casefold().split())


def _tokens(value: Any) -> set[str]:
    if not isinstance(value, str):
        return set()

    return {
        token
        for token in re.findall(r"[a-z0-9]+", value.casefold())
        if len(token) >= 3 and token not in STOPWORDS
    }


def _walk_strings(value: Any):
    if isinstance(value, str):
        yield value

    elif isinstance(value, dict):
        for key, child in value.items():
            if key != "validation":
                yield from _walk_strings(child)

    elif isinstance(value, list):
        for child in value:
            yield from _walk_strings(child)


def _source_text(
    requirement: str,
    analysis: dict,
    architecture: dict,
) -> str:
    return "\n".join(
        [requirement]
        + list(_walk_strings(analysis))
        + list(_walk_strings(architecture))
    )


def _catalog_lookup() -> dict[str, str]:
    return {
        _normalize(name): name
        for name in DESIGN_PATTERNS
    }


def _canonical_name(name: Any) -> str | None:
    return _catalog_lookup().get(_normalize(name))


def _require_string(
    item: dict,
    key: str,
    path: str,
    errors: list[str],
) -> None:
    value = item.get(key)

    if not isinstance(value, str) or not value.strip():
        errors.append(
            f"{path}.{key} must be a non-empty string."
        )
        return

    if _normalize(value) in PLACEHOLDERS:
        errors.append(
            f"{path}.{key} contains a template placeholder."
        )


def _require_string_list(
    item: dict,
    key: str,
    path: str,
    errors: list[str],
    require_nonempty: bool = True,
) -> list[str]:
    value = item.get(key)

    if not isinstance(value, list):
        errors.append(f"{path}.{key} must be a list.")
        return []

    if require_nonempty and not value:
        errors.append(f"{path}.{key} cannot be empty.")

    result = []

    for index, entry in enumerate(value):
        if not isinstance(entry, str) or not entry.strip():
            errors.append(
                f"{path}.{key}[{index}] must be "
                "a non-empty string."
            )
            continue

        if _normalize(entry) in PLACEHOLDERS:
            errors.append(
                f"{path}.{key}[{index}] is a placeholder."
            )

        result.append(entry.strip())

    return result


def _validate_selected_patterns(
    patterns: list,
    errors: list[str],
    warnings: list[str],
) -> set[str]:
    selected_names = set()

    if len(patterns) > MAX_SELECTED_PATTERNS:
        errors.append(
            f"At most {MAX_SELECTED_PATTERNS} "
            "GoF patterns may be selected."
        )

    for index, pattern in enumerate(patterns):
        path = f"patterns[{index}]"

        if not isinstance(pattern, dict):
            errors.append(f"{path} must be an object.")
            continue

        for field in REQUIRED_PATTERN_STRINGS:
            _require_string(pattern, field, path, errors)

        canonical = _canonical_name(pattern.get("name"))

        if canonical is None:
            errors.append(
                f"{path}.name is not in the GoF catalog."
            )
        else:
            if canonical in selected_names:
                errors.append(
                    f"Duplicate selected pattern: {canonical}."
                )

            selected_names.add(canonical)

        _require_string_list(
            pattern, "evidence", path, errors
        )

        _require_string_list(
            pattern, "benefits", path, errors
        )

        _require_string_list(
            pattern, "tradeoffs", path, errors
        )

        participants = pattern.get("participants")

        if not isinstance(participants, list):
            errors.append(
                f"{path}.participants must be a list."
            )
            continue

        if not participants:
            errors.append(
                f"{path}.participants must map "
                "at least one GoF role."
            )

        seen_roles = set()

        for participant_index, participant in enumerate(
            participants
        ):
            participant_path = (
                f"{path}.participants[{participant_index}]"
            )

            if not isinstance(participant, dict):
                errors.append(
                    f"{participant_path} must be an object."
                )
                continue

            for field in REQUIRED_PARTICIPANT_STRINGS:
                _require_string(
                    participant,
                    field,
                    participant_path,
                    errors,
                )

            role = _normalize(
                participant.get("gof_role")
            )

            if role and role in seen_roles:
                warnings.append(
                    f"{path} maps the GoF role "
                    f"{role!r} more than once."
                )

            seen_roles.add(role)

    return selected_names


def _validate_rejected_candidates(
    rejected: list,
    selected_names: set[str],
    errors: list[str],
) -> None:
    if len(rejected) > MAX_REJECTED_CANDIDATES:
        errors.append(
            f"At most {MAX_REJECTED_CANDIDATES} "
            "rejected candidates may be recorded."
        )

    seen = set()

    for index, item in enumerate(rejected):
        path = f"rejected_candidates[{index}]"

        if not isinstance(item, dict):
            errors.append(f"{path} must be an object.")
            continue

        _require_string(item, "name", path, errors)
        _require_string(item, "reason", path, errors)

        canonical = _canonical_name(item.get("name"))

        if canonical is None:
            errors.append(
                f"{path}.name is not in the GoF catalog."
            )
            continue

        if canonical in seen:
            errors.append(
                f"Duplicate rejected candidate: {canonical}."
            )

        if canonical in selected_names:
            errors.append(
                f"{canonical} cannot be both selected "
                "and rejected."
            )

        seen.add(canonical)


def _grounding_audit(
    requirement: str,
    analysis: dict,
    architecture: dict,
    patterns: list,
) -> tuple[list[dict], list[str], list[str]]:
    """
    Audit lexical grounding.

    Missing lexical overlap is a warning because valid
    paraphrases may use different words.

    Exact generic evidence is rejected because it does
    not identify an application-specific design problem.
    """

    records = []
    errors = []
    warnings = []

    original_tokens = _tokens(requirement)

    context_tokens = _tokens(
        _source_text(
            requirement,
            analysis,
            architecture,
        )
    )

    fields = (
        "application_area",
        "problem",
        "why_it_fits",
        "why_plain_design_is_insufficient",
        "integration",
    )

    for index, pattern in enumerate(patterns):
        if not isinstance(pattern, dict):
            continue

        # Upstream architecture text can repeat generic boilerplate; it cannot
        # substitute for substantive evidence in the original requirement.
        signals = coverage_tokens(requirement)
        domain = signals - ACTIONS - {'concurrent'}
        def grounded(value):
            overlap = coverage_tokens(value) & signals
            subjects = overlap & domain
            return bool(subjects) and (len(subjects) >= min(2, len(domain)) or bool(overlap & ACTIONS))
        for field in ('problem', 'why_plain_design_is_insufficient'):
            if not grounded(pattern.get(field, '')):
                errors.append(f'patterns[{index}].{field} lacks a concrete original-requirement design problem.')
        evidence_items = pattern.get('evidence', [])
        if isinstance(evidence_items, list) and not any(
            grounded(item) for item in evidence_items if isinstance(item, str)
        ):
            errors.append(f'patterns[{index}].evidence lacks substantive original-requirement grounding.')

        for field in fields:
            value = pattern.get(field, "")

            if not isinstance(value, str):
                continue

            original_overlap = sorted(
                _tokens(value) & original_tokens
            )

            context_overlap = sorted(
                _tokens(value) & context_tokens
            )

            path = f"patterns[{index}].{field}"

            records.append({
                "path": path,
                "original_requirement_overlap":
                    original_overlap,
                "accepted_context_overlap":
                    context_overlap,
                "review_required":
                    not bool(original_overlap),
            })

            if not original_overlap:
                warnings.append(
                    f"{path} has no lexical overlap "
                    "with the original requirement; "
                    "review semantic grounding."
                )

        evidence = pattern.get("evidence", [])

        if not isinstance(evidence, list):
            continue

        for evidence_index, item in enumerate(evidence):
            if not isinstance(item, str):
                continue

            path = (
                f"patterns[{index}]"
                f".evidence[{evidence_index}]"
            )

            normalized = _normalize(item)

            if normalized in GENERIC_EVIDENCE:
                errors.append(
                    f"{path} is generic and does not "
                    "identify a concrete requirement."
                )

            original_overlap = sorted(
                _tokens(item) & original_tokens
            )

            context_overlap = sorted(
                _tokens(item) & context_tokens
            )

            records.append({
                "path": path,
                "original_requirement_overlap":
                    original_overlap,
                "accepted_context_overlap":
                    context_overlap,
                "review_required":
                    not bool(original_overlap),
            })

            if not original_overlap:
                warnings.append(
                    f"{path} has no lexical overlap "
                    "with the original requirement; "
                    "semantic review is required."
                )

    return records, errors, warnings


def _architecture_participant_audit(
    architecture: dict,
    patterns: list,
) -> tuple[list[dict], list[str]]:
    """
    Compare application participants against conceptual
    architecture names.

    A new participant is not automatically invalid:
    GoF patterns can introduce justified abstractions.
    """

    known_names = set()

    for field in ("components", "responsibility_areas"):
        items = architecture.get(field, [])

        if not isinstance(items, list):
            continue

        for item in items:
            if isinstance(item, dict):
                name = _normalize(item.get("name"))

                if name:
                    known_names.add(name)

    audit = []
    warnings = []

    for index, pattern in enumerate(patterns):
        if not isinstance(pattern, dict):
            continue

        participants = pattern.get("participants", [])

        if not isinstance(participants, list):
            continue

        for participant_index, participant in enumerate(
            participants
        ):
            if not isinstance(participant, dict):
                continue

            name = participant.get(
                "application_participant",
                "",
            )

            normalized = _normalize(name)

            exact_match = normalized in known_names

            path = (
                f"patterns[{index}]"
                f".participants[{participant_index}]"
            )

            audit.append({
                "path": path,
                "application_participant": name,
                "matches_architecture_name":
                    exact_match,
            })

            if normalized and not exact_match:
                warnings.append(
                    f"{path} introduces or renames a "
                    "logical participant. Confirm that "
                    "the abstraction is justified and "
                    "does not redesign the architecture."
                )

    return audit, warnings


def _validate_decision_structure(
    decision: dict,
) -> tuple[list[str], list[str]]:
    errors = []
    warnings = []

    required_top_level = (
        "patterns",
        "rejected_candidates",
        "overall_reason",
        "no_pattern_reason",
    )

    for field in required_top_level:
        if field not in decision:
            errors.append(
                f"Pattern decision is missing '{field}'."
            )

    patterns = decision.get("patterns")
    rejected = decision.get("rejected_candidates")

    if not isinstance(patterns, list):
        errors.append("patterns must be a list.")
        patterns = []

    if not isinstance(rejected, list):
        errors.append(
            "rejected_candidates must be a list."
        )
        rejected = []

    _require_string(
        decision,
        "overall_reason",
        "pattern_decision",
        errors,
    )

    selected_names = _validate_selected_patterns(
        patterns,
        errors,
        warnings,
    )

    _validate_rejected_candidates(
        rejected,
        selected_names,
        errors,
    )

    no_pattern_reason = decision.get(
        "no_pattern_reason",
        "",
    )

    if patterns:
        if (
            isinstance(no_pattern_reason, str)
            and no_pattern_reason.strip()
        ):
            warnings.append(
                "no_pattern_reason should be empty "
                "when patterns are selected."
            )

    else:
        _require_string(
            decision,
            "no_pattern_reason",
            "pattern_decision",
            errors,
        )

    return errors, warnings


@observed_governance
def govern_patterns(
    requirement: str,
    analysis: dict,
    architecture: dict,
    pattern_details: dict,
    schema_validation: dict | None = None,
) -> dict:
    """
    Apply deterministic governance to a pattern decision.

    Parameters
    ----------
    requirement:
        Original user requirement.

    analysis:
        Accepted structured requirement analysis.

    architecture:
        Accepted structured architecture.

    pattern_details:
        Candidate pattern decision produced by Llama.

    schema_validation:
        Optional result from the existing Pattern Reasoner
        validator.

    Returns
    -------
    dict:
        Governance verdict with errors, warnings,
        grounding records, and participant audit.
    """

    errors = []
    warnings = []

    if not isinstance(requirement, str):
        requirement = ""

    if not requirement.strip():
        errors.append(
            "Original user requirement is empty."
        )

    if not isinstance(analysis, dict) or not analysis:
        errors.append(
            "Accepted requirement analysis is missing."
        )
        analysis = {}

    if not isinstance(architecture, dict) or not architecture:
        errors.append(
            "Accepted architecture is missing."
        )
        architecture = {}

    else:
        architecture_validation = architecture.get(
            "validation",
            {},
        )

        if (
            not isinstance(architecture_validation, dict)
            or architecture_validation.get("valid") is not True
        ):
            errors.append(
                "Architecture governance has not passed."
            )

    if not isinstance(pattern_details, dict):
        errors.append(
            "Pattern decision must be an object."
        )
        pattern_details = {}

    if schema_validation is not None:
        if not isinstance(schema_validation, dict):
            errors.append(
                "Existing pattern validation result "
                "is malformed."
            )

        else:
            if schema_validation.get("valid") is not True:
                errors.append(
                    "Existing Pattern Reasoner validation "
                    "did not pass."
                )

            existing_errors = schema_validation.get(
                "errors",
                [],
            )

            existing_warnings = schema_validation.get(
                "warnings",
                [],
            )

            if isinstance(existing_errors, list):
                errors.extend(
                    str(item)
                    for item in existing_errors
                )

            if isinstance(existing_warnings, list):
                warnings.extend(
                    str(item)
                    for item in existing_warnings
                )

    structure_errors, structure_warnings = (
        _validate_decision_structure(
            pattern_details
        )
    )

    errors.extend(structure_errors)
    warnings.extend(structure_warnings)

    patterns = pattern_details.get("patterns", [])

    if not isinstance(patterns, list):
        patterns = []

    grounding, grounding_errors, grounding_warnings = (
        _grounding_audit(
            requirement,
            analysis,
            architecture,
            patterns,
        )
    )

    errors.extend(grounding_errors)
    warnings.extend(grounding_warnings)

    participants, participant_warnings = (
        _architecture_participant_audit(
            architecture,
            patterns,
        )
    )

    warnings.extend(participant_warnings)

    selected_names = [
        _canonical_name(pattern.get("name"))
        for pattern in patterns
        if isinstance(pattern, dict)
    ]

    selected_names = [
        name
        for name in selected_names
        if name is not None
    ]

    return {
        "valid": not errors,
        "errors": list(dict.fromkeys(errors)),
        "warnings": list(dict.fromkeys(warnings)),
        "selected_patterns": selected_names,
        "selected_pattern_count": len(selected_names),
        "no_pattern_selected": len(patterns) == 0,
        "grounding_audit": grounding,
        "participant_audit": participants,
        "catalog_size": len(DESIGN_PATTERNS),
        "limitations": [
            "Catalog membership does not prove that a "
            "pattern is appropriate.",
            "Lexical overlap cannot establish semantic "
            "requirement traceability.",
            "Participant name matching cannot prove "
            "correct GoF role implementation.",
            "Pattern applicability and contraindications "
            "require additional explicit decision rules.",
            "Source-code conformance must be verified "
            "after code generation.",
        ],
    }
