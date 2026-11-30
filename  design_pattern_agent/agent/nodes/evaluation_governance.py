
"""
Constraint-Governed Evaluation Governance
=========================================

Deterministic final evaluation for architecture-preserving
software generation and repair with large language models.

Public API
----------
govern_evaluation(state) -> dict
calculate_evaluation_metrics(state) -> dict
generate_evaluation_report(evaluation) -> str

Evaluation dimensions
---------------------
1. Requirement governance
2. Architecture governance
3. GoF pattern governance
4. Project design governance
5. Code generation governance
6. Generated project completeness
7. Build and test evidence
8. Repair governance
9. Architecture-preservation evidence

This module does not invoke an LLM or execute generated code.

"Verified success" means the recorded deterministic governance
checks and automated tests passed for the current source revision.
It does not establish complete semantic correctness or formally
prove architecture preservation.
"""

from __future__ import annotations
from agent.diagnostics import log_exception, observed_governance

import re
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

from agent.nodes.tester import compute_project_fingerprint


EVALUATION_VERSION = "2.0.0"

DIMENSION_NAMES = (
    "requirements",
    "architecture",
    "patterns",
    "project_design",
    "code_generation",
    "project_completeness",
    "testing",
    "repair",
    "architecture_preservation",
)

CORE_DIMENSIONS = (
    "requirements",
    "architecture",
    "patterns",
    "project_design",
    "code_generation",
    "project_completeness",
    "testing",
)

MAX_REPORT_ERRORS = 30
MAX_REPORT_WARNINGS = 30
MAX_REPORTED_FILES = 100


# ============================================================
# GENERAL HELPERS
# ============================================================

def _mapping(value: Any) -> dict:
    return dict(value) if isinstance(value, Mapping) else {}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _safe_int(value: Any, default: int = 0) -> int:
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    ):
        return value

    return default


def _unique(values: list) -> list:
    result = []
    seen = set()

    for value in values:
        marker = repr(value)

        if marker not in seen:
            seen.add(marker)
            result.append(value)

    return result


def _messages(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []

    if not isinstance(value, list):
        return []

    return _unique([
        str(item).strip()
        for item in value
        if str(item).strip()
    ])


def _percentage(
    numerator: int,
    denominator: int,
) -> float | None:
    if denominator <= 0:
        return None

    return round(
        100.0 * numerator / denominator,
        2,
    )


def _dimension(
    *,
    status: str,
    explanation: str,
    evidence: dict | None = None,
    errors: list[str] | None = None,
    warnings: list[str] | None = None,
    applicable: bool = True,
) -> dict:
    return {
        "status": status,
        "passed": status == "passed",
        "applicable": applicable,
        "explanation": explanation,
        "evidence": evidence or {},
        "errors": _unique(errors or []),
        "warnings": _unique(warnings or []),
    }


def _normalize_path(value: Any) -> str:
    if not isinstance(value, str):
        return ""

    path = value.strip()

    if (
        not path
        or path.startswith(("/", "\\"))
        or "\\" in path
        or re.match(r"^[A-Za-z]:", path)
        or any(ord(char) < 32 for char in path)
    ):
        return ""

    parts = path.split("/")

    if any(
        part in {"", ".", ".."}
        for part in parts
    ):
        return ""

    return str(PurePosixPath(path))


# ============================================================
# FILE CONTRACT AND FINGERPRINT
# ============================================================

def _approved_paths(
    project_design: dict,
) -> tuple[set[str], list[str]]:
    files = project_design.get("files")

    if not isinstance(files, list) or not files:
        return set(), [
            "Approved project file list is unavailable."
        ]

    approved = set()
    errors = []

    for index, item in enumerate(files):
        if not isinstance(item, dict):
            errors.append(
                f"Approved file entry {index} is malformed."
            )
            continue

        path = _normalize_path(item.get("path"))

        if not path:
            errors.append(
                f"Approved file entry {index} has an unsafe path."
            )
            continue

        if path in approved:
            errors.append(
                f"Duplicate approved file: {path}"
            )

        approved.add(path)

    return approved, _unique(errors)


def _actual_files(
    generated_files: Any,
) -> tuple[dict[str, str], list[str]]:
    if not isinstance(generated_files, dict):
        return {}, [
            "Generated file mapping is unavailable."
        ]

    files = {}
    errors = []

    for raw_path, content in generated_files.items():
        path = _normalize_path(raw_path)

        if not path:
            errors.append(
                f"Unsafe generated path: {raw_path!r}"
            )
            continue

        if path in files:
            errors.append(
                f"Duplicate normalized generated path: {path}"
            )
            continue

        if not isinstance(content, str):
            errors.append(
                f"Generated file '{path}' does not contain text."
            )
            continue

        files[path] = content

    return files, _unique(errors)


def _project_fingerprint(
    generated_files: dict[str, str],
) -> str | None:
    """
    Use the Tester's exact project fingerprint algorithm.

    Never implement a separate SHA-256 serialization here:
    even a small difference would invalidate revision binding.
    """
    if not generated_files:
        return None

    try:
        return compute_project_fingerprint(
            generated_files
        )
    except Exception:
        log_exception(__name__)
        return None


# ============================================================
# GOVERNANCE DIMENSIONS
# ============================================================

def _governance_dimension(
    value: Any,
    label: str,
) -> dict:
    verdict = _mapping(value)

    if not verdict:
        return _dimension(
            status="insufficient",
            explanation=(
                f"{label} governance evidence is missing."
            ),
        )

    errors = _messages(verdict.get("errors"))
    warnings = _messages(verdict.get("warnings"))

    if verdict.get("valid") is True:
        status = "passed"
        explanation = (
            f"{label} passed its implemented "
            "deterministic governance checks."
        )

    elif verdict.get("valid") is False:
        status = "failed"
        explanation = (
            f"{label} failed deterministic governance."
        )

    else:
        status = "insufficient"
        explanation = (
            f"{label} has no explicit governance decision."
        )

    return _dimension(
        status=status,
        explanation=explanation,
        evidence={
            "valid": verdict.get("valid"),
        },
        errors=errors,
        warnings=warnings,
    )


def _architecture_dimension(
    architecture: dict,
) -> dict:
    if not architecture:
        return _dimension(
            status="insufficient",
            explanation="Architecture evidence is missing.",
        )

    return _governance_dimension(
        architecture.get("validation"),
        "Architecture",
    )


def _pattern_dimension(
    pattern_details: dict,
) -> dict:
    if not pattern_details:
        return _dimension(
            status="insufficient",
            explanation="Pattern selection evidence is missing.",
        )

    result = _governance_dimension(
        pattern_details.get("validation"),
        "GoF Pattern",
    )

    result["evidence"]["selected_patterns"] = (
        pattern_details.get(
            "selected_patterns",
            pattern_details.get("patterns", []),
        )
    )

    result["evidence"]["zero_pattern_allowed"] = True

    return result


# ============================================================
# PROJECT COMPLETENESS
# ============================================================

def _completeness_dimension(
    project_design: dict,
    generated_files: Any,
    project_validation: dict | None = None,
) -> dict:
    candidate = project_design.get('files', [])
    candidate = candidate if isinstance(candidate, list) else []
    candidate_paths = sorted({path for item in candidate if isinstance(item, dict)
                              if (path := _normalize_path(item.get('path')))})
    if _mapping(project_validation).get('valid') is not True:
        actual, actual_errors = _actual_files(generated_files if generated_files is not None else {})
        return _dimension(
            status='insufficient',
            explanation='No approved project file contract exists; the candidate plan is not a generation obligation.',
            evidence={
                'candidate_file_count': len(candidate), 'candidate_files': candidate_paths,
                'candidate_status': 'rejected' if _mapping(project_validation).get('valid') is False else 'unreviewed',
                'approved_file_count': 0, 'expected_file_count': 0,
                'actual_file_count': len(actual), 'matching_file_count': 0,
                'missing_files': [], 'extra_files': sorted(actual), 'empty_files': [],
                'completeness_percentage': None, 'project_fingerprint': None,
                'fingerprint_algorithm': 'sha256',
            },
            errors=['Approved project file contract is unavailable.'] + actual_errors,
        )
    approved, approved_errors = _approved_paths(
        project_design
    )

    actual, actual_errors = _actual_files(
        generated_files
    )

    missing = sorted(approved - set(actual))
    extra = sorted(set(actual) - approved)

    empty = sorted(
        path
        for path, content in actual.items()
        if (
            not content.strip()
            and PurePosixPath(path).name != "__init__.py"
        )
    )

    errors = approved_errors + actual_errors

    if missing:
        errors.append(
            "Missing approved files: "
            + ", ".join(missing[:MAX_REPORTED_FILES])
        )

    if extra:
        errors.append(
            "Unauthorized generated files: "
            + ", ".join(extra[:MAX_REPORTED_FILES])
        )

    if empty:
        errors.append(
            "Empty generated files: "
            + ", ".join(empty[:MAX_REPORTED_FILES])
        )

    fingerprint = (
        _project_fingerprint(actual)
        if not actual_errors
        else None
    )

    if not approved:
        status = "insufficient"
    elif errors or fingerprint is None:
        status = "failed"
    else:
        status = "passed"

    return _dimension(
        status=status,
        explanation=(
            "Compares the approved Project Designer file "
            "contract with the current generated project."
        ),
        evidence={
            "candidate_file_count": len(candidate),
            "candidate_files": candidate_paths,
            "candidate_status": "approved",
            "approved_file_count": len(approved),
            "expected_file_count": len(approved),
            "actual_file_count": len(actual),
            "matching_file_count": len(
                approved & set(actual)
            ),
            "missing_files": missing,
            "extra_files": extra,
            "empty_files": empty,
            "completeness_percentage": _percentage(
                len(approved & set(actual)),
                len(approved),
            ),
            "project_fingerprint": fingerprint,
            "fingerprint_algorithm": "sha256",
        },
        errors=errors,
    )


# ============================================================
# CODE GENERATION GOVERNANCE
# ============================================================

def _generation_dimension(
    diagnostics: dict,
) -> dict:
    if not diagnostics:
        return _dimension(
            status="insufficient",
            explanation=(
                "Code generation diagnostics are missing."
            ),
        )

    errors = _messages(
        diagnostics.get("errors")
    )

    warnings = _messages(
        diagnostics.get("warnings")
    )

    project_governance = _mapping(
        diagnostics.get("project_governance")
    )

    valid = diagnostics.get("valid")
    complete = diagnostics.get("complete")

    project_valid = project_governance.get("valid")
    project_complete = project_governance.get(
        "complete"
    )

    if (
        valid is True
        and complete is True
        and project_valid is True
        and project_complete is True
    ):
        status = "passed"

    elif (
        valid is False
        or complete is False
        or project_valid is False
        or project_complete is False
    ):
        status = "failed"

    else:
        status = "insufficient"

    if valid is True and complete is True and (
        project_valid is not True
        or project_complete is not True
    ):
        errors.append(
            "Generation diagnostics claim success without "
            "complete project-level governance acceptance."
        )

        status = "failed"

    errors.extend(
        _messages(project_governance.get("errors"))
    )

    warnings.extend(
        _messages(project_governance.get("warnings"))
    )

    return _dimension(
        status=status,
        explanation=(
            "Code generation requires valid, complete, "
            "and project-governance-approved output."
        ),
        evidence={
            "valid": valid,
            "complete": complete,
            "project_governance_valid": project_valid,
            "project_governance_complete": project_complete,
            "missing_files": _list(
                diagnostics.get("missing_files")
            ),
            "extra_files": _list(
                diagnostics.get("extra_files")
            ),
            "source_revision": diagnostics.get(
                "source_revision"
            ),
        },
        errors=_unique(errors),
        warnings=_unique(warnings),
    )


# ============================================================
# TEST EVIDENCE
# ============================================================

def _testing_dimension(
    test_details: dict,
    review_structured: dict,
    generation_diagnostics: dict,
    current_fingerprint: str | None,
) -> dict:
    if not test_details:
        return _dimension(
            status="insufficient",
            explanation="Tester evidence is missing.",
        )

    governance = _mapping(
        test_details.get("test_governance")
    )

    records = [
        item
        for item in _list(
            test_details.get("command_results")
        )
        if isinstance(item, dict)
    ]

    errors = (
        _messages(test_details.get("errors"))
        + _messages(governance.get("errors"))
    )

    warnings = (
        _messages(test_details.get("warnings"))
        + _messages(governance.get("warnings"))
    )

    executed = [
        record
        for record in records
        if record.get("executed") is True
    ]

    passed = [
        record
        for record in executed
        if record.get("passed") is True
    ]

    failed = [
        record
        for record in executed
        if record.get("passed") is not True
    ]

    test_records = [
        record
        for record in executed
        if record.get("phase") == "test"
    ]

    passed_test_records = [
        record
        for record in test_records
        if record.get("passed") is True
    ]

    tested_fingerprint = test_details.get(
        "tested_project_fingerprint"
    )

    before_fingerprint = test_details.get(
        "project_fingerprint_before_execution"
    )

    after_fingerprint = test_details.get(
        "project_fingerprint_after_execution"
    )

    revision_verified = (
        isinstance(current_fingerprint, str)
        and bool(current_fingerprint)
        and tested_fingerprint == current_fingerprint
        and before_fingerprint == current_fingerprint
        and after_fingerprint == current_fingerprint
        and test_details.get(
            "source_revision_verified"
        ) is True
        and test_details.get(
            "source_revision_unchanged"
        ) is True
    )

    review_requires_retest = (
        review_structured.get("status") == "refined"
        and review_structured.get(
            "requires_retest"
        ) is True
    )

    approved_fingerprint = (
        review_structured.get(
            "approved_project_fingerprint"
        )
    )

    project_governance = _mapping(
        review_structured.get("project_governance")
    )

    repair_revision_matches = (
        not review_requires_retest
        or (
            approved_fingerprint == current_fingerprint
            and project_governance.get(
                "approved_project_fingerprint"
            ) == current_fingerprint
        )
    )

    retest_pending = (
        review_requires_retest
        and (
            not revision_verified
            or not test_records
        )
    )

    acceptance_level = governance.get(
        "acceptance_level"
    )

    accepted = (
        test_details.get("status") == "passed"
        and governance.get("valid") is True
        and governance.get("accepted") is True
        and acceptance_level == "tests_passed"
        and test_details.get(
            "project_materialized"
        ) is True
        and test_details.get(
            "tests_executed"
        ) is True
        and bool(test_records)
        and not failed
        and all(
            record.get("passed") is True
            for record in test_records
        )
        and revision_verified
        and repair_revision_matches
        and not retest_pending
    )

    if not revision_verified:
        warnings.append(
            "Tester evidence is not verified against "
            "the current source revision."
        )

    if not repair_revision_matches:
        errors.append(
            "The tested revision does not match "
            "the governance-approved repaired revision."
        )

    if retest_pending:
        warnings.append(
            "An accepted repair requires a complete "
            "retest of its approved source revision."
        )

    if (
        generation_diagnostics.get(
            "requires_retest"
        ) is True
        and not accepted
    ):
        warnings.append(
            "Generation diagnostics require retesting."
        )

    if accepted:
        status = "passed"

    elif (
        failed
        or test_details.get("status") == "failed"
        or not repair_revision_matches
    ):
        status = "failed"

    elif governance.get("accepted") is True:
        status = "failed"
        errors.append(
            "Tester claims acceptance without sufficient "
            "revision-bound execution evidence."
        )

    else:
        status = "insufficient"

    return _dimension(
        status=status,
        explanation=(
            "Testing passes only when deterministic Test "
            "Governance accepts executed automated tests "
            "for the current unchanged source revision."
        ),
        evidence={
            "tester_status": test_details.get(
                "status", "unknown"
            ),
            "governance_valid": governance.get("valid"),
            "governance_accepted": governance.get(
                "accepted"
            ),
            "acceptance_level": acceptance_level,
            "project_materialized": test_details.get(
                "project_materialized", False
            ),
            "commands_executed": len(executed),
            "commands_passed": len(passed),
            "commands_failed": len(failed),
            "test_commands_executed": len(test_records),
            "test_commands_passed": len(
                passed_test_records
            ),
            "current_project_fingerprint": (
                current_fingerprint
            ),
            "tested_project_fingerprint": (
                tested_fingerprint
            ),
            "project_fingerprint_before_execution": (
                before_fingerprint
            ),
            "project_fingerprint_after_execution": (
                after_fingerprint
            ),
            "source_revision_verified": (
                revision_verified
            ),
            "repair_revision_matches": (
                repair_revision_matches
            ),
            "retest_pending": retest_pending,
            "generation_requires_retest": (
                generation_diagnostics.get(
                    "requires_retest"
                ) is True
            ),
        },
        errors=_unique(errors),
        warnings=_unique(warnings),
    )


# ============================================================
# REPAIR GOVERNANCE
# ============================================================

def _repair_dimension(
    review_structured: dict,
    refinement_attempts: int,
    testing_dimension: dict,
    current_fingerprint: str | None,
) -> dict:
    if not review_structured:
        if refinement_attempts == 0:
            return _dimension(
                status="not_applicable",
                applicable=False,
                explanation=(
                    "No governed repair was recorded."
                ),
                evidence={
                    "refinement_attempts": 0,
                },
            )

        return _dimension(
            status="insufficient",
            explanation=(
                "Refinement cycles were recorded without "
                "corresponding Reviewer evidence."
            ),
            evidence={
                "refinement_attempts": refinement_attempts,
            },
        )

    review_status = _text(
        review_structured.get("status")
    )

    proposal = _mapping(
        review_structured.get(
            "proposal_governance"
        )
    )

    project = _mapping(
        review_structured.get(
            "project_governance"
        )
    )

    modified = _list(
        review_structured.get("refined_files")
    )

    created = _list(
        review_structured.get("created_files")
    )

    requires_retest = (
        review_structured.get(
            "requires_retest"
        ) is True
    )

    approved_fingerprint = (
        review_structured.get(
            "approved_project_fingerprint"
        )
    )

    original_fingerprint = (
        review_structured.get(
            "original_project_fingerprint"
        )
    )

    errors = _messages(
        review_structured.get(
            "remaining_issues"
        )
    )

    if review_status == "refined":
        governance_accepted = (
            proposal.get("valid") is True
            and proposal.get("accepted") is True
            and project.get("valid") is True
            and project.get(
                "accepted_for_retest"
            ) is True
            and requires_retest
            and review_structured.get(
                "repair_accepted_for_retest"
            ) is True
        )

        revision_accepted = (
            isinstance(current_fingerprint, str)
            and current_fingerprint
            == approved_fingerprint
            and current_fingerprint
            == project.get(
                "approved_project_fingerprint"
            )
            and current_fingerprint
            != original_fingerprint
        )

        changes_recorded = bool(
            modified or created
        )

        cycles_consistent = (
            refinement_attempts >= 1
            and review_structured.get(
                "refinement_attempts"
            ) == refinement_attempts
        )

        if not governance_accepted:
            errors.append(
                "Repair lacks complete governance approval."
            )

        if not revision_accepted:
            errors.append(
                "Current source does not match "
                "the approved repair fingerprint."
            )

        if not changes_recorded:
            errors.append(
                "Repair records no changed source files."
            )

        if not cycles_consistent:
            errors.append(
                "Refinement cycle count is inconsistent."
            )

        if not (
            governance_accepted
            and revision_accepted
            and changes_recorded
            and cycles_consistent
        ):
            status = "failed"

        elif testing_dimension.get(
            "status"
        ) == "passed":
            status = "passed"

        else:
            status = "insufficient"

    elif review_status == "passed":
        if refinement_attempts > 0:
            # A Reviewer may return "passed" after an
            # earlier accepted repair. Do not treat that
            # as proof of repair effectiveness without
            # preserved repair and retest evidence.
            status = "insufficient"
            errors.append(
                "Prior repair evidence is unavailable "
                "for the recorded refinement cycles."
            )
        else:
            status = "not_applicable"

    elif review_status == "failed":
        status = "failed"

    elif review_status == "unresolved":
        status = "insufficient"

    else:
        status = "insufficient"

    return _dimension(
        status=status,
        applicable=(
            status != "not_applicable"
        ),
        explanation=(
            "A repaired project passes only when its "
            "proposal and project governance are accepted, "
            "the approved source revision is unchanged, "
            "and its automated retest passes."
        ),
        evidence={
            "review_status": review_status,
            "refinement_attempts": refinement_attempts,
            "proposal_accepted": proposal.get(
                "accepted"
            ),
            "project_accepted_for_retest": (
                project.get(
                    "accepted_for_retest"
                )
            ),
            "requires_retest": requires_retest,
            "modified_files": modified,
            "created_files": created,
            "approved_project_fingerprint": (
                approved_fingerprint
            ),
            "original_project_fingerprint": (
                original_fingerprint
            ),
            "current_project_fingerprint": (
                current_fingerprint
            ),
            "post_repair_testing_passed": (
                testing_dimension.get("status")
                == "passed"
            ),
        },
        errors=_unique(errors),
    )


# ============================================================
# ARCHITECTURE PRESERVATION EVIDENCE
# ============================================================

def _preservation_dimension(
    architecture_dimension: dict,
    pattern_dimension: dict,
    project_dimension: dict,
    generation_dimension: dict,
    completeness_dimension: dict,
    repair_dimension: dict,
) -> dict:
    structural = {
        "architecture": architecture_dimension["status"],
        "patterns": pattern_dimension["status"],
        "project_design": project_dimension["status"],
        "code_generation": generation_dimension["status"],
        "project_completeness": (
            completeness_dimension["status"]
        ),
    }

    failed = [
        name
        for name, status in structural.items()
        if status == "failed"
    ]

    insufficient = [
        name
        for name, status in structural.items()
        if status == "insufficient"
    ]

    repair_status = repair_dimension.get("status")

    if failed or repair_status == "failed":
        status = "failed"

    elif (
        insufficient
        or repair_status == "insufficient"
    ):
        status = "insufficient"

    else:
        status = "passed"

    warnings = [
        "Passing structural governance does not formally "
        "prove semantic architecture preservation.",
        "GoF pattern conformance may require independent "
        "inspection and targeted behavioral tests.",
    ]

    return _dimension(
        status=status,
        explanation=(
            "Evaluates consistency of recorded architecture, "
            "pattern, project-design, generation, and repair "
            "governance. This is not formal verification."
        ),
        evidence={
            "structural_checks": structural,
            "failed_dimensions": failed,
            "insufficient_dimensions": insufficient,
            "repair_status": repair_status,
            "semantic_preservation_proven": False,
            "formal_verification_performed": False,
        },
        warnings=warnings,
    )


# ============================================================
# METRICS
# ============================================================

def _aggregate_metrics(
    dimensions: dict,
    refinement_attempts: int,
) -> dict:
    applicable = [
        name
        for name, item in dimensions.items()
        if item.get("applicable") is True
    ]

    passed = [
        name
        for name in applicable
        if dimensions[name]["status"] == "passed"
    ]

    failed = [
        name
        for name in applicable
        if dimensions[name]["status"] == "failed"
    ]

    insufficient = [
        name
        for name in applicable
        if dimensions[name]["status"] == "insufficient"
    ]

    core_passed = [
        name
        for name in CORE_DIMENSIONS
        if dimensions[name]["status"] == "passed"
    ]

    completeness = dimensions[
        "project_completeness"
    ]["evidence"]

    testing = dimensions[
        "testing"
    ]["evidence"]

    return {
        "dimension_count": len(dimensions),
        "applicable_dimension_count": len(applicable),
        "passed_dimension_count": len(passed),
        "failed_dimension_count": len(failed),
        "insufficient_dimension_count": len(insufficient),
        "passed_dimensions": passed,
        "failed_dimensions": failed,
        "insufficient_dimensions": insufficient,
        "governance_pass_percentage": _percentage(
            len(passed),
            len(applicable),
        ),
        "core_pass_percentage": _percentage(
            len(core_passed),
            len(CORE_DIMENSIONS),
        ),
        "project_completeness_percentage": (
            completeness.get(
                "completeness_percentage"
            )
        ),
        "candidate_file_count": completeness.get('candidate_file_count', 0),
        "approved_file_count": completeness.get('approved_file_count', 0),
        "expected_file_count": completeness.get(
            "expected_file_count", 0
        ),
        "generated_file_count": completeness.get(
            "actual_file_count", 0
        ),
        "commands_executed": testing.get(
            "commands_executed", 0
        ),
        "commands_passed": testing.get(
            "commands_passed", 0
        ),
        "commands_failed": testing.get(
            "commands_failed", 0
        ),
        "test_commands_executed": testing.get(
            "test_commands_executed", 0
        ),
        "test_commands_passed": testing.get(
            "test_commands_passed", 0
        ),
        "source_revision_verified": testing.get(
            "source_revision_verified", False
        ),
        "retest_pending": testing.get(
            "retest_pending", False
        ),
        "refinement_attempts": refinement_attempts,
        "semantic_architecture_preservation_proven": False,
    }


# ============================================================
# OVERALL OUTCOME
# ============================================================

def _overall_outcome(
    dimensions: dict,
    metrics: dict,
) -> tuple[str, str]:
    core_statuses = {
        name: dimensions[name]["status"]
        for name in CORE_DIMENSIONS
    }

    repair_status = dimensions[
        "repair"
    ]["status"]

    preservation_status = dimensions[
        "architecture_preservation"
    ]["status"]

    if all(
        status == "passed"
        for status in core_statuses.values()
    ):
        if repair_status in {
            "failed", "insufficient"
        }:
            return (
                "partial_validation",
                "Core checks passed, but recorded repair "
                "governance or post-repair verification "
                "is incomplete.",
            )

        if preservation_status != "passed":
            return (
                "partial_validation",
                "Core checks passed, but structural "
                "preservation evidence is incomplete.",
            )

        return (
            "verified_success",
            "All implemented core governance checks "
            "passed and automated tests were accepted "
            "for the verified current source revision. "
            "Semantic correctness and architecture "
            "preservation are not formally proven.",
        )

    if any(
        status == "failed"
        for status in core_statuses.values()
    ):
        return (
            "failure",
            "At least one required governance or "
            "testing dimension failed.",
        )

    if metrics["passed_dimension_count"] > 0:
        return (
            "partial_validation",
            "Some governance checks passed, but "
            "required evidence remains incomplete.",
        )

    return (
        "insufficient_evidence",
        "There is insufficient accepted evidence "
        "to verify the generated project.",
    )


# ============================================================
# PUBLIC EVALUATION FUNCTION
# ============================================================

@observed_governance
def govern_evaluation(
    state: Mapping[str, Any],
) -> dict:
    """
    Evaluate the current LangGraph state.

    No LLM calls or generated-code execution occur here.
    """
    if not isinstance(state, Mapping):
        state = {}

    requirement_governance = _mapping(
        state.get("requirement_governance")
    )

    architecture = _mapping(
        state.get("architecture_structured")
    )

    pattern_details = _mapping(
        state.get("pattern_details")
    )

    project_design = _mapping(
        state.get("project_design_structured")
    )

    project_validation = _mapping(
        state.get("project_design_validation")
    )

    generation_diagnostics = _mapping(
        state.get("generation_diagnostics")
    )

    test_details = _mapping(
        state.get("test_details")
    )

    review_structured = _mapping(
        state.get("review_structured")
    )

    refinement_attempts = _safe_int(
        state.get("refinement_attempts")
    )

    dimensions = {}

    dimensions["requirements"] = (
        _governance_dimension(
            requirement_governance,
            "Requirement",
        )
    )

    dimensions["architecture"] = (
        _architecture_dimension(
            architecture
        )
    )

    dimensions["patterns"] = (
        _pattern_dimension(
            pattern_details
        )
    )

    dimensions["project_design"] = (
        _governance_dimension(
            project_validation,
            "Project Design",
        )
    )

    dimensions["code_generation"] = (
        _generation_dimension(
            generation_diagnostics
        )
    )

    dimensions["project_completeness"] = (
        _completeness_dimension(
            project_design,
            state.get("generated_files"),
            project_validation,
        )
    )

    current_fingerprint = dimensions[
        "project_completeness"
    ]["evidence"].get("project_fingerprint")

    dimensions["testing"] = (
        _testing_dimension(
            test_details,
            review_structured,
            generation_diagnostics,
            current_fingerprint,
        )
    )

    dimensions["repair"] = (
        _repair_dimension(
            review_structured,
            refinement_attempts,
            dimensions["testing"],
            current_fingerprint,
        )
    )

    dimensions["architecture_preservation"] = (
        _preservation_dimension(
            dimensions["architecture"],
            dimensions["patterns"],
            dimensions["project_design"],
            dimensions["code_generation"],
            dimensions["project_completeness"],
            dimensions["repair"],
        )
    )

    metrics = _aggregate_metrics(
        dimensions,
        refinement_attempts,
    )

    outcome, explanation = _overall_outcome(
        dimensions,
        metrics,
    )

    errors = []
    warnings = []

    for name, dimension in dimensions.items():
        errors.extend(
            f"{name}: {message}"
            for message in dimension.get("errors", [])
        )

        warnings.extend(
            f"{name}: {message}"
            for message in dimension.get("warnings", [])
        )

    accepted = outcome == "verified_success"

    return {
        "valid": accepted,
        "accepted": accepted,
        "evaluation_version": EVALUATION_VERSION,
        "outcome": outcome,
        "outcome_explanation": explanation,
        "dimensions": dimensions,
        "metrics": metrics,
        "errors": _unique(errors),
        "warnings": _unique(warnings),
        "project_fingerprint": current_fingerprint,
        "fingerprint_algorithm": "sha256",
        "tested_project_fingerprint": (
            test_details.get(
                "tested_project_fingerprint"
            )
        ),
        "source_revision_verified": (
            dimensions["testing"]["evidence"].get(
                "source_revision_verified", False
            )
        ),
        "limitations": [
            "Evaluation relies on recorded pipeline evidence.",
            "Deterministic governance does not establish "
            "complete semantic correctness.",
            "Architecture preservation is not formally proven.",
            "GoF pattern conformance is not formally proven.",
            "Passing tests covers only the behavior exercised "
            "by those tests.",
            "Revision fingerprints establish source snapshot "
            "identity, not the authenticity of external evidence.",
            "Evaluation Governance does not execute generated code.",
        ],
    }


# ============================================================
# PUBLIC METRIC FUNCTION
# ============================================================

def calculate_evaluation_metrics(
    state: Mapping[str, Any],
) -> dict:
    """
    Return the deterministic evaluation metrics.
    """
    return govern_evaluation(state)["metrics"]


# ============================================================
# HUMAN-READABLE REPORT
# ============================================================

def generate_evaluation_report(
    evaluation: dict,
) -> str:
    """
    Format a structured evaluation for Streamlit
    and thesis experiment reporting.
    """
    if not isinstance(evaluation, dict):
        return (
            "EVALUATION REPORT\n"
            "Evaluation evidence is malformed."
        )

    dimensions = _mapping(
        evaluation.get("dimensions")
    )

    metrics = _mapping(
        evaluation.get("metrics")
    )

    lines = [
        "=" * 72,
        "CONSTRAINT-GOVERNED SOFTWARE EVALUATION",
        "=" * 72,
        "",
        "Evaluation version: "
        + str(evaluation.get(
            "evaluation_version", "unknown"
        )),
        "Overall outcome: "
        + str(evaluation.get(
            "outcome", "insufficient_evidence"
        )),
        "Final acceptance: "
        + str(evaluation.get(
            "accepted", False
        )),
        "",
        str(evaluation.get(
            "outcome_explanation", ""
        )),
        "",
        "SOURCE REVISION VERIFICATION",
        "-" * 72,
        "Current project fingerprint: "
        + str(evaluation.get(
            "project_fingerprint"
        )),
        "Tested project fingerprint: "
        + str(evaluation.get(
            "tested_project_fingerprint"
        )),
        "Source revision verified: "
        + str(evaluation.get(
            "source_revision_verified", False
        )),
        "",
        "EVALUATION DIMENSIONS",
        "-" * 72,
    ]

    for name in DIMENSION_NAMES:
        dimension = _mapping(
            dimensions.get(name)
        )

        if not dimension:
            continue

        lines.extend([
            "",
            name.replace("_", " ").title(),
            "  Status: "
            + str(dimension.get(
                "status", "insufficient"
            )),
            "  "
            + str(dimension.get(
                "explanation", ""
            )),
        ])

        if name == "project_completeness":
            evidence = _mapping(dimension.get('evidence'))
            lines.extend([
                "  Candidate file plan: " + str(evidence.get('candidate_status', 'unreviewed')),
                "  Candidate files: " + str(evidence.get('candidate_file_count', 0)),
                "  Approved file contract: " + str(evidence.get('approved_file_count', 0)),
                "  Generated files: " + str(evidence.get('actual_file_count', 0)),
                "  Completeness: " + str(evidence.get('completeness_percentage')),
            ])

        dimension_errors = _messages(
            dimension.get("errors")
        )

        for error in dimension_errors[:5]:
            lines.append(
                "  Error: " + error
            )

    lines.extend([
        "",
        "QUANTITATIVE METRICS",
        "-" * 72,
    ])

    for key, value in metrics.items():
        if isinstance(value, (list, dict)):
            continue

        lines.append(
            f"{key}: {value}"
        )

    errors = _messages(
        evaluation.get("errors")
    )

    warnings = _messages(
        evaluation.get("warnings")
    )

    if errors:
        lines.extend([
            "",
            "GOVERNANCE ERRORS",
            "-" * 72,
        ])

        lines.extend(
            "- " + error
            for error in errors[:MAX_REPORT_ERRORS]
        )

    if warnings:
        lines.extend([
            "",
            "WARNINGS",
            "-" * 72,
        ])

        lines.extend(
            "- " + warning
            for warning in warnings[:MAX_REPORT_WARNINGS]
        )

    limitations = _messages(
        evaluation.get("limitations")
    )

    if limitations:
        lines.extend([
            "",
            "RESEARCH LIMITATIONS",
            "-" * 72,
        ])

        lines.extend(
            "- " + limitation
            for limitation in limitations
        )

    lines.extend([
        "",
        "=" * 72,
        "END OF EVALUATION REPORT",
        "=" * 72,
    ])

    return "\n".join(lines)
