
"""
Constraint-Governed Repair Governance
=====================================

Deterministic governance for LLM-generated software repairs.

Public functions:
    govern_repair_proposal(...)
    apply_governed_repairs(...)
    govern_repaired_project(...)

Responsibilities:
    1. Validate repair proposal structure.
    2. Restrict repairs to approved project files.
    3. Reject unsafe paths and duplicate repairs.
    4. Require complete replacement file contents.
    5. Validate source syntax and configuration.
    6. Detect unchanged or suspicious repairs.
    7. Preserve the approved project file set.
    8. Revalidate the entire repaired project.
    9. Require retesting after accepted changes.

Limitations:
    Static validation does not prove semantic correctness,
    architecture preservation, or GoF pattern correctness.

This module never executes generated code.
"""
from agent.diagnostics import log_exception, observed_governance

import ast
import hashlib
import json
import re

from pathlib import PurePosixPath
from typing import Any

from agent.nodes.code_generation_governance import (
    govern_generated_file,
    govern_generated_project,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_REPAIRS_PER_ATTEMPT = 30
MAX_REPAIR_CONTENT_CHARS = 120000
MAX_TOTAL_REPAIR_CHARS = 1000000
MAX_REPAIR_REASON_CHARS = 5000
MAX_REPAIR_SUMMARY_CHARS = 10000

FORBIDDEN_PLACEHOLDERS = (
    "implementation goes here",
    "your code here",
    "complete this later",
    "implement this logic",
    "placeholder implementation",
)

TEST_WEAKENING_MARKERS = (
    "pytest.skip(",
    "pytest.xfail(",
    "@unittest.skip",
    "test.skip(",
    "test.only(",
    "describe.skip(",
    "describe.only(",
    "it.skip(",
    "it.only(",
)

CONFIG_FILES = {
    "package.json",
    "requirements.txt",
    "pyproject.toml",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "cargo.toml",
    "go.mod",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _unique(values: list) -> list:
    return list(dict.fromkeys(values))


def _hash_content(content: str) -> str:
    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def _normalize_path(value: Any) -> str:
    """
    Validate a project-relative POSIX path.

    Unsafe paths are rejected rather than repaired.
    """
    if not isinstance(value, str):
        return ""

    path = value.strip()

    if not path:
        return ""

    if any(ord(char) < 32 for char in path):
        return ""

    if path.startswith(("/", "\\")):
        return ""

    if re.match(r"^[A-Za-z]:", path):
        return ""

    if "\\" in path:
        return ""

    parts = path.split("/")

    if ".." in parts or "" in parts:
        return ""

    parts = [
        part for part in parts
        if part != "."
    ]

    return "/".join(parts)


def _is_test_file(filepath: str) -> bool:
    path = PurePosixPath(filepath.lower())

    name = path.name

    return (
        any(
            part in {
                "test",
                "tests",
                "__tests__",
                "spec",
                "specs",
            }
            for part in path.parts
        )
        or name.startswith("test_")
        or "_test." in name
        or ".test." in name
        or ".spec." in name
    )


def _approved_paths(
    project_design: dict,
) -> tuple[set[str], list[str]]:
    errors = []
    paths = set()

    if not isinstance(project_design, dict):
        return set(), [
            "Project design must be an object."
        ]

    files = project_design.get("files")

    if not isinstance(files, list) or not files:
        return set(), [
            "Project design has no approved file list."
        ]

    for index, item in enumerate(files):
        if not isinstance(item, dict):
            errors.append(
                f"files[{index}] is not an object."
            )
            continue

        path = _normalize_path(
            item.get("path")
        )

        if not path:
            errors.append(
                f"files[{index}] has an unsafe path."
            )
            continue

        if path in paths:
            errors.append(
                f"Duplicate approved path: {path}"
            )

        paths.add(path)

    return paths, _unique(errors)


def _normalize_file_map(
    files: Any,
    label: str,
) -> tuple[dict, list[str]]:
    errors = []
    normalized = {}

    if not isinstance(files, dict):
        return {}, [
            f"{label} must be a dictionary."
        ]

    for raw_path, content in files.items():
        path = _normalize_path(raw_path)

        if not path:
            errors.append(
                f"{label} contains unsafe path: {raw_path!r}"
            )
            continue

        if path in normalized:
            errors.append(
                f"{label} contains duplicate path: {path}"
            )
            continue

        if not isinstance(content, str):
            errors.append(
                f"{label}: {path} must contain text."
            )
            continue

        normalized[path] = content

    return normalized, _unique(errors)


# ============================================================
# TEST FAILURE EVIDENCE
# ============================================================

def _failure_evidence(
    test_details: Any,
) -> dict:
    """
    Summarize available Tester evidence.

    This is diagnostic classification, not a guarantee
    that a particular code change will fix the failure.
    """
    if not isinstance(test_details, dict):
        return {
            "available": False,
            "status": "unknown",
            "execution_occurred": False,
            "failed_commands": [],
            "errors": [],
            "environment_only": False,
        }

    records = test_details.get(
        "command_results",
        [],
    )

    if not isinstance(records, list):
        records = []

    failed_commands = [
        record
        for record in records
        if isinstance(record, dict)
        and record.get("passed") is not True
    ]

    execution_occurred = any(
        record.get("executed") is True
        for record in records
        if isinstance(record, dict)
    )

    errors = test_details.get(
        "errors",
        [],
    )

    if not isinstance(errors, list):
        errors = []

    errors = [
        str(error)
        for error in errors
        if str(error).strip()
    ]

    evidence_text = " ".join(
        errors
        + [
            str(record.get("error", ""))
            for record in failed_commands
        ]
    ).lower()

    environment_markers = (
        "execution is disabled",
        "execution not authorized",
        "required executable is unavailable",
        "test runner unavailable",
        "no automated test commands",
        "no executable build or test commands",
    )

    environment_only = (
        not execution_occurred
        and any(
            marker in evidence_text
            for marker in environment_markers
        )
    )

    return {
        "available": bool(test_details),
        "status": test_details.get(
            "status",
            "unknown",
        ),
        "execution_occurred": execution_occurred,
        "failed_commands": failed_commands,
        "errors": errors,
        "environment_only": environment_only,
    }


# ============================================================
# REPAIR PROPOSAL GOVERNANCE
# ============================================================

@observed_governance
def govern_repair_proposal(
    repair_response: dict,
    project_design: dict,
    generated_files: dict,
    test_details: dict | None = None,
    architecture: dict | None = None,
    pattern_details: dict | None = None,
    generation_diagnostics: dict | None = None,
) -> dict:
    """
    Validate an LLM repair proposal.

    Accepted proposal format:

    {
        "summary": "...",
        "repairs": [
            {
                "path": "src/module.py",
                "reason": "...",
                "content": "complete file contents"
            }
        ]
    }

    Zero repairs are allowed for justified non-code failures.
    """
    errors = []
    warnings = []

    authorized, authorization_errors = (
        _approved_paths(project_design)
    )

    errors.extend(authorization_errors)

    original, original_errors = (
        _normalize_file_map(
            generated_files,
            "Generated files",
        )
    )

    errors.extend(original_errors)

    unauthorized_original = (
        set(original) - authorized
    )

    if unauthorized_original:
        errors.append(
            "Original project contains unauthorized files: "
            + ", ".join(sorted(unauthorized_original))
        )

    architecture = (
        architecture
        if isinstance(architecture, dict)
        else {}
    )

    pattern_details = (
        pattern_details
        if isinstance(pattern_details, dict)
        else {}
    )

    generation_diagnostics = (
        generation_diagnostics
        if isinstance(generation_diagnostics, dict)
        else {}
    )

    if architecture:
        validation = architecture.get(
            "validation",
            {},
        )

        if (
            not isinstance(validation, dict)
            or validation.get("valid") is not True
        ):
            errors.append(
                "Architecture governance has not passed."
            )

    if pattern_details:
        validation = pattern_details.get(
            "validation",
            {},
        )

        if (
            not isinstance(validation, dict)
            or validation.get("valid") is not True
        ):
            errors.append(
                "Pattern governance has not passed."
            )

    if generation_diagnostics:
        if (
            generation_diagnostics.get("complete")
            is not True
        ):
            warnings.append(
                "Original project generation was incomplete."
            )

    if not isinstance(repair_response, dict):
        repair_response = {}
        errors.append(
            "Repair response must be an object."
        )

    unexpected_fields = (
        set(repair_response)
        - {"summary", "repairs"}
    )

    if unexpected_fields:
        errors.append(
            "Unsupported repair response fields: "
            + ", ".join(sorted(unexpected_fields))
        )

    summary = _text(
        repair_response.get("summary")
    )

    if not summary:
        errors.append(
            "Repair summary is missing."
        )

    if len(summary) > MAX_REPAIR_SUMMARY_CHARS:
        errors.append(
            "Repair summary exceeds size limit."
        )

    repairs = repair_response.get("repairs")

    if not isinstance(repairs, list):
        repairs = []
        errors.append(
            "Repairs must be a list."
        )

    if len(repairs) > MAX_REPAIRS_PER_ATTEMPT:
        errors.append(
            "Too many repairs in one attempt."
        )

    evidence = _failure_evidence(
        test_details
    )

    if not evidence["available"]:
        errors.append(
            "Tester evidence is missing."
        )

    if evidence["environment_only"] and repairs:
        errors.append(
            "Environmental failure does not justify "
            "source-code modification."
        )

    if (
        evidence["status"] == "passed"
        and repairs
    ):
        errors.append(
            "Repairs are not justified when "
            "the Tester already passed."
        )

    if not repairs and len(summary) < 12:
        errors.append(
            "Zero-repair diagnosis needs an explanation."
        )

    normalized_repairs = []
    seen_paths = set()
    total_chars = 0

    for index, repair in enumerate(repairs):
        if not isinstance(repair, dict):
            errors.append(
                f"repairs[{index}] must be an object."
            )
            continue

        unexpected = (
            set(repair)
            - {"path", "reason", "content"}
        )

        if unexpected:
            errors.append(
                f"repairs[{index}] contains "
                "unsupported fields."
            )

        filepath = _normalize_path(
            repair.get("path")
        )

        reason = _text(
            repair.get("reason")
        )

        content = repair.get("content")

        if not filepath:
            errors.append(
                f"repairs[{index}] has an unsafe path."
            )
            continue

        if filepath in seen_paths:
            errors.append(
                f"Duplicate repair path: {filepath}"
            )
            continue

        seen_paths.add(filepath)

        if filepath not in authorized:
            errors.append(
                f"Repair path is not approved: {filepath}"
            )

        if not reason:
            errors.append(
                f"Repair for {filepath} has no reason."
            )

        if len(reason) > MAX_REPAIR_REASON_CHARS:
            errors.append(
                f"Repair reason for {filepath} "
                "exceeds size limit."
            )

        if not isinstance(content, str):
            errors.append(
                f"Repair content for {filepath} "
                "must be text."
            )
            continue

        total_chars += len(content)

        if len(content) > MAX_REPAIR_CONTENT_CHARS:
            errors.append(
                f"Repair content for {filepath} "
                "exceeds size limit."
            )

        if not content.strip():
            errors.append(
                f"Repair content for {filepath} is empty."
            )

        if (
            content.strip().startswith("```")
            or content.strip().endswith("```")
        ):
            errors.append(
                f"Repair for {filepath} contains "
                "Markdown code fences."
            )

        for phrase in FORBIDDEN_PLACEHOLDERS:
            if phrase in content.lower():
                errors.append(
                    f"Repair for {filepath} contains "
                    f"placeholder text: {phrase}"
                )

        if (
            filepath in original
            and original[filepath] == content
        ):
            errors.append(
                f"Repair for {filepath} makes no changes."
            )

        # ----------------------------------------------------
        # REUSE CODE GENERATION GOVERNANCE
        # ----------------------------------------------------

        try:
            file_verdict = govern_generated_file(
                filepath=filepath,
                content=content,
                project_design=project_design,
                architecture=architecture,
                pattern_details=pattern_details,
                generated_files=original,
            )

            if file_verdict.get("valid") is not True:
                errors.extend(
                    f"{filepath}: {error}"
                    for error in file_verdict.get(
                        "errors",
                        [],
                    )
                )

            warnings.extend(
                f"{filepath}: {warning}"
                for warning in file_verdict.get(
                    "warnings",
                    [],
                )
            )

        except Exception as error:
            log_exception(__name__)
            errors.append(
                f"File governance failed for "
                f"{filepath}: {error}"
            )

        # ----------------------------------------------------
        # TEST-WEAKENING CHECKS
        # ----------------------------------------------------

        if _is_test_file(filepath):
            old_content = original.get(
                filepath,
                "",
            ).lower()

            new_content = content.lower()

            introduced = [
                marker
                for marker in TEST_WEAKENING_MARKERS
                if (
                    marker in new_content
                    and marker not in old_content
                )
            ]

            if introduced:
                errors.append(
                    f"Repair to test file {filepath} "
                    "introduces possible test weakening: "
                    + ", ".join(introduced)
                )

            warnings.append(
                f"Test file {filepath} was modified. "
                "Assertion quality must be checked "
                "independently."
            )

        if (
            PurePosixPath(filepath).name.lower()
            in CONFIG_FILES
        ):
            warnings.append(
                f"Configuration file {filepath} changed. "
                "Dependency and technology consistency "
                "requires review."
            )

        normalized_repairs.append({
            "path": filepath,
            "reason": reason,
            "content": content,
            "original_hash": (
                _hash_content(original[filepath])
                if filepath in original
                else None
            ),
            "replacement_hash": _hash_content(content),
        })

    if total_chars > MAX_TOTAL_REPAIR_CHARS:
        errors.append(
            "Total repair content exceeds size limit."
        )

    return {
        "valid": not errors,
        "accepted": not errors,
        "errors": _unique(errors),
        "warnings": _unique(warnings),
        "summary": summary,
        "normalized_repairs": normalized_repairs,
        "repair_count": len(normalized_repairs),
        "repaired_paths": [
            repair["path"]
            for repair in normalized_repairs
        ],
        "zero_repair": not normalized_repairs,
        "requires_retest": bool(normalized_repairs),
        "failure_evidence": evidence,
        "limitations": [
            "Static validation cannot prove semantic "
            "architecture preservation.",
            "Test-weakening checks are heuristic.",
            "Accepted repairs have not been executed.",
        ],
    }


# ============================================================
# APPLY GOVERNED REPAIRS
# ============================================================

def apply_governed_repairs(
    generated_files: dict,
    repair_response: dict,
    governance_verdict: dict,
) -> dict:
    """
    Apply only a previously accepted repair proposal.

    Returns a new file mapping without mutating the original.
    """
    if not isinstance(governance_verdict, dict):
        raise ValueError(
            "Repair governance verdict is missing."
        )

    if governance_verdict.get("accepted") is not True:
        raise ValueError(
            "Repair proposal was not accepted."
        )

    original, errors = _normalize_file_map(
        generated_files,
        "Generated files",
    )

    if errors:
        raise ValueError(
            "; ".join(errors)
        )

    if not isinstance(repair_response, dict):
        raise ValueError(
            "Repair response is malformed."
        )

    submitted = repair_response.get(
        "repairs",
        [],
    )

    accepted = governance_verdict.get(
        "normalized_repairs",
        [],
    )

    if not isinstance(submitted, list):
        raise ValueError(
            "Submitted repairs must be a list."
        )

    if not isinstance(accepted, list):
        raise ValueError(
            "Accepted repairs must be a list."
        )

    submitted_map = {}

    for item in submitted:
        if not isinstance(item, dict):
            raise ValueError(
                "Submitted repair entry is malformed."
            )

        path = _normalize_path(
            item.get("path")
        )

        if not path or path in submitted_map:
            raise ValueError(
                "Invalid or duplicate submitted path."
            )

        submitted_map[path] = item

    accepted_map = {}

    for item in accepted:
        if not isinstance(item, dict):
            raise ValueError(
                "Accepted repair entry is malformed."
            )

        path = _normalize_path(
            item.get("path")
        )

        if not path or path in accepted_map:
            raise ValueError(
                "Invalid or duplicate accepted path."
            )

        accepted_map[path] = item

    if set(submitted_map) != set(accepted_map):
        raise ValueError(
            "Submitted repair paths differ "
            "from approved repair paths."
        )

    result = dict(original)

    for path, approved in accepted_map.items():
        submitted_item = submitted_map[path]

        if (
            submitted_item.get("content")
            != approved.get("content")
        ):
            raise ValueError(
                f"Repair content changed after "
                f"governance acceptance: {path}"
            )

        if (
            _text(submitted_item.get("reason"))
            != approved.get("reason")
        ):
            raise ValueError(
                f"Repair reason changed after "
                f"governance acceptance: {path}"
            )

        expected_original_hash = approved.get(
            "original_hash"
        )

        if expected_original_hash is None:
            if path in result:
                raise ValueError(
                    f"File unexpectedly exists: {path}"
                )

        else:
            if path not in result:
                raise ValueError(
                    f"Original file is missing: {path}"
                )

            current_hash = _hash_content(
                result[path]
            )

            if current_hash != expected_original_hash:
                raise ValueError(
                    f"Original file changed after "
                    f"governance acceptance: {path}"
                )

        result[path] = approved["content"]

    return result


# ============================================================
# REPAIRED PROJECT GOVERNANCE
# ============================================================

@observed_governance
def govern_repaired_project(
    original_files: dict,
    repaired_files: dict,
    project_design: dict,
    architecture: dict | None = None,
    pattern_details: dict | None = None,
    generation_diagnostics: dict | None = None,
) -> dict:
    """
    Validate the complete repaired project.

    Existing files cannot be deleted.
    New files are permitted only if Project Designer
    already approved them.

    Accepted projects must be retested.
    """
    errors = []
    warnings = []

    authorized, authorization_errors = (
        _approved_paths(project_design)
    )

    errors.extend(authorization_errors)

    original, original_errors = (
        _normalize_file_map(
            original_files,
            "Original files",
        )
    )

    repaired, repaired_errors = (
        _normalize_file_map(
            repaired_files,
            "Repaired files",
        )
    )

    errors.extend(original_errors)
    errors.extend(repaired_errors)

    original_paths = set(original)
    repaired_paths = set(repaired)

    deleted = sorted(
        original_paths - repaired_paths
    )

    missing = sorted(
        authorized - repaired_paths
    )

    unauthorized = sorted(
        repaired_paths - authorized
    )

    if deleted:
        errors.append(
            "Repair deleted existing files: "
            + ", ".join(deleted)
        )

    if missing:
        errors.append(
            "Repaired project is missing approved files: "
            + ", ".join(missing)
        )

    if unauthorized:
        errors.append(
            "Repaired project contains unauthorized files: "
            + ", ".join(unauthorized)
        )

    changed = sorted(
        path
        for path in original_paths & repaired_paths
        if original[path] != repaired[path]
    )

    created = sorted(
        repaired_paths - original_paths
    )

    if not changed and not created:
        warnings.append(
            "Repair made no changes to project files."
        )

    # --------------------------------------------------------
    # REVALIDATE ENTIRE PROJECT
    # --------------------------------------------------------

    try:
        project_verdict = govern_generated_project(
            generated_files=repaired,
            project_design=project_design,
            architecture=architecture,
            pattern_details=pattern_details,
        )

        if project_verdict.get("valid") is not True:
            errors.extend(
                project_verdict.get(
                    "errors",
                    [],
                )
            )

        warnings.extend(
            project_verdict.get(
                "warnings",
                [],
            )
        )

    except Exception as error:
        log_exception(__name__)
        project_verdict = {
            "valid": False,
            "errors": [
                f"Project revalidation failed: {error}"
            ],
        }

        errors.extend(
            project_verdict["errors"]
        )

    if generation_diagnostics:
        if (
            isinstance(generation_diagnostics, dict)
            and generation_diagnostics.get("complete")
            is not True
        ):
            warnings.append(
                "Original generation was incomplete. "
                "Repaired project requires fresh "
                "generation governance and testing."
            )

    return {
        "valid": not errors,
        "accepted_for_retest": not errors,
        "errors": _unique(errors),
        "warnings": _unique(warnings),
        "expected_file_count": len(authorized),
        "actual_file_count": len(repaired),
        "changed_files": changed,
        "created_files": created,
        "deleted_files": deleted,
        "missing_files": missing,
        "unauthorized_files": unauthorized,
        "requires_retest": bool(
            changed or created
        ),
        "tests_executed": False,
        "project_governance": project_verdict,
        "limitations": [
            "Static project validation does not prove "
            "functional correctness.",
            "Architecture and GoF pattern semantics "
            "require independent verification.",
            "Accepted repairs require fresh build/test "
            "execution before final acceptance.",
        ],
    }
