
"""
Constraint-Governed Code Reviewer and Refiner
=============================================

LangGraph entry point:
    refine_code(state: AgentState) -> AgentState

Pipeline:
    Executed Tester failure
        -> LLM repair proposal
        -> Repair Proposal Governance
        -> Governed repair application
        -> Repaired Project Governance
        -> Approved revision fingerprint
        -> Fresh generation diagnostics
        -> Tester retest

A governed repair is not a passing project.

The Reviewer increments refinement_attempts only after
accepting a changed project for retesting.

The Tester must independently verify and execute the
approved repaired revision.
"""

from __future__ import annotations
from agent.diagnostics import invoke_llm, log_exception, observed_stage

import json
import re

from pathlib import PurePosixPath
from typing import Any

from agent.state import AgentState
from agent.model.llama_llm import get_llama_model

from agent.nodes.code_generation_governance import (
    govern_generated_project,
)

from agent.nodes.repair_governance import (
    govern_repair_proposal,
    apply_governed_repairs,
    govern_repaired_project,
)

from agent.nodes.tester import (
    compute_project_fingerprint,
)


MAX_REPAIR_ATTEMPTS = 2
MAX_REFINEMENT_CYCLES = 3

MAX_PROJECT_CONTEXT_CHARS = 35000
MAX_DIAGNOSTIC_CHARS = 18000
MAX_RESPONSE_CHARS = 500000
MAX_PREVIOUS_RESPONSE_CHARS = 10000


# ============================================================
# HELPERS
# ============================================================

def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _unique(values: list) -> list:
    result = []
    seen = set()

    for value in values:
        marker = repr(value)

        if marker not in seen:
            seen.add(marker)
            result.append(value)

    return result


def _truncate(value: Any, limit: int) -> str:
    text = str(value or "")

    if len(text) <= limit:
        return text

    return (
        text[:limit]
        + f"\n...[truncated {len(text) - limit} characters]"
    )


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            item if isinstance(item, str)
            else str(item.get("text", ""))
            if isinstance(item, dict)
            else str(item)
            for item in content
        )

    return str(content)


def _normalize_path(value: Any) -> str:
    if not isinstance(value, str):
        return ""

    path = value.strip()

    if (
        not path
        or path.startswith(("/", "\\"))
        or "\\" in path
        or re.match(r"^[A-Za-z]:", path)
        or any(ord(c) < 32 for c in path)
    ):
        return ""

    parts = path.split("/")

    if any(part in {"", ".", ".."} for part in parts):
        return ""

    return str(PurePosixPath(path))


def _validated_file_map(
    value: Any,
) -> tuple[dict[str, str], list[str]]:
    if not isinstance(value, dict):
        return {}, [
            "Generated files must be a dictionary."
        ]

    files = {}
    errors = []

    for raw_path, content in value.items():
        path = _normalize_path(raw_path)

        if not path:
            errors.append(
                f"Unsafe generated file path: {raw_path!r}"
            )
            continue

        if path in files:
            errors.append(
                f"Duplicate normalized file path: {path}"
            )
            continue

        if not isinstance(content, str):
            errors.append(
                f"Generated file must contain text: {path}"
            )
            continue

        files[path] = content

    return files, _unique(errors)


def _authorized_files(
    project_design: dict,
) -> dict[str, dict]:
    result = {}

    for item in _list(project_design.get("files")):
        if not isinstance(item, dict):
            continue

        path = _normalize_path(item.get("path"))

        if path:
            result[path] = item

    return result


def _build_generated_code(
    generated_files: dict[str, str],
) -> str:
    sections = []

    for path in sorted(generated_files):
        sections.append(
            "# " + "=" * 60 + "\n"
            f"# FILE: {path}\n"
            "# " + "=" * 60 + "\n"
            + generated_files[path]
        )

    return "\n\n".join(sections)


def _extract_json(response_text: str) -> dict:
    text = response_text.strip()

    fence = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if fence:
        text = fence.group(1).strip()

    try:
        parsed = json.loads(text)

        if isinstance(parsed, dict):
            return parsed

    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()

    for index, char in enumerate(text):
        if char != "{":
            continue

        try:
            parsed, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue

        if isinstance(parsed, dict):
            return parsed

    raise ValueError(
        "No valid repair JSON object was found."
    )


# ============================================================
# TEST EVIDENCE
# ============================================================

def _failed_commands(test_details: dict) -> list[dict]:
    return [
        record
        for record in _list(
            test_details.get("command_results")
        )
        if isinstance(record, dict)
        and record.get("executed") is True
        and record.get("passed") is False
    ]


def _tests_accepted(test_details: dict) -> bool:
    governance = _dict(
        test_details.get("test_governance")
    )

    return (
        test_details.get("status") == "passed"
        and governance.get("valid") is True
        and governance.get("accepted") is True
        and governance.get("acceptance_level")
        == "tests_passed"
        and test_details.get(
            "source_revision_verified"
        ) is True
    )


def _has_actionable_failure_evidence(
    test_details: dict,
) -> bool:
    return bool(_failed_commands(test_details))


def _diagnostic_context(
    test_details: dict,
    test_results: str,
) -> str:
    failures = []

    for record in _failed_commands(test_details):
        failures.append({
            "phase": record.get("phase"),
            "command": record.get("command"),
            "return_code": record.get("return_code"),
            "timed_out": record.get("timed_out"),
            "error": record.get("error"),
            "stdout": _truncate(
                record.get("stdout"), 5000
            ),
            "stderr": _truncate(
                record.get("stderr"), 5000
            ),
        })

    payload = {
        "status": test_details.get("status"),
        "errors": _list(
            test_details.get("errors")
        ),
        "failed_commands": failures,
        "tested_project_fingerprint": (
            test_details.get(
                "tested_project_fingerprint"
            )
        ),
        "source_revision_verified": (
            test_details.get(
                "source_revision_verified"
            )
        ),
        "test_governance": _dict(
            test_details.get("test_governance")
        ),
    }

    combined = (
        "STRUCTURED TEST EVIDENCE:\n"
        + json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        + "\n\nTEST REPORT:\n"
        + _truncate(test_results, 7000)
    )

    return _truncate(
        combined,
        MAX_DIAGNOSTIC_CHARS,
    )


def _repair_targets(
    generated_files: dict,
    project_design: dict,
    test_details: dict,
) -> list[dict]:
    authorized = _authorized_files(project_design)
    targets = []

    diagnostics = "\n".join(
        str(record.get("stderr", ""))
        + "\n"
        + str(record.get("stdout", ""))
        + "\n"
        + str(record.get("error", ""))
        for record in _failed_commands(test_details)
    ).replace("\\", "/").lower()

    for path in sorted(authorized):
        if path not in generated_files:
            targets.append({
                "file": path,
                "type": "missing_file",
                "reason": (
                    "Required by approved project design."
                ),
            })
            continue

        filename = PurePosixPath(path).name.lower()

        if (
            path.lower() in diagnostics
            or filename in diagnostics
        ):
            targets.append({
                "file": path,
                "type": "existing_file",
                "reason": (
                    "Referenced by an executed failing command."
                ),
            })

    return targets


# ============================================================
# UPSTREAM CONTRACTS
# ============================================================

def _validate_upstream(
    state: AgentState,
    files: dict,
    file_errors: list[str],
) -> list[str]:
    errors = list(file_errors)

    if not _text(state.get("requirement")):
        errors.append(
            "Original requirement is missing."
        )

    requirement_governance = _dict(
        state.get("requirement_governance")
    )

    if requirement_governance.get("valid") is not True:
        errors.append(
            "Requirement Governance has not passed."
        )

    if not _dict(state.get("analysis_structured")):
        errors.append(
            "Requirement analysis is missing."
        )

    for state_key, label in (
        ("architecture_structured", "Architecture"),
        ("pattern_details", "Pattern"),
    ):
        item = _dict(state.get(state_key))
        validation = _dict(item.get("validation"))

        if validation.get("valid") is not True:
            errors.append(
                f"{label} Governance has not passed."
            )

    if not _dict(
        state.get("project_design_structured")
    ):
        errors.append(
            "Project design is missing."
        )

    design_validation = _dict(
        state.get("project_design_validation")
    )

    if design_validation.get("valid") is not True:
        errors.append(
            "Project Design Governance has not passed."
        )

    if not files:
        errors.append(
            "No generated source files are available."
        )

    if not _dict(state.get("test_details")):
        errors.append(
            "Tester diagnostics are missing."
        )

    return _unique(errors)


# ============================================================
# PROJECT CONTEXT
# ============================================================

def _project_context(
    generated_files: dict[str, str],
) -> str:
    sections = []
    omitted = []
    total = 0

    for path in sorted(generated_files):
        section = (
            f"\n===== FILE: {path} =====\n"
            + generated_files[path]
            + "\n"
        )

        if total + len(section) > MAX_PROJECT_CONTEXT_CHARS:
            omitted.append(path)
            continue

        sections.append(section)
        total += len(section)

    if omitted:
        sections.append(
            "\nFILES OMITTED FROM PROMPT CONTEXT:\n"
            + "\n".join(omitted)
            + "\nThese files still exist."
        )

    return "\n".join(sections)


# ============================================================
# REPAIR PROMPT
# ============================================================

def _build_repair_prompt(
    *,
    requirement: str,
    analysis: dict,
    architecture: dict,
    pattern_details: dict,
    project_design: dict,
    generated_files: dict,
    test_details: dict,
    test_results: str,
    targets: list[dict],
    previous_response: str = "",
    previous_errors: list[str] | None = None,
) -> str:
    retry_section = ""

    if previous_errors:
        retry_section = (
            "\nPREVIOUS PROPOSAL REJECTED:\n"
            + json.dumps(
                previous_errors,
                indent=2,
                ensure_ascii=False,
            )
            + "\nPREVIOUS RESPONSE:\n"
            + _truncate(
                previous_response,
                MAX_PREVIOUS_RESPONSE_CHARS,
            )
        )

    return f"""
ROLE
You are the Code Reviewer and Refiner in a
constraint-governed architecture-preserving
software generation system.

OBJECTIVE
Diagnose executed build/test failures and propose
the smallest justified complete-file repairs.

AUTHORITY
- Original requirements define behavior.
- Validated architecture defines structure.
- Approved patterns define pattern usage.
- Project design defines the authorized file set.
- Tester evidence identifies observed failures.

ORIGINAL REQUIREMENT
{requirement}

REQUIREMENT ANALYSIS
{json.dumps(analysis, indent=2, ensure_ascii=False)}

APPROVED ARCHITECTURE
{json.dumps(architecture, indent=2, ensure_ascii=False)}

APPROVED PATTERNS
{json.dumps(pattern_details, indent=2, ensure_ascii=False)}

APPROVED PROJECT DESIGN
{json.dumps(project_design, indent=2, ensure_ascii=False)}

AUTHORIZED FILES
{json.dumps(_authorized_files(project_design), indent=2)}

TESTER EVIDENCE
{_diagnostic_context(test_details, test_results)}

POTENTIAL REPAIR TARGETS
{json.dumps(targets, indent=2)}

CURRENT SOURCE
{_project_context(generated_files)}

{retry_section}

MANDATORY REPAIR RULES
1. Repair only failures supported by executed evidence.
2. Return complete replacement file contents.
3. Never return diffs or partial files.
4. Do not create unauthorized files.
5. Do not delete approved files.
6. Preserve approved architecture and patterns.
7. Preserve language, framework, and dependencies.
8. Do not weaken, delete, or bypass tests.
9. Do not replace behavior with stubs or placeholders.
10. Do not hard-code successful outputs.
11. Do not introduce unnecessary dependencies.
12. Do not claim the project passes.
13. If source repair is unjustified, return zero repairs.
14. The repaired project must pass governance and retesting.

OUTPUT
Return exactly one JSON object:

{{
  "summary": "Diagnosis and repair decision",
  "repairs": [
    {{
      "path": "approved/relative/path.py",
      "reason": "Specific observed failure",
      "content": "Complete replacement file contents"
    }}
  ]
}}

For no repair:

{{
  "summary": "Why no source repair is justified",
  "repairs": []
}}

Return JSON only.
""".strip()


# ============================================================
# REVIEW RECORD
# ============================================================

def _review_record(
    *,
    status: str,
    diagnosis: str,
    tester_status: str,
    test_errors: list[str],
    targets: list[dict] | None = None,
    refined_files: list[str] | None = None,
    created_files: list[str] | None = None,
    rejected_attempts: list[dict] | None = None,
    remaining_issues: list[str] | None = None,
    requires_retest: bool = False,
    upstream_valid: bool = False,
    proposal_governance: dict | None = None,
    project_governance: dict | None = None,
    attempts_used: int = 0,
    refinement_attempts: int = 0,
    approved_project_fingerprint: str | None = None,
    original_project_fingerprint: str | None = None,
) -> dict:
    refined_files = refined_files or []
    created_files = created_files or []

    return {
        "status": status,
        "diagnosis": diagnosis,
        "suggested_repair_targets": targets or [],
        "files_refined": len(refined_files),
        "files_created": len(created_files),
        "refined_files": refined_files,
        "created_files": created_files,
        "rejected_attempts": rejected_attempts or [],
        "remaining_issues": remaining_issues or [],
        "original_test_status": tester_status,
        "original_test_errors": test_errors,
        "requires_retest": requires_retest,
        "upstream_contracts_valid": upstream_valid,
        "proposal_governance": (
            proposal_governance or {}
        ),
        "project_governance": (
            project_governance or {}
        ),
        "attempts_used": attempts_used,
        "refinement_attempts": refinement_attempts,
        "tests_executed_after_repair": False,
        "approved_project_fingerprint": (
            approved_project_fingerprint
        ),
        "original_project_fingerprint": (
            original_project_fingerprint
        ),
        "fingerprint_algorithm": "sha256",
        "repair_accepted_for_retest": (
            status == "refined"
            and requires_retest
        ),
    }


def _review_text(record: dict) -> str:
    lines = [
        "CONSTRAINT-GOVERNED CODE REVIEW",
        "=" * 65,
        f"Status: {record['status']}",
        f"Diagnosis: {record['diagnosis']}",
        (
            "Original Tester status: "
            f"{record['original_test_status']}"
        ),
        f"Files refined: {record['files_refined']}",
        f"Files created: {record['files_created']}",
        f"Retest required: {record['requires_retest']}",
        (
            "Refinement cycles: "
            f"{record['refinement_attempts']}"
        ),
        (
            "Original revision: "
            f"{record['original_project_fingerprint']}"
        ),
        (
            "Approved revision: "
            f"{record['approved_project_fingerprint']}"
        ),
    ]

    if record["refined_files"]:
        lines.append("\nModified files:")
        lines.extend(
            f"- {path}"
            for path in record["refined_files"]
        )

    if record["created_files"]:
        lines.append("\nCreated files:")
        lines.extend(
            f"- {path}"
            for path in record["created_files"]
        )

    if record["remaining_issues"]:
        lines.append("\nRemaining issues:")
        lines.extend(
            f"- {issue}"
            for issue in record["remaining_issues"]
        )

    if record["rejected_attempts"]:
        lines.append("\nRejected proposals:")

        for attempt in record["rejected_attempts"]:
            lines.append(
                f"- Attempt {attempt.get('attempt')}: "
                + "; ".join(
                    str(error)
                    for error in _list(
                        attempt.get("errors")
                    )[:5]
                )
            )

    if record["requires_retest"]:
        lines.append(
            "\nThe repaired project must be retested. "
            "Static repair acceptance is not test success."
        )

    return "\n".join(lines)


# ============================================================
# STATE UPDATE
# ============================================================

def _return_state(
    *,
    generated_files: dict,
    generation_diagnostics: dict,
    record: dict,
    logs: list,
    refinement_attempts: int,
    invalidate_previous_tests: bool = False,
) -> AgentState:
    update = {
        "generated_files": generated_files,
        "generated_code": _build_generated_code(
            generated_files
        ),
        "generation_diagnostics": (
            generation_diagnostics
        ),
        "review": _review_text(record),
        "review_structured": record,
        "refinement_attempts": refinement_attempts,
        "current_step": "refine_code",
        "logs": logs + [
            (
                f"Reviewer: {record['status']}; "
                f"retest={record['requires_retest']}; "
                f"cycles={refinement_attempts}"
            )
        ],
    }

    if invalidate_previous_tests:
        update["test_results"] = (
            "Source revision changed after governed repair. "
            "Previous test evidence is stale. "
            "A complete retest is required."
        )

        update["test_details"] = {
            "status": "unknown",
            "project_materialized": False,
            "runtime_executed": False,
            "build_executed": False,
            "tests_executed": False,
            "source_revision_verified": False,
            "source_revision_unchanged": False,
            "tested_project_fingerprint": None,
            "project_fingerprint_before_execution": None,
            "project_fingerprint_after_execution": None,
            "approved_repair_fingerprint": (
                record["approved_project_fingerprint"]
            ),
            "errors": [],
            "warnings": [
                "Previous test evidence was invalidated "
                "by accepted source changes."
            ],
            "commands": {
                "build": [],
                "test": [],
            },
            "command_results": [],
            "summary": {},
            "test_governance": {
                "valid": False,
                "accepted": False,
                "acceptance_level": "insufficient",
                "errors": [],
                "warnings": [
                    "Repaired project has not been retested."
                ],
            },
        }

    return update


# ============================================================
# MAIN LANGGRAPH NODE
# ============================================================

@observed_stage
def refine_code(state: AgentState) -> AgentState:
    """
    Diagnose executed test failures and propose governed
    complete-file repairs.

    Accepted repairs:
        - Change the approved source revision.
        - Increment refinement_attempts exactly once.
        - Invalidate previous testing evidence.
        - Record an approved SHA-256 fingerprint.
        - Require complete retesting.

    Rejected proposals never increment the cycle count.
    """

    logs = _list(state.get("logs"))

    original_files, file_errors = _validated_file_map(
        state.get("generated_files")
    )

    generation_diagnostics = _dict(
        state.get("generation_diagnostics")
    )
    project_design = _dict(
        state.get("project_design_structured")
    )
    architecture = _dict(
        state.get("architecture_structured")
    )
    pattern_details = _dict(
        state.get("pattern_details")
    )
    analysis = _dict(
        state.get("analysis_structured")
    )

    requirement = _text(
        state.get("requirement")
    )

    test_details = _dict(
        state.get("test_details")
    )

    test_results = str(
        state.get("test_results") or ""
    )

    tester_status = _text(
        test_details.get("status")
    ) or "unknown"

    original_test_errors = [
        str(error)
        for error in _list(
            test_details.get("errors")
        )
    ]

    cycles = state.get(
        "refinement_attempts", 0
    )

    if (
        not isinstance(cycles, int)
        or isinstance(cycles, bool)
        or cycles < 0
    ):
        cycles = 0

    try:
        original_fingerprint = (
            compute_project_fingerprint(original_files)
        )
    except Exception:
        log_exception(__name__)
        original_fingerprint = None

    def finish(
        *,
        status: str,
        diagnosis: str,
        remaining_issues: list[str] | None = None,
        targets: list[dict] | None = None,
        refined_files: list[str] | None = None,
        created_files: list[str] | None = None,
        rejected_attempts: list[dict] | None = None,
        requires_retest: bool = False,
        upstream_valid: bool = False,
        proposal_governance: dict | None = None,
        project_governance: dict | None = None,
        attempts_used: int = 0,
        files: dict | None = None,
        diagnostics: dict | None = None,
        new_cycles: int | None = None,
        invalidate_tests: bool = False,
        approved_fingerprint: str | None = None,
    ) -> AgentState:
        final_cycles = (
            cycles
            if new_cycles is None
            else new_cycles
        )

        record = _review_record(
            status=status,
            diagnosis=diagnosis,
            tester_status=tester_status,
            test_errors=original_test_errors,
            targets=targets,
            refined_files=refined_files,
            created_files=created_files,
            rejected_attempts=rejected_attempts,
            remaining_issues=remaining_issues,
            requires_retest=requires_retest,
            upstream_valid=upstream_valid,
            proposal_governance=proposal_governance,
            project_governance=project_governance,
            attempts_used=attempts_used,
            refinement_attempts=final_cycles,
            approved_project_fingerprint=(
                approved_fingerprint
            ),
            original_project_fingerprint=(
                original_fingerprint
            ),
        )

        return _return_state(
            generated_files=(
                original_files
                if files is None
                else files
            ),
            generation_diagnostics=(
                generation_diagnostics
                if diagnostics is None
                else diagnostics
            ),
            record=record,
            logs=logs,
            refinement_attempts=final_cycles,
            invalidate_previous_tests=(
                invalidate_tests
            ),
        )

    # --------------------------------------------------------
    # UPSTREAM VALIDATION
    # --------------------------------------------------------

    upstream_errors = _validate_upstream(
        state,
        original_files,
        file_errors,
    )

    if upstream_errors:
        return finish(
            status="unresolved",
            diagnosis=(
                "Reviewer blocked by invalid upstream "
                "governance contracts."
            ),
            remaining_issues=upstream_errors,
        )

    # --------------------------------------------------------
    # ALREADY PASSED
    # --------------------------------------------------------

    if _tests_accepted(test_details):
        return finish(
            status="passed",
            diagnosis=(
                "Tester accepted the current revision. "
                "No repair is required."
            ),
            upstream_valid=True,
        )

    # --------------------------------------------------------
    # CYCLE LIMIT
    # --------------------------------------------------------

    if cycles >= MAX_REFINEMENT_CYCLES:
        return finish(
            status="unresolved",
            diagnosis=(
                "Maximum governed refinement cycles reached."
            ),
            remaining_issues=[
                "No further automated repair cycles allowed."
            ],
            upstream_valid=True,
        )

    # --------------------------------------------------------
    # ACTIONABLE FAILURE EVIDENCE
    # --------------------------------------------------------

    if not _has_actionable_failure_evidence(
        test_details
    ):
        return finish(
            status="unresolved",
            diagnosis=(
                "No executed failing build/test command "
                "justifies source-code repair."
            ),
            remaining_issues=(
                original_test_errors
                or [
                    "Insufficient executed failure evidence."
                ]
            ),
            upstream_valid=True,
        )

    # The failure must belong to the current source revision.
    tested_fingerprint = test_details.get(
        "tested_project_fingerprint"
    )

    if (
        not isinstance(tested_fingerprint, str)
        or tested_fingerprint != original_fingerprint
        or test_details.get(
            "source_revision_verified"
        ) is not True
    ):
        return finish(
            status="unresolved",
            diagnosis=(
                "Tester failure evidence is not bound to "
                "the current verified source revision."
            ),
            remaining_issues=[
                "Retest the current source revision before repair."
            ],
            upstream_valid=True,
        )

    targets = _repair_targets(
        original_files,
        project_design,
        test_details,
    )

    # --------------------------------------------------------
    # INITIALIZE LLM
    # --------------------------------------------------------

    try:
        llm = get_llama_model()

    except Exception as exc:
        log_exception(__name__)
        return finish(
            status="failed",
            diagnosis=(
                "Could not initialize local repair model."
            ),
            remaining_issues=[str(exc)],
            targets=targets,
            upstream_valid=True,
        )

    rejected_attempts = []
    previous_response = ""
    previous_errors = []

    # --------------------------------------------------------
    # GOVERNED REPAIR ATTEMPTS
    # --------------------------------------------------------

    for attempt in range(
        1,
        MAX_REPAIR_ATTEMPTS + 1,
    ):
        prompt = _build_repair_prompt(
            requirement=requirement,
            analysis=analysis,
            architecture=architecture,
            pattern_details=pattern_details,
            project_design=project_design,
            generated_files=original_files,
            test_details=test_details,
            test_results=test_results,
            targets=targets,
            previous_response=previous_response,
            previous_errors=previous_errors,
        )

        try:
            response = invoke_llm(llm, prompt)
            response_text = _response_text(response)

            if len(response_text) > MAX_RESPONSE_CHARS:
                raise ValueError(
                    "Repair response exceeds size limit."
                )

            proposal = _extract_json(response_text)

        except Exception as exc:
            log_exception(__name__)
            previous_errors = [
                f"LLM response failure: {exc}"
            ]

            rejected_attempts.append({
                "attempt": attempt,
                "errors": previous_errors.copy(),
            })

            continue

        previous_response = _truncate(
            response_text,
            MAX_PREVIOUS_RESPONSE_CHARS,
        )

        # ----------------------------------------------------
        # REPAIR PROPOSAL GOVERNANCE
        # ----------------------------------------------------

        try:
            proposal_verdict = govern_repair_proposal(
                repair_response=proposal,
                project_design=project_design,
                generated_files=original_files,
                test_details=test_details,
                architecture=architecture,
                pattern_details=pattern_details,
                generation_diagnostics=(
                    generation_diagnostics
                ),
            )

            if not isinstance(proposal_verdict, dict):
                raise ValueError(
                    "Proposal Governance returned non-object."
                )

        except Exception as exc:
            log_exception(__name__)
            proposal_verdict = {
                "valid": False,
                "accepted": False,
                "errors": [
                    f"Proposal Governance failed: {exc}"
                ],
                "warnings": [],
            }

        if (
            proposal_verdict.get("valid") is not True
            or proposal_verdict.get("accepted") is not True
        ):
            previous_errors = _list(
                proposal_verdict.get("errors")
            ) or [
                "Repair proposal rejected."
            ]

            rejected_attempts.append({
                "attempt": attempt,
                "errors": previous_errors.copy(),
            })

            continue

        accepted_repairs = _list(
            proposal_verdict.get("normalized_repairs")
        )

        # ----------------------------------------------------
        # ZERO-REPAIR DECISION
        # ----------------------------------------------------

        if not accepted_repairs:
            return finish(
                status="unresolved",
                diagnosis=(
                    proposal_verdict.get("summary")
                    or "No justified source repair."
                ),
                remaining_issues=(
                    original_test_errors
                    or ["Failure remains unresolved."]
                ),
                targets=targets,
                rejected_attempts=rejected_attempts,
                proposal_governance=proposal_verdict,
                attempts_used=attempt,
                upstream_valid=True,
            )

        # ----------------------------------------------------
        # APPLY APPROVED REPAIRS
        # ----------------------------------------------------

        try:
            repaired_files = apply_governed_repairs(
                generated_files=original_files,
                repair_response=proposal,
                governance_verdict=proposal_verdict,
            )

            repaired_files, repair_file_errors = (
                _validated_file_map(repaired_files)
            )

            if repair_file_errors:
                raise ValueError(
                    "; ".join(repair_file_errors)
                )

        except Exception as exc:
            log_exception(__name__)
            previous_errors = [
                f"Governed repair application failed: {exc}"
            ]

            rejected_attempts.append({
                "attempt": attempt,
                "errors": previous_errors.copy(),
            })

            continue

        # ----------------------------------------------------
        # COMPLETE REPAIRED-PROJECT GOVERNANCE
        # ----------------------------------------------------

        try:
            project_verdict = govern_repaired_project(
                original_files=original_files,
                repaired_files=repaired_files,
                project_design=project_design,
                architecture=architecture,
                pattern_details=pattern_details,
                generation_diagnostics=(
                    generation_diagnostics
                ),
            )

            if not isinstance(project_verdict, dict):
                raise ValueError(
                    "Repaired Project Governance "
                    "returned non-object."
                )

        except Exception as exc:
            log_exception(__name__)
            project_verdict = {
                "valid": False,
                "accepted_for_retest": False,
                "errors": [
                    f"Repaired Project Governance failed: {exc}"
                ],
                "warnings": [],
            }

        if (
            project_verdict.get("valid") is not True
            or project_verdict.get(
                "accepted_for_retest"
            ) is not True
        ):
            previous_errors = _list(
                project_verdict.get("errors")
            ) or [
                "Repaired project was rejected."
            ]

            rejected_attempts.append({
                "attempt": attempt,
                "errors": previous_errors.copy(),
            })

            continue

        # ----------------------------------------------------
        # FRESH GENERATION GOVERNANCE
        # ----------------------------------------------------

        try:
            generation_verdict = govern_generated_project(
                generated_files=repaired_files,
                project_design=project_design,
                architecture=architecture,
                pattern_details=pattern_details,
            )

            if not isinstance(generation_verdict, dict):
                raise ValueError(
                    "Generation Governance returned non-object."
                )

        except Exception as exc:
            log_exception(__name__)
            generation_verdict = {
                "valid": False,
                "complete": False,
                "errors": [
                    f"Generation Governance failed: {exc}"
                ],
                "warnings": [],
            }

        if (
            generation_verdict.get("valid") is not True
            or generation_verdict.get("complete")
            is not True
        ):
            previous_errors = _list(
                generation_verdict.get("errors")
            ) or [
                "Repaired project failed generation governance."
            ]

            rejected_attempts.append({
                "attempt": attempt,
                "errors": previous_errors.copy(),
            })

            continue

        # ----------------------------------------------------
        # REVISION-BOUND REPAIR APPROVAL
        # ----------------------------------------------------

        try:
            approved_fingerprint = (
                compute_project_fingerprint(
                    repaired_files
                )
            )

        except Exception as exc:
            log_exception(__name__)
            previous_errors = [
                f"Repair fingerprint failed: {exc}"
            ]

            rejected_attempts.append({
                "attempt": attempt,
                "errors": previous_errors.copy(),
            })

            continue

        if approved_fingerprint == original_fingerprint:
            previous_errors = [
                "Repair did not change the source revision."
            ]

            rejected_attempts.append({
                "attempt": attempt,
                "errors": previous_errors.copy(),
            })

            continue

        changed_files = sorted(
            path
            for path in set(original_files) & set(repaired_files)
            if original_files[path] != repaired_files[path]
        )

        created_files = sorted(
            set(repaired_files) - set(original_files)
        )

        # The approved fingerprint is added only after
        # every governance gate has passed.
        approved_project_governance = dict(
            project_verdict
        )

        approved_project_governance.update({
            "valid": True,
            "accepted_for_retest": True,
            "requires_retest": True,
            "approved_project_fingerprint": (
                approved_fingerprint
            ),
            "repaired_project_fingerprint": (
                approved_fingerprint
            ),
            "original_project_fingerprint": (
                original_fingerprint
            ),
            "fingerprint_algorithm": "sha256",
        })

        fresh_diagnostics = {
            **generation_diagnostics,
            "valid": True,
            "complete": True,
            "expected_files": sorted(
                _authorized_files(project_design)
            ),
            "generated_files": sorted(
                repaired_files
            ),
            "missing_files": [],
            "extra_files": [],
            "errors": [],
            "warnings": _unique(
                _list(
                    generation_verdict.get("warnings")
                )
            ),
            "project_governance": (
                generation_verdict
            ),
            "source_revision": (
                approved_fingerprint
            ),
            "repair_applied": True,
            "requires_retest": True,
            "repair_governance": (
                approved_project_governance
            ),
        }

        # ----------------------------------------------------
        # ACCEPT REPAIR FOR RETEST
        # ----------------------------------------------------

        return finish(
            status="refined",
            diagnosis=(
                proposal_verdict.get("summary")
                or "Governed repair accepted for retesting."
            ),
            targets=targets,
            refined_files=changed_files,
            created_files=created_files,
            rejected_attempts=rejected_attempts,
            requires_retest=True,
            upstream_valid=True,
            proposal_governance=proposal_verdict,
            project_governance=(
                approved_project_governance
            ),
            attempts_used=attempt,
            files=repaired_files,
            diagnostics=fresh_diagnostics,
            new_cycles=cycles + 1,
            invalidate_tests=True,
            approved_fingerprint=(
                approved_fingerprint
            ),
        )

    # --------------------------------------------------------
    # ALL PROPOSALS REJECTED
    # --------------------------------------------------------

    return finish(
        status="unresolved",
        diagnosis=(
            "No repair proposal passed deterministic "
            "repair and project governance."
        ),
        remaining_issues=(
            previous_errors
            or original_test_errors
            or ["Repair attempts exhausted."]
        ),
        targets=targets,
        rejected_attempts=rejected_attempts,
        attempts_used=MAX_REPAIR_ATTEMPTS,
        upstream_valid=True,
    )
