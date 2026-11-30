
"""
Test Governance
===============

Deterministic governance for generated-project build
and test plans, execution evidence, and source revisions.

This module never executes commands or generated code.

Public API:
    govern_test_plan(
        project_design,
        build_commands,
        test_commands,
    )

    govern_test_results(
        test_details,
        project_design=None,
        generation_diagnostics=None,
    )

Acceptance rules:
    - The current project must pass generation governance.
    - Original generation diagnostics must pass unless an
      explicitly governed repaired revision is being tested.
    - An accepted repair must have both proposal governance
      and repaired-project governance.
    - Execution evidence must match the complete command plan.
    - Automated tests must actually execute and pass.
    - The tested source revision must be fingerprint-verified.
    - A successful build alone is never test acceptance.

Passing tests are limited evidence, not proof of complete
functional, security, or architectural correctness.
"""

from __future__ import annotations
from agent.diagnostics import observed_governance

import re
import shlex

from typing import Any


# ============================================================
# CONFIGURATION
# ============================================================

ALLOWED_EXECUTABLES = {
    "python",
    "python3",
    "pytest",
    "node",
    "npm",
    "npx",
    "yarn",
    "pnpm",
    "bun",
    "java",
    "javac",
    "mvn",
    "gradle",
    "gcc",
    "g++",
    "clang",
    "clang++",
    "cc",
    "c++",
    "cmake",
    "ctest",
    "make",
    "ninja",
    "go",
    "cargo",
    "rustc",
    "dotnet",
    "ruby",
    "bundle",
    "rake",
    "php",
    "composer",
    "swift",
    "kotlinc",
    "dart",
    "flutter",
}

ALLOWED_WRAPPERS = {
    "./mvnw",
    "./gradlew",
    "mvnw",
    "gradlew",
}

SHELL_OPERATORS = re.compile(
    r"(&&|\|\||[;&|<>`]|\$\(|\$\{|\n|\r)"
)

MAX_COMMAND_LENGTH = 500
MAX_COMMANDS_PER_PHASE = 20

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


# ============================================================
# GENERAL HELPERS
# ============================================================

def _unique(values: list) -> list:
    """
    Deduplicate messages while preserving order.
    """
    result = []
    seen = set()

    for value in values:
        marker = repr(value)

        if marker not in seen:
            seen.add(marker)
            result.append(value)

    return result


def _string(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _dictionary(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _commands(value: Any) -> list[str]:
    """
    Normalize command shapes used by Project Designer.

    Supported:
        "npm test"

        {"command": "npm test"}

        {"commands": ["npm run build", "npm test"]}

        ["npm run build", "npm test"]
    """

    if isinstance(value, str):
        command = value.strip()
        return [command] if command else []

    if isinstance(value, dict):
        if "commands" in value:
            return _commands(value["commands"])

        return _commands(value.get("command"))

    if isinstance(value, list):
        result = []

        for item in value:
            if isinstance(item, (str, dict)):
                result.extend(_commands(item))

        return _unique(result)

    return []


# ============================================================
# COMMAND GOVERNANCE
# ============================================================

def _validate_command(command: str) -> list[str]:
    """
    Apply conservative command-plan checks.

    These checks are not a sandbox or a security boundary.
    Permitted executables may still run untrusted code.
    """

    errors = []

    if not isinstance(command, str):
        return ["Command must be text."]

    if not command.strip():
        return ["Command is empty."]

    if len(command) > MAX_COMMAND_LENGTH:
        return ["Command exceeds the length limit."]

    if SHELL_OPERATORS.search(command):
        errors.append(
            "Command contains prohibited shell syntax."
        )

    try:
        argv = shlex.split(command, posix=True)

    except ValueError as error:
        return [
            f"Command parsing failed: {error}"
        ]

    if not argv:
        return ["Command contains no executable."]

    executable = argv[0]

    if (
        executable not in ALLOWED_EXECUTABLES
        and executable not in ALLOWED_WRAPPERS
    ):
        errors.append(
            "Command executable is not approved: "
            f"{executable}"
        )

    if (
        "/" in executable
        and executable not in ALLOWED_WRAPPERS
    ):
        errors.append(
            "Executable path must not be absolute "
            "or arbitrary."
        )

    if executable in {"python", "python3"}:
        if "-c" in argv:
            errors.append(
                "Inline Python execution is not approved."
            )

    if executable == "node":
        if any(
            argument in {
                "-e",
                "--eval",
                "-p",
                "--print",
            }
            for argument in argv[1:]
        ):
            errors.append(
                "Inline Node execution is not approved."
            )

    return _unique(errors)


@observed_governance
def govern_test_plan(
    project_design: dict,
    build_commands: Any,
    test_commands: Any,
) -> dict:
    """
    Validate the selected build/test command plan.

    Commands may come directly from Project Designer or
    from the Tester's conservative inference logic.
    """

    errors = []
    warnings = []

    if not isinstance(project_design, dict):
        errors.append(
            "Project design must be an object."
        )

    build = _commands(build_commands)
    tests = _commands(test_commands)

    if len(build) > MAX_COMMANDS_PER_PHASE:
        errors.append(
            "Too many build commands."
        )

    if len(tests) > MAX_COMMANDS_PER_PHASE:
        errors.append(
            "Too many test commands."
        )

    for phase, commands in (
        ("build", build),
        ("test", tests),
    ):
        for index, command in enumerate(commands):
            for error in _validate_command(command):
                errors.append(
                    f"{phase}[{index}]: {error}"
                )

    if not build:
        warnings.append(
            "No build commands are planned."
        )

    if not tests:
        warnings.append(
            "No automated test commands are planned. "
            "Build-only execution cannot establish "
            "test success."
        )

    if not build and not tests:
        errors.append(
            "No executable build or test commands "
            "are available."
        )

    return {
        "valid": not errors,
        "errors": _unique(errors),
        "warnings": _unique(warnings),
        "build_commands": build,
        "test_commands": tests,
        "has_build_plan": bool(build),
        "has_test_plan": bool(tests),
        "execution_performed": False,
    }


# ============================================================
# EXECUTION RECORD GOVERNANCE
# ============================================================

def _validate_record(
    record: Any,
    index: int,
) -> list[str]:
    """
    Validate a single command-execution record.
    """

    errors = []
    prefix = f"command_results[{index}]"

    if not isinstance(record, dict):
        return [
            f"{prefix} must be an object."
        ]

    phase = record.get("phase")

    if phase not in {"build", "test"}:
        errors.append(
            f"{prefix} has an invalid phase."
        )

    command = _string(
        record.get("command")
    )

    if not command:
        errors.append(
            f"{prefix} has no command."
        )
    else:
        for error in _validate_command(command):
            errors.append(
                f"{prefix}: {error}"
            )

    executed = record.get("executed")
    passed = record.get("passed")
    return_code = record.get("return_code")
    timed_out = record.get("timed_out")

    if not isinstance(executed, bool):
        errors.append(
            f"{prefix}.executed must be boolean."
        )

    if not isinstance(passed, bool):
        errors.append(
            f"{prefix}.passed must be boolean."
        )

    if not isinstance(timed_out, bool):
        errors.append(
            f"{prefix}.timed_out must be boolean."
        )

    if passed is True:
        if executed is not True:
            errors.append(
                f"{prefix} claims success "
                "without execution."
            )

        if (
            return_code != 0
            or isinstance(return_code, bool)
        ):
            errors.append(
                f"{prefix} claims success "
                "without exit code 0."
            )

        if timed_out is True:
            errors.append(
                f"{prefix} claims success "
                "despite timeout."
            )

    if (
        executed is False
        and return_code is not None
    ):
        errors.append(
            f"{prefix} has an exit code "
            "without execution."
        )

    if executed is True:
        valid_return_code = (
            return_code is None
            or (
                isinstance(return_code, int)
                and not isinstance(return_code, bool)
            )
        )

        if not valid_return_code:
            errors.append(
                f"{prefix} has an invalid return code."
            )

    if (
        executed is True
        and return_code == 0
        and timed_out is False
        and passed is False
    ):
        errors.append(
            f"{prefix} has contradictory "
            "success evidence."
        )

    return _unique(errors)


def _all_records_passed(
    records: list,
) -> bool:
    return bool(records) and all(
        isinstance(record, dict)
        and record.get("executed") is True
        and record.get("passed") is True
        and record.get("return_code") == 0
        and not isinstance(
            record.get("return_code"),
            bool,
        )
        and record.get("timed_out") is False
        for record in records
    )


# ============================================================
# SOURCE REVISION GOVERNANCE
# ============================================================

def _govern_source_revision(
    test_details: dict,
) -> dict:
    """
    Verify revision-bound evidence produced by Tester.

    This does not recompute the fingerprint: the governance
    function receives execution evidence, not project files.

    It checks the reported revision-consistency contract.
    """

    errors = []
    warnings = []

    fingerprint = test_details.get(
        "tested_project_fingerprint"
    )

    before = test_details.get(
        "project_fingerprint_before_execution"
    )

    after = test_details.get(
        "project_fingerprint_after_execution"
    )

    verified = test_details.get(
        "source_revision_verified"
    )

    unchanged = test_details.get(
        "source_revision_unchanged"
    )

    algorithm = test_details.get(
        "fingerprint_algorithm"
    )

    if algorithm != "sha256":
        errors.append(
            "Source fingerprint algorithm must be sha256."
        )

    for label, value in (
        ("tested_project_fingerprint", fingerprint),
        ("project_fingerprint_before_execution", before),
        ("project_fingerprint_after_execution", after),
    ):
        if (
            not isinstance(value, str)
            or SHA256_PATTERN.fullmatch(value) is None
        ):
            errors.append(
                f"{label} is not a valid SHA-256 digest."
            )

    if (
        isinstance(fingerprint, str)
        and isinstance(before, str)
        and fingerprint != before
    ):
        errors.append(
            "Tested revision fingerprint does not "
            "match the pre-execution fingerprint."
        )

    if (
        isinstance(before, str)
        and isinstance(after, str)
        and before != after
    ):
        errors.append(
            "Approved source revision changed "
            "during execution."
        )

    if verified is not True:
        errors.append(
            "Source revision was not verified."
        )

    if unchanged is not True:
        errors.append(
            "Source revision was not confirmed unchanged."
        )

    return {
        "valid": not errors,
        "errors": _unique(errors),
        "warnings": _unique(warnings),
        "fingerprint": fingerprint,
        "algorithm": algorithm,
        "verified": verified is True,
        "unchanged": unchanged is True,
    }


# ============================================================
# REPAIR REVISION GOVERNANCE
# ============================================================

def _govern_generation_revision(
    test_details: dict,
    generation_diagnostics: dict,
) -> dict:
    """
    Determine which generation evidence applies.

    Original revision:
        Original generation diagnostics must pass.

    Repaired revision:
        Accepted proposal governance,
        accepted repaired-project governance,
        and current project governance must pass.

    The original generation diagnostics are retained as
    historical evidence but are not used to reject a
    properly governed repaired revision.
    """

    errors = []
    warnings = []

    repair = _dictionary(
        test_details.get("repair_governance")
    )

    current = _dictionary(
        test_details.get("generation_governance")
    )

    proposal = _dictionary(
        repair.get("proposal_governance")
    )

    repaired_project = _dictionary(
        repair.get("project_governance")
    )

    repair_accepted = (
        repair.get("accepted") is True
    )

    repair_evidence_present = (
        bool(proposal)
        or bool(repaired_project)
        or repair_accepted
    )

    if repair_evidence_present:
        revision_type = "repaired"

        if not repair_accepted:
            errors.append(
                "Repair governance is not accepted."
            )

        if proposal.get("accepted") is not True:
            errors.append(
                "Repair proposal governance "
                "has not passed."
            )

        if (
            repaired_project.get(
                "accepted_for_retest"
            )
            is not True
        ):
            errors.append(
                "Repaired-project governance "
                "has not approved retesting."
            )

        if (
            current.get("valid") is not True
            or current.get("complete") is not True
        ):
            errors.append(
                "Current repaired revision failed "
                "complete-project governance."
            )

        if not errors:
            warnings.append(
                "Original generation diagnostics are "
                "historical evidence; current repaired "
                "revision governance is authoritative."
            )

    else:
        revision_type = "original"

        if (
            generation_diagnostics.get("complete")
            is not True
        ):
            errors.append(
                "Code generation was not accepted "
                "as complete."
            )

        if (
            generation_diagnostics.get("valid")
            is not True
        ):
            errors.append(
                "Code generation governance did not pass."
            )

        if (
            current.get("valid") is not True
            or current.get("complete") is not True
        ):
            errors.append(
                "Current generated project failed "
                "complete-project governance."
            )

    return {
        "valid": not errors,
        "revision_type": revision_type,
        "repair_accepted": (
            repair_accepted
            and not errors
            and revision_type == "repaired"
        ),
        "errors": _unique(errors),
        "warnings": _unique(warnings),
        "current_generation_governance": current,
    }


# ============================================================
# TEST RESULT GOVERNANCE
# ============================================================

@observed_governance
def govern_test_results(
    test_details: dict,
    project_design: dict | None = None,
    generation_diagnostics: dict | None = None,
) -> dict:
    """
    Independently evaluate structured Tester evidence.

    Acceptance levels:
        rejected:
            Invalid, contradictory, or failed evidence.

        insufficient:
            Execution was not adequately established.

        build_only:
            Build passed but no automated tests ran.

        tests_passed:
            Every planned command executed and passed
            for a verified source revision.

    This function does not trust a textual 'passed' status
    as sufficient evidence of success.
    """

    errors = []
    warnings = []

    if not isinstance(test_details, dict):
        test_details = {}

        errors.append(
            "Tester details must be an object."
        )

    project_design = _dictionary(
        project_design
    )

    generation_diagnostics = _dictionary(
        generation_diagnostics
    )

    # --------------------------------------------------------
    # GENERATION / REPAIR REVISION GOVERNANCE
    # --------------------------------------------------------

    generation_revision = (
        _govern_generation_revision(
            test_details,
            generation_diagnostics,
        )
    )

    errors.extend(
        generation_revision["errors"]
    )

    warnings.extend(
        generation_revision["warnings"]
    )

    # --------------------------------------------------------
    # MATERIALIZATION EVIDENCE
    # --------------------------------------------------------

    materialized = (
        test_details.get("project_materialized")
        is True
    )

    if not materialized:
        errors.append(
            "Generated project materialization "
            "is not confirmed."
        )

    # --------------------------------------------------------
    # COMMAND PLAN
    # --------------------------------------------------------

    command_plan = test_details.get(
        "commands",
        {},
    )

    if not isinstance(command_plan, dict):
        command_plan = {}

        errors.append(
            "Tester command plan is malformed."
        )

    plan = govern_test_plan(
        project_design=project_design,
        build_commands=command_plan.get("build"),
        test_commands=command_plan.get("test"),
    )

    errors.extend(plan["errors"])
    warnings.extend(plan["warnings"])

    # --------------------------------------------------------
    # COMPARE PLAN GOVERNANCE
    # --------------------------------------------------------

    reported_plan = _dictionary(
        test_details.get("test_plan_governance")
    )

    if (
        reported_plan
        and reported_plan.get("valid") is not True
    ):
        errors.append(
            "Tester reported a rejected test plan."
        )

    # --------------------------------------------------------
    # COMMAND RECORDS
    # --------------------------------------------------------

    raw_records = test_details.get(
        "command_results",
        [],
    )

    if not isinstance(raw_records, list):
        records = []

        errors.append(
            "Command results must be a list."
        )

    else:
        records = raw_records

    for index, record in enumerate(records):
        errors.extend(
            _validate_record(record, index)
        )

    build_records = [
        item
        for item in records
        if isinstance(item, dict)
        and item.get("phase") == "build"
    ]

    test_records = [
        item
        for item in records
        if isinstance(item, dict)
        and item.get("phase") == "test"
    ]

    # --------------------------------------------------------
    # EXACT COMMAND SEQUENCE
    # --------------------------------------------------------

    expected_sequence = (
        [
            ("build", command)
            for command in plan["build_commands"]
        ]
        + [
            ("test", command)
            for command in plan["test_commands"]
        ]
    )

    actual_sequence = [
        (
            record.get("phase"),
            record.get("command"),
        )
        for record in records
        if isinstance(record, dict)
    ]

    if actual_sequence != expected_sequence:
        errors.append(
            "Execution records do not match the "
            "complete ordered build/test command plan."
        )

    if len(actual_sequence) != len(records):
        errors.append(
            "One or more execution records are malformed."
        )

    all_passed = _all_records_passed(
        records
    )

    build_complete = (
        len(build_records)
        == len(plan["build_commands"])
        and all(
            record.get("executed") is True
            and record.get("passed") is True
            and record.get("return_code") == 0
            and record.get("timed_out") is False
            for record in build_records
        )
    )

    tests_complete = (
        bool(plan["test_commands"])
        and len(test_records)
        == len(plan["test_commands"])
        and _all_records_passed(test_records)
    )

    # --------------------------------------------------------
    # EXECUTION FLAGS
    # --------------------------------------------------------

    build_executed = any(
        item.get("executed") is True
        for item in build_records
    )

    tests_executed = any(
        item.get("executed") is True
        for item in test_records
    )

    runtime_executed = (
        build_executed or tests_executed
    )

    if (
        test_details.get("build_executed")
        is not build_executed
    ):
        errors.append(
            "Reported build_executed contradicts "
            "command records."
        )

    if (
        test_details.get("tests_executed")
        is not tests_executed
    ):
        errors.append(
            "Reported tests_executed contradicts "
            "command records."
        )

    if (
        test_details.get("runtime_executed")
        is not runtime_executed
    ):
        errors.append(
            "Reported runtime_executed contradicts "
            "command records."
        )

    # --------------------------------------------------------
    # SUMMARY COUNTS
    # --------------------------------------------------------

    summary = test_details.get(
        "summary",
        {},
    )

    if not isinstance(summary, dict):
        summary = {}

        errors.append(
            "Tester summary must be an object."
        )

    counts = {
        "build_commands": len(
            plan["build_commands"]
        ),
        "test_commands": len(
            plan["test_commands"]
        ),
        "commands_executed": sum(
            record.get("executed") is True
            for record in records
            if isinstance(record, dict)
        ),
        "commands_passed": sum(
            record.get("passed") is True
            for record in records
            if isinstance(record, dict)
        ),
        "commands_failed": sum(
            record.get("executed") is True
            and record.get("passed") is not True
            for record in records
            if isinstance(record, dict)
        ),
    }

    for key, expected in counts.items():
        if summary.get(key) != expected:
            errors.append(
                f"Tester summary {key!r} does not "
                "match execution evidence "
                f"(expected {expected})."
            )

    # --------------------------------------------------------
    # REPORTED ERRORS
    # --------------------------------------------------------

    reported_errors = test_details.get(
        "errors",
        [],
    )

    if not isinstance(reported_errors, list):
        errors.append(
            "Tester errors field is malformed."
        )

    else:
        errors.extend(
            f"Tester: {error}"
            for error in reported_errors
            if _string(error)
        )

    # --------------------------------------------------------
    # REPORTED STATUS
    # --------------------------------------------------------

    reported_status = test_details.get(
        "status"
    )

    # 'blocked' is a legitimate final Tester status.
    # 'unknown' is also the initial status while
    # govern_test_results is being called.
    if reported_status not in {
        "passed",
        "failed",
        "unknown",
        "blocked",
    }:
        errors.append(
            "Tester status is unrecognized."
        )

    if (
        reported_status == "passed"
        and not all_passed
    ):
        errors.append(
            "Tester reports passed without "
            "all commands passing."
        )

    # A previously finalized failure must not be
    # silently promoted to acceptance.
    if reported_status in {"failed", "blocked"}:
        errors.append(
            "Tester reports a failed or blocked "
            "execution state."
        )

    # --------------------------------------------------------
    # SOURCE REVISION EVIDENCE
    # --------------------------------------------------------

    revision = _govern_source_revision(
        test_details
    )

    # Only require complete fingerprint evidence when
    # commands actually executed. Nonexecution already
    # prevents acceptance, but it should be classified
    # as insufficient rather than a fingerprint failure.
    if runtime_executed:
        errors.extend(
            revision["errors"]
        )
    else:
        warnings.append(
            "No runtime execution occurred; "
            "source-revision testing evidence "
            "is unavailable."
        )

    # --------------------------------------------------------
    # ACCEPTANCE LEVEL
    # --------------------------------------------------------

    if errors:
        level = "rejected"

    elif not records:
        level = "insufficient"

    elif not all_passed:
        level = "rejected"

    elif not build_complete:
        level = "rejected"

    elif not plan["test_commands"]:
        level = "build_only"

    elif not tests_complete:
        level = "rejected"

    elif not revision["valid"]:
        level = "rejected"

    else:
        level = "tests_passed"

    if level == "build_only":
        warnings.append(
            "Build commands passed, but no "
            "automated tests were executed."
        )

    if level == "insufficient":
        warnings.append(
            "There is insufficient execution "
            "evidence to accept the project."
        )

    accepted = (
        level == "tests_passed"
    )

    if (
        reported_status == "passed"
        and not accepted
    ):
        warnings.append(
            "The Tester's reported pass is not "
            "accepted as a test-governance pass."
        )

    # --------------------------------------------------------
    # FINAL VERDICT
    # --------------------------------------------------------

    return {
        "valid": accepted,
        "accepted": accepted,
        "acceptance_level": level,
        "errors": _unique(errors),
        "warnings": _unique(warnings),

        # Execution evidence
        "build_executed": build_executed,
        "tests_executed": tests_executed,
        "runtime_executed": runtime_executed,
        "all_planned_commands_passed": all_passed,
        "build_complete": build_complete,
        "tests_complete": tests_complete,

        # Planned commands
        "planned_build_commands": (
            plan["build_commands"]
        ),
        "planned_test_commands": (
            plan["test_commands"]
        ),
        "command_counts": counts,

        # Tester state
        "reported_tester_status": reported_status,

        # Revision-bound evidence
        "revision_type": generation_revision[
            "revision_type"
        ],
        "repair_accepted": generation_revision[
            "repair_accepted"
        ],
        "generation_revision_governance": (
            generation_revision
        ),
        "source_revision_governance": revision,
        "tested_project_fingerprint": (
            revision["fingerprint"]
        ),
        "source_revision_verified": (
            revision["verified"]
        ),
        "source_revision_unchanged": (
            revision["unchanged"]
        ),

        # Explicit research limitations
        "limitations": [
            "Successful commands do not prove "
            "complete functional correctness.",

            "Test coverage and assertion quality "
            "are not established by command exit codes.",

            "Architecture and GoF implementation "
            "conformance require independent analysis.",

            "A source fingerprint establishes a "
            "reported revision identity, not the "
            "trustworthiness of the execution environment.",

            "The governance function cannot independently "
            "recompute source hashes without source files.",

            "An executable allowlist is not a sandbox. "
            "Untrusted generated code requires external "
            "OS/container isolation and resource controls.",
        ],
    }
