
"""
Constraint-Governed Project Tester
==================================

LangGraph entry point:
    run_tests(state: AgentState) -> AgentState

Responsibilities:
    1. Validate generated project and approved file contract.
    2. Verify original-generation or accepted-repair governance.
    3. Bind an accepted repair to its exact source revision.
    4. Validate the build/test plan.
    5. Execute commands only with explicit permission.
    6. Verify source integrity before and after execution.
    7. Apply deterministic Test Governance.
    8. Produce revision-bound testing evidence.

Security:
    Generated code is untrusted. This module is NOT a sandbox.
    Execute only in an externally isolated container or VM.

Execution is disabled unless:
    AGENT_ALLOW_PROJECT_EXECUTION=1

Dependencies are never installed automatically.
"""

from __future__ import annotations
from agent.diagnostics import log_exception, observed_command, observed_stage

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time

from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from agent.state import AgentState
from agent.nodes.code_generation_governance import (
    govern_generated_project,
)
from agent.nodes.test_governance import (
    govern_test_plan,
    govern_test_results,
)


EXECUTION_ENV = "AGENT_ALLOW_PROJECT_EXECUTION"
TIMEOUT_SECONDS = 120
MAX_CAPTURE_CHARS = 30000
MAX_FILES = 200
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 20 * 1024 * 1024

ALLOWED_EXECUTABLES = {
    "python", "python3", "pytest",
    "node", "npm", "npx", "yarn", "pnpm", "bun",
    "java", "javac", "mvn", "gradle",
    "gcc", "g++", "clang", "clang++", "cc", "c++",
    "cmake", "ctest", "make", "ninja",
    "go", "cargo", "rustc", "dotnet",
    "ruby", "bundle", "rake", "php", "composer",
    "swift", "kotlinc", "dart", "flutter",
}

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


# ============================================================
# COMMON HELPERS
# ============================================================

def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _unique(items: list) -> list:
    result = []
    seen = set()

    for item in items:
        marker = repr(item)
        if marker not in seen:
            seen.add(marker)
            result.append(item)

    return result


def _error(details: dict, message: Any) -> None:
    value = str(message).strip()
    if value and value not in details["errors"]:
        details["errors"].append(value)


def _warning(details: dict, message: Any) -> None:
    value = str(message).strip()
    if value and value not in details["warnings"]:
        details["warnings"].append(value)


def _truncate(value: Any) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")

    text = str(value or "")
    if len(text) <= MAX_CAPTURE_CHARS:
        return text

    return (
        text[:MAX_CAPTURE_CHARS]
        + "\n...[output truncated]"
    )


def _path(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Project path must be nonempty text.")

    value = value.strip()

    if (
        value.startswith(("/", "\\"))
        or "\\" in value
        or re.match(r"^[A-Za-z]:", value)
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError(f"Unsafe project path: {value!r}")

    parts = value.split("/")

    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Unsafe path segments: {value!r}")

    normalized = str(PurePosixPath(value))

    if normalized in {"", "."}:
        raise ValueError("Empty normalized path.")

    return normalized


def _approved_paths(project_design: dict) -> list[str]:
    entries = project_design.get("files")

    if not isinstance(entries, list) or not entries:
        raise ValueError(
            "Project design must declare approved files."
        )

    paths = []

    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Malformed project file entry.")

        paths.append(_path(entry.get("path")))

    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate approved file paths.")

    return paths


def _normalize_files(files: Any) -> dict[str, str]:
    if not isinstance(files, dict) or not files:
        raise ValueError(
            "Generated files must be a nonempty mapping."
        )

    normalized = {}
    total_bytes = 0

    if len(files) > MAX_FILES:
        raise ValueError("Project exceeds file-count limit.")

    for raw_path, content in files.items():
        path = _path(raw_path)

        if not isinstance(content, str):
            raise ValueError(
                f"Non-text generated file: {path}"
            )

        if path in normalized:
            raise ValueError(
                f"Duplicate normalized path: {path}"
            )

        size = len(content.encode("utf-8"))

        if size > MAX_FILE_BYTES:
            raise ValueError(
                f"Generated file exceeds size limit: {path}"
            )

        total_bytes += size
        normalized[path] = content

    if total_bytes > MAX_TOTAL_BYTES:
        raise ValueError(
            "Generated project exceeds total size limit."
        )

    return normalized


# ============================================================
# SOURCE FINGERPRINT
# ============================================================

def compute_project_fingerprint(
    generated_files: Mapping[str, str],
) -> str:
    """
    Stable SHA-256 digest over source paths and contents.

    This implementation deliberately uses canonical JSON
    serialization to make the fingerprint reproducible.

    IMPORTANT:
    The Evaluator must use this exact function or the
    same serialization when comparing project revisions.
    """

    if not isinstance(generated_files, Mapping):
        raise ValueError("Source mapping is invalid.")

    normalized = _normalize_files(
        dict(generated_files)
    )

    serialized = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")

    return hashlib.sha256(serialized).hexdigest()


def _read_source_revision(
    root: Path,
    approved_paths: list[str],
) -> dict[str, str]:
    result = {}
    resolved_root = root.resolve()

    for path in approved_paths:
        destination = root / path

        if destination.is_symlink():
            raise ValueError(
                f"Approved file is a symlink: {path}"
            )

        resolved = destination.resolve()

        if resolved_root not in resolved.parents:
            raise ValueError(
                f"Source escapes project root: {path}"
            )

        if not resolved.is_file():
            raise FileNotFoundError(
                f"Approved source file missing: {path}"
            )

        result[path] = resolved.read_text(
            encoding="utf-8"
        )

    return result


def _verify_revision(
    details: dict,
    root: Path,
    approved_paths: list[str],
) -> bool:
    try:
        current = compute_project_fingerprint(
            _read_source_revision(root, approved_paths)
        )

        details[
            "project_fingerprint_after_execution"
        ] = current

        expected = details.get(
            "project_fingerprint_before_execution"
        )

        verified = (
            isinstance(expected, str)
            and current == expected
        )

        details["source_revision_verified"] = verified
        details["source_revision_unchanged"] = verified

        if not verified:
            _error(
                details,
                "Approved source revision changed during "
                "materialization or execution.",
            )

        return verified

    except Exception as exc:
        log_exception(__name__)
        details["source_revision_verified"] = False
        details["source_revision_unchanged"] = False

        _error(
            details,
            f"Source revision verification failed: {exc}",
        )

        return False


# ============================================================
# REPAIR GOVERNANCE HANDOFF
# ============================================================

def _repair_evidence(
    state: AgentState,
    current_fingerprint: str | None,
) -> dict:
    """
    Read the Reviewer's governance evidence.

    For a repaired revision, require:
        - An accepted proposal.
        - An approved repaired project.
        - An explicit retest request.
        - A recorded approved revision fingerprint.
        - Equality with the current generated source.

    No repair is inferred from the attempt counter alone.
    """

    review = _dict(state.get("review_structured"))
    proposal = _dict(review.get("proposal_governance"))
    project = _dict(review.get("project_governance"))

    repair_indicated = (
        review.get("status") == "refined"
        or review.get("requires_retest") is True
        or bool(proposal)
        or bool(project)
    )

    if not repair_indicated:
        return {
            "is_repair": False,
            "accepted": False,
            "proposal_governance": {},
            "project_governance": {},
            "approved_project_fingerprint": None,
            "current_project_fingerprint": (
                current_fingerprint
            ),
            "fingerprint_matches": False,
            "errors": [],
        }

    errors = []

    if review.get("status") != "refined":
        errors.append(
            "Reviewer has not marked the revision refined."
        )

    if review.get("requires_retest") is not True:
        errors.append(
            "Reviewer has not requested retesting."
        )

    if proposal.get("accepted") is not True:
        errors.append(
            "Repair proposal governance was not accepted."
        )

    if project.get("accepted_for_retest") is not True:
        errors.append(
            "Repaired project was not approved for retesting."
        )

    # The Reviewer must provide this after applying
    # governed repairs. Do not infer approval merely
    # from the current generated files.
    approved_fingerprint = (
        project.get("approved_project_fingerprint")
        or project.get("repaired_project_fingerprint")
        or review.get("approved_project_fingerprint")
    )

    if (
        not isinstance(approved_fingerprint, str)
        or not SHA256_RE.fullmatch(approved_fingerprint)
    ):
        errors.append(
            "Reviewer did not provide a valid approved "
            "repaired-project fingerprint."
        )

    fingerprint_matches = (
        isinstance(approved_fingerprint, str)
        and isinstance(current_fingerprint, str)
        and approved_fingerprint == current_fingerprint
    )

    if not fingerprint_matches:
        errors.append(
            "Current generated source does not match "
            "the Reviewer-approved repaired revision."
        )

    return {
        "is_repair": True,
        "accepted": not errors,
        "proposal_governance": proposal,
        "project_governance": project,
        "approved_project_fingerprint": (
            approved_fingerprint
        ),
        "current_project_fingerprint": (
            current_fingerprint
        ),
        "fingerprint_matches": fingerprint_matches,
        "errors": _unique(errors),
    }


# ============================================================
# COMMAND PLANNING
# ============================================================

def _commands(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []

    if isinstance(value, dict):
        return _commands(
            value.get("commands", value.get("command"))
        )

    if isinstance(value, list):
        result = []

        for item in value:
            result.extend(_commands(item))

        return _unique(result)

    return []


def _infer_commands(
    files: dict[str, str],
) -> tuple[list[str], list[str]]:
    paths = set(files)

    if "package.json" in paths:
        try:
            package = json.loads(files["package.json"])
            scripts = _dict(package.get("scripts"))
        except (ValueError, AttributeError, TypeError):
            scripts = {}

        build = (
            ["npm run build"]
            if "build" in scripts
            else []
        )

        if "test:run" in scripts:
            tests = ["npm run test:run"]
        elif "test:unit" in scripts:
            tests = ["npm run test:unit"]
        elif "test" in scripts:
            tests = ["npm test"]
        else:
            tests = []

        return build, tests

    if "pom.xml" in paths:
        return (
            ["mvn -q -DskipTests compile"],
            ["mvn -q test"],
        )

    if (
        "build.gradle" in paths
        or "build.gradle.kts" in paths
    ):
        return ["gradle classes"], ["gradle test"]

    if "Cargo.toml" in paths:
        return ["cargo build"], ["cargo test"]

    if "go.mod" in paths:
        return ["go build ./..."], ["go test ./..."]

    if "CMakeLists.txt" in paths:
        return (
            [
                "cmake -S . -B build",
                "cmake --build build",
            ],
            [
                "ctest --test-dir build --output-on-failure",
            ],
        )

    if any(
        path.endswith((".csproj", ".sln"))
        for path in paths
    ):
        return ["dotnet build"], ["dotnet test"]

    python_files = [
        path for path in paths
        if path.endswith(".py")
    ]

    if python_files:
        tests_present = any(
            Path(path).name.startswith("test_")
            or Path(path).name.endswith("_test.py")
            or "tests" in Path(path).parts
            for path in python_files
        )

        return (
            ["python -m compileall -q ."],
            ["python -m pytest -q"]
            if tests_present else [],
        )

    return [], []


def _select_commands(
    design: dict,
    files: dict[str, str],
) -> tuple[list[str], list[str]]:
    explicit_build = _commands(
        design.get("build")
    ) + _commands(
        design.get("build_commands")
    )

    explicit_test = _commands(
        design.get("test")
    ) + _commands(
        design.get("test_commands")
    )

    inferred_build, inferred_test = _infer_commands(files)

    return (
        _unique(explicit_build) if explicit_build
        else inferred_build,
        _unique(explicit_test) if explicit_test
        else inferred_test,
    )


# ============================================================
# COMMAND EXECUTION
# ============================================================

def _parse_command(
    command: str,
) -> tuple[list[str], str | None]:
    if not isinstance(command, str) or not command.strip():
        return [], "Command is empty."

    if len(command) > 500:
        return [], "Command exceeds length limit."

    if re.search(
        r"(&&|\|\||[;&|<>`]|\$\(|\$\{|\n|\r)",
        command,
    ):
        return [], "Shell syntax is prohibited."

    try:
        argv = shlex.split(command)
    except ValueError as exc:
        return [], f"Command parsing failed: {exc}"

    if not argv:
        return [], "No executable provided."

    if argv[0] not in ALLOWED_EXECUTABLES:
        return [], (
            f"Executable not approved: {argv[0]}"
        )

    if argv[0] in {"python", "python3"}:
        if "-c" in argv:
            return [], "Inline Python execution prohibited."

    if argv[0] == "node":
        if any(
            argument in {"-e", "--eval", "-p", "--print"}
            for argument in argv[1:]
        ):
            return [], "Inline Node execution prohibited."

    return argv, None


@observed_command
def _execute(
    command: str,
    root: Path,
    phase: str,
) -> dict:
    record = {
        "phase": phase,
        "command": command,
        "argv": [],
        "executed": False,
        "passed": False,
        "return_code": None,
        "returncode": None,
        "stdout": "",
        "stderr": "",
        "duration_seconds": 0.0,
        "timed_out": False,
        "error": "",
    }

    argv, error = _parse_command(command)

    if error:
        record["error"] = error
        return record

    record["argv"] = argv

    if shutil.which(argv[0]) is None:
        record["error"] = (
            f"Executable unavailable: {argv[0]}"
        )
        return record

    started = time.monotonic()

    try:
        completed = subprocess.run(
            argv,
            cwd=str(root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=TIMEOUT_SECONDS,
            shell=False,
            env=os.environ.copy(),
        )

        record["executed"] = True
        record["passed"] = completed.returncode == 0
        record["return_code"] = completed.returncode
        record["returncode"] = completed.returncode
        record["stdout"] = _truncate(completed.stdout)
        record["stderr"] = _truncate(completed.stderr)

        if not record["passed"]:
            record["error"] = (
                f"Command exited with {completed.returncode}."
            )

    except subprocess.TimeoutExpired as exc:
        record["executed"] = True
        record["timed_out"] = True
        record["stdout"] = _truncate(exc.stdout)
        record["stderr"] = _truncate(exc.stderr)
        record["error"] = (
            f"Command timed out after {TIMEOUT_SECONDS}s."
        )

    except Exception as exc:
        log_exception(__name__)
        record["error"] = (
            f"Command execution failed: {exc}"
        )

    finally:
        record["duration_seconds"] = round(
            time.monotonic() - started,
            3,
        )

    return record


def _execute_phase(
    commands: list[str],
    root: Path,
    phase: str,
) -> list[dict]:
    records = []

    for command in commands:
        record = _execute(command, root, phase)
        records.append(record)

        if record["passed"] is not True:
            break

    return records


# ============================================================
# MATERIALIZATION
# ============================================================

def _materialize(
    files: dict[str, str],
    root: Path,
) -> None:
    resolved_root = root.resolve()

    for path, content in files.items():
        destination = root / path
        resolved = destination.resolve()

        if resolved_root not in resolved.parents:
            raise ValueError(
                f"Materialization escapes project root: {path}"
            )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        destination.write_text(
            content,
            encoding="utf-8",
        )


# ============================================================
# TEST DETAILS
# ============================================================

def _new_details() -> dict:
    return {
        "status": "unknown",
        "mode": "build_and_test",
        "runtime_executed": False,
        "build_executed": False,
        "tests_executed": False,
        "project_materialized": False,
        "execution_permission": False,
        "errors": [],
        "warnings": [],
        "checks": [],
        "commands": {
            "build": [],
            "test": [],
        },
        "command_results": [],
        "summary": {
            "expected_files": 0,
            "generated_files": 0,
            "build_commands": 0,
            "test_commands": 0,
            "commands_executed": 0,
            "commands_passed": 0,
            "commands_failed": 0,
        },
        "generation_governance": {},
        "test_plan_governance": {},
        "test_governance": {},
        "repair_governance": {},
        "tested_project_fingerprint": None,
        "project_fingerprint_before_execution": None,
        "project_fingerprint_after_execution": None,
        "approved_repair_fingerprint": None,
        "source_revision_verified": False,
        "source_revision_unchanged": False,
        "fingerprint_algorithm": "sha256",
        "fingerprint_scope": (
            "approved source paths and contents"
        ),
    }


def _update_counts(details: dict) -> None:
    records = details["command_results"]

    details["build_executed"] = any(
        r.get("phase") == "build"
        and r.get("executed") is True
        for r in records
    )

    details["tests_executed"] = any(
        r.get("phase") == "test"
        and r.get("executed") is True
        for r in records
    )

    details["runtime_executed"] = (
        details["build_executed"]
        or details["tests_executed"]
    )

    summary = details["summary"]

    summary["build_commands"] = len(
        details["commands"]["build"]
    )
    summary["test_commands"] = len(
        details["commands"]["test"]
    )
    summary["commands_executed"] = sum(
        r.get("executed") is True for r in records
    )
    summary["commands_passed"] = sum(
        r.get("passed") is True for r in records
    )
    summary["commands_failed"] = sum(
        r.get("executed") is True
        and r.get("passed") is not True
        for r in records
    )


def _report(details: dict) -> str:
    governance = _dict(
        details.get("test_governance")
    )

    lines = [
        "CONSTRAINT-GOVERNED BUILD / TEST REPORT",
        "=" * 65,
        f"Status: {details['status']}",
        (
            "Acceptance: "
            f"{governance.get('acceptance_level', 'rejected')}"
        ),
        (
            "Governance accepted: "
            f"{governance.get('accepted', False)}"
        ),
        "",
        "REVISION EVIDENCE",
        "-" * 65,
        (
            "Tested fingerprint: "
            f"{details['tested_project_fingerprint']}"
        ),
        (
            "Approved repair fingerprint: "
            f"{details['approved_repair_fingerprint']}"
        ),
        (
            "Source verified: "
            f"{details['source_revision_verified']}"
        ),
        (
            "Source unchanged: "
            f"{details['source_revision_unchanged']}"
        ),
        "",
        "EXECUTION SUMMARY",
        "-" * 65,
    ]

    for key, value in details["summary"].items():
        lines.append(f"{key}: {value}")

    lines.extend([
        "",
        "COMMAND RESULTS",
        "-" * 65,
    ])

    if not details["command_results"]:
        lines.append("No commands executed.")

    for record in details["command_results"]:
        lines.extend([
            "",
            f"[{record['phase']}] {record['command']}",
            f"Executed: {record['executed']}",
            f"Passed: {record['passed']}",
            f"Return code: {record['return_code']}",
            f"Timed out: {record['timed_out']}",
            f"Error: {record['error']}",
        ])

        if record["stdout"]:
            lines.extend(["STDOUT:", record["stdout"]])

        if record["stderr"]:
            lines.extend(["STDERR:", record["stderr"]])

    if details["errors"]:
        lines.extend(["", "ERRORS", "-" * 65])
        lines.extend(
            f"- {error}" for error in details["errors"]
        )

    if details["warnings"]:
        lines.extend(["", "WARNINGS", "-" * 65])
        lines.extend(
            f"- {warning}" for warning in details["warnings"]
        )

    lines.extend([
        "",
        "LIMITATIONS",
        "-" * 65,
        "Passing tests do not establish complete correctness.",
        "Architecture preservation requires separate evidence.",
        "Source fingerprints do not prove sandbox integrity.",
    ])

    return "\n".join(lines)


# ============================================================
# FINAL GOVERNANCE
# ============================================================

def _finalize(
    details: dict,
    logs: list,
    project_design: dict,
    generation_diagnostics: dict,
) -> AgentState:
    _update_counts(details)

    try:
        verdict = govern_test_results(
            test_details=details,
            project_design=project_design,
            generation_diagnostics=generation_diagnostics,
        )

        if not isinstance(verdict, dict):
            raise ValueError(
                "Test Governance returned a non-object."
            )

        verdict = dict(verdict)

    except Exception as exc:
        log_exception(__name__)
        verdict = {
            "valid": False,
            "accepted": False,
            "acceptance_level": "rejected",
            "errors": [
                f"Test Governance failed: {exc}"
            ],
            "warnings": [],
        }

    errors = _list(verdict.get("errors")).copy()
    warnings = _list(verdict.get("warnings")).copy()

    build_commands = details["commands"]["build"]
    test_commands = details["commands"]["test"]
    records = details["command_results"]

    build_records = [
        r for r in records if r.get("phase") == "build"
    ]
    test_records = [
        r for r in records if r.get("phase") == "test"
    ]

    def phase_passed(
        planned: list[str],
        observed: list[dict],
    ) -> bool:
        return (
            len(planned) == len(observed)
            and all(
                r.get("executed") is True
                and r.get("passed") is True
                and r.get("return_code") == 0
                and r.get("timed_out") is False
                for r in observed
            )
        )

    build_complete = phase_passed(
        build_commands, build_records
    )

    tests_complete = (
        bool(test_commands)
        and phase_passed(test_commands, test_records)
    )

    revision_verified = (
        details["source_revision_verified"] is True
        and details["source_revision_unchanged"] is True
    )

    repair = _dict(
        details.get("repair_governance")
    )

    repair_valid = (
        not repair.get("is_repair")
        or (
            repair.get("accepted") is True
            and repair.get("fingerprint_matches") is True
        )
    )

    accepted = (
        verdict.get("accepted") is True
        and verdict.get("valid") is True
        and verdict.get("acceptance_level")
        == "tests_passed"
        and not details["errors"]
        and revision_verified
        and repair_valid
        and build_complete
        and tests_complete
    )

    if not accepted:
        verdict["accepted"] = False
        verdict["valid"] = False

        if (
            verdict.get("acceptance_level")
            == "tests_passed"
        ):
            verdict["acceptance_level"] = "rejected"
            errors.append(
                "Revision-bound acceptance requirements "
                "were not satisfied."
            )

    verdict["build_complete"] = build_complete
    verdict["tests_complete"] = tests_complete
    verdict[
        "source_revision_verified"
    ] = revision_verified
    verdict[
        "tested_project_fingerprint"
    ] = details["tested_project_fingerprint"]
    verdict["repair_fingerprint_matches"] = (
        repair.get("fingerprint_matches")
        if repair.get("is_repair")
        else None
    )

    verdict["errors"] = _unique(errors)
    verdict["warnings"] = _unique(warnings)

    details["test_governance"] = verdict

    for item in verdict["errors"]:
        _error(details, item)

    for item in verdict["warnings"]:
        _warning(details, item)

    actual_failure = any(
        r.get("executed") is True
        and r.get("passed") is False
        for r in records
    )

    if accepted:
        details["status"] = "passed"
        message = (
            "Tests passed for the verified source revision."
        )

    elif actual_failure:
        details["status"] = "failed"
        message = (
            "An executed build or test command failed."
        )

    elif (
        details["runtime_executed"]
        and not details["errors"]
        and build_complete
        and not test_commands
    ):
        details["status"] = "unknown"
        message = (
            "Build completed, but no automated tests ran."
        )

    else:
        details["status"] = "blocked"
        message = (
            "Testing was blocked or lacked acceptance evidence."
        )

    return {
        "test_results": _report(details),
        "test_details": details,
        "current_step": "run_tests",
        "logs": logs + [message],
    }


# ============================================================
# LANGGRAPH NODE
# ============================================================

@observed_stage
def run_tests(state: AgentState) -> AgentState:
    """
    Test the current generated project revision.

    A successful repair does not inherit the previous
    revision's test results. The repaired source must
    pass governance and be tested independently.
    """

    logs = _list(state.get("logs"))
    details = _new_details()

    project_design = _dict(
        state.get("project_design_structured")
    )
    generation_diagnostics = _dict(
        state.get("generation_diagnostics")
    )
    architecture = _dict(
        state.get("architecture_structured")
    )
    patterns = _dict(
        state.get("pattern_details")
    )

    # --------------------------------------------------------
    # VALIDATE FILE CONTRACT
    # --------------------------------------------------------

    try:
        files = _normalize_files(
            state.get("generated_files")
        )
        approved_paths = _approved_paths(
            project_design
        )

        details["summary"]["expected_files"] = len(
            approved_paths
        )
        details["summary"]["generated_files"] = len(
            files
        )

        if set(files) != set(approved_paths):
            missing = sorted(
                set(approved_paths) - set(files)
            )
            extra = sorted(
                set(files) - set(approved_paths)
            )

            if missing:
                _error(
                    details,
                    f"Missing approved files: {missing}",
                )

            if extra:
                _error(
                    details,
                    f"Unauthorized extra files: {extra}",
                )

        fingerprint = compute_project_fingerprint(files)

        details[
            "project_fingerprint_before_execution"
        ] = fingerprint

    except Exception as exc:
        log_exception(__name__)
        files = {}
        approved_paths = []
        fingerprint = None

        _error(
            details,
            f"Project file validation failed: {exc}",
        )

    # --------------------------------------------------------
    # REPAIR GOVERNANCE
    # --------------------------------------------------------

    repair = _repair_evidence(
        state, fingerprint
    )

    details["repair_governance"] = repair
    details["approved_repair_fingerprint"] = (
        repair.get("approved_project_fingerprint")
    )

    for message in repair["errors"]:
        _error(details, message)

    # --------------------------------------------------------
    # CURRENT PROJECT GOVERNANCE
    # --------------------------------------------------------

    try:
        current_governance = govern_generated_project(
            generated_files=files,
            project_design=project_design,
            architecture=architecture,
            pattern_details=patterns,
        )

        if not isinstance(current_governance, dict):
            raise ValueError(
                "Generation Governance returned non-object."
            )

    except Exception as exc:
        log_exception(__name__)
        current_governance = {
            "valid": False,
            "complete": False,
            "errors": [
                f"Project governance failed: {exc}"
            ],
            "warnings": [],
        }

    details["generation_governance"] = (
        current_governance
    )

    if (
        current_governance.get("valid") is not True
        or current_governance.get("complete") is not True
    ):
        _error(
            details,
            "Current project failed generation governance.",
        )

    for message in _list(
        current_governance.get("errors")
    ):
        _error(details, message)

    for message in _list(
        current_governance.get("warnings")
    ):
        _warning(details, message)

    # --------------------------------------------------------
    # UPSTREAM GOVERNANCE
    # --------------------------------------------------------

    design_validation = _dict(
        state.get("project_design_validation")
    )

    if design_validation.get("valid") is not True:
        _error(
            details,
            "Project Design Governance did not pass.",
        )

    if not repair["is_repair"]:
        if (
            generation_diagnostics.get("valid")
            is not True
            or generation_diagnostics.get("complete")
            is not True
        ):
            _error(
                details,
                "Original generation diagnostics "
                "were not accepted.",
            )

    elif not repair["accepted"]:
        _error(
            details,
            "Repaired revision was not approved "
            "for retesting.",
        )

    # --------------------------------------------------------
    # BUILD / TEST PLAN
    # --------------------------------------------------------

    build_commands, test_commands = _select_commands(
        project_design, files
    )

    details["commands"]["build"] = build_commands
    details["commands"]["test"] = test_commands

    try:
        plan = govern_test_plan(
            project_design=project_design,
            build_commands=build_commands,
            test_commands=test_commands,
        )

        if not isinstance(plan, dict):
            raise ValueError(
                "Test Plan Governance returned non-object."
            )

    except Exception as exc:
        log_exception(__name__)
        plan = {
            "valid": False,
            "errors": [
                f"Test plan governance failed: {exc}"
            ],
            "warnings": [],
        }

    details["test_plan_governance"] = plan

    if plan.get("valid") is not True:
        _error(
            details,
            "Build/test plan governance failed.",
        )

    for message in _list(plan.get("errors")):
        _error(details, message)

    for message in _list(plan.get("warnings")):
        _warning(details, message)

    # --------------------------------------------------------
    # PRE-EXECUTION GATE
    # --------------------------------------------------------

    if details["errors"]:
        return _finalize(
            details,
            logs,
            project_design,
            generation_diagnostics,
        )

    # --------------------------------------------------------
    # EXECUTION PERMISSION
    # --------------------------------------------------------

    permission = (
        os.environ.get(EXECUTION_ENV, "").strip() == "1"
    )

    details["execution_permission"] = permission

    if not permission:
        _warning(
            details,
            "Project execution disabled. "
            "Enable only inside an externally "
            "isolated execution environment.",
        )

        return _finalize(
            details,
            logs,
            project_design,
            generation_diagnostics,
        )

    # --------------------------------------------------------
    # MATERIALIZE AND EXECUTE
    # --------------------------------------------------------

    try:
        with tempfile.TemporaryDirectory(
            prefix="governed_project_"
        ) as directory:

            root = Path(directory)
            _materialize(files, root)

            details["project_materialized"] = True

            # Confirm the intended revision was written.
            if not _verify_revision(
                details, root, approved_paths
            ):
                return _finalize(
                    details,
                    logs,
                    project_design,
                    generation_diagnostics,
                )

            # A revision is only "tested" after an
            # actual command has been executed.
            build_records = _execute_phase(
                build_commands, root, "build"
            )

            details["command_results"].extend(
                build_records
            )

            build_passed = (
                len(build_records) == len(build_commands)
                and all(
                    record["executed"] is True
                    and record["passed"] is True
                    for record in build_records
                )
            )

            if build_commands and not build_passed:
                _error(
                    details,
                    "Build phase failed or was incomplete.",
                )

            else:
                test_records = _execute_phase(
                    test_commands, root, "test"
                )

                details["command_results"].extend(
                    test_records
                )

                if test_commands and (
                    len(test_records) != len(test_commands)
                    or not all(
                        record["executed"] is True
                        and record["passed"] is True
                        for record in test_records
                    )
                ):
                    _error(
                        details,
                        "Test phase failed or was incomplete.",
                    )

            # Verify the source after all executed commands.
            _verify_revision(
                details, root, approved_paths
            )

            if any(
                record.get("executed") is True
                for record in details["command_results"]
            ):
                details[
                    "tested_project_fingerprint"
                ] = fingerprint

    except Exception as exc:
        log_exception(__name__)
        _error(
            details,
            f"Tester execution failed: {exc}",
        )

    return _finalize(
        details,
        logs,
        project_design,
        generation_diagnostics,
    )
