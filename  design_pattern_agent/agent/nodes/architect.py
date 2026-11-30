
"""
Engine 2: Architecture Generation
=================================

Responsibilities
----------------
Phase A: Responsibility Ownership Planning
Phase B: Architecture Composition

The LLM proposes architectural decisions.
Python manages execution and structured artifacts.
Independent governance determines acceptance.

Development status:
    Phase A proposal generation: Implemented
    Phase A independent governance: Pending¸
    Phase B: Blocked until governance is implemented
"""

from __future__ import annotations

import json
import logging
import time

from copy import deepcopy
from typing import Any

from agent.state import AgentState
from agent.model.llama_llm import get_llama_model


# ============================================================
# 1. CONFIGURATION
# ============================================================

LOGGER = logging.getLogger(__name__)

ENGINE_VERSION = "2.0.0"

MAX_OWNERSHIP_ATTEMPTS = 2


# ============================================================
# 2. EXCEPTIONS
# ============================================================

class ArchitectureError(Exception):
    """Base exception for Engine 2."""


class ArchitectureInputError(ArchitectureError):
    """Invalid or unapproved upstream requirements."""


class ArchitectureResponseError(ArchitectureError):
    """Invalid LLM response."""


# ============================================================
# 3. GENERAL UTILITIES
# ============================================================

def _is_nonempty_string(value: Any) -> bool:
    """Check whether a value is meaningful text."""

    return isinstance(value, str) and bool(value.strip())


def _is_string_list(value: Any) -> bool:
    """Check whether a value is a list of nonempty strings."""

    return (
        isinstance(value, list)
        and all(_is_nonempty_string(item) for item in value)
    )


def _add_log(state: AgentState, message: str) -> None:
    """Record an Engine 2 execution event."""

    state.setdefault("logs", []).append(
        f"[E2] {message}"
    )

    LOGGER.info("[E2] %s", message)


def _to_json(value: Any) -> str:
    """Serialize structured information for LLM prompts."""

    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
    )


# ============================================================
# 4. E1 INPUT VALIDATION
# ============================================================

def _validate_e1_input(state: AgentState) -> dict:
    """
    Verify that Engine 2 receives approved E1 artifacts.

    This function does not regenerate requirements,
    modify E1 output, or synthesize E1 approval.
    """

    source = state.get("requirement")

    if not _is_nonempty_string(source):
        raise ArchitectureInputError(
            "Original software requirement is missing."
        )

    canonical = state.get(
        "requirement_model_structured"
    )

    if not isinstance(canonical, dict):
        raise ArchitectureInputError(
            "Canonical E1 requirement model is missing."
        )

    canonical_governance = state.get(
        "universal_requirement_governance"
    )

    if not isinstance(canonical_governance, dict):
        raise ArchitectureInputError(
            "Canonical E1 governance record is missing."
        )

    if canonical_governance.get("approved") is not True:
        raise ArchitectureInputError(
            "Canonical E1 requirements are not approved."
        )

    if canonical_governance.get("structural_valid") is not True:
        raise ArchitectureInputError(
            "Canonical E1 structural validation failed."
        )

    if canonical_governance.get("errors"):
        raise ArchitectureInputError(
            "Canonical E1 governance contains errors."
        )

    final_governance = state.get(
        "requirement_governance"
    )

    if not isinstance(final_governance, dict):
        raise ArchitectureInputError(
            "Final E1 governance record is missing."
        )

    if final_governance.get("valid") is not True:
        raise ArchitectureInputError(
            "Final E1 governance has not accepted the requirements."
        )

    if final_governance.get("errors"):
        raise ArchitectureInputError(
            "Final E1 governance contains errors."
        )

    legacy_analysis = state.get("analysis_structured")

    if not isinstance(legacy_analysis, dict) or not legacy_analysis:
        raise ArchitectureInputError(
            "Accepted E1 analysis is missing."
        )

    projection = state.get("requirement_legacy_projection")

    if (
        not isinstance(projection, dict)
        or projection.get("success") is not True
        or projection.get("errors")
    ):
        raise ArchitectureInputError(
            "Accepted E1 legacy projection is missing or invalid."
        )

    projected_analysis = projection.get("legacy_analysis")

    analysis_body = deepcopy(legacy_analysis)
    embedded_validation = analysis_body.pop("validation", None)

    if embedded_validation is not None:
        if (
            not isinstance(embedded_validation, dict)
            or embedded_validation.get("valid") is not True
            or embedded_validation.get("errors")
        ):
            raise ArchitectureInputError(
                "Embedded E1 validation is inconsistent."
            )

    if analysis_body != projected_analysis:
        raise ArchitectureInputError(
            "Accepted analysis differs from the recorded E1 projection."
        )

    requirements = canonical.get("requirements")

    if not isinstance(requirements, list) or not requirements:
        raise ArchitectureInputError(
            "Canonical E1 model contains no requirements."
        )

    requirement_ids = set()

    for index, requirement in enumerate(requirements):

        if not isinstance(requirement, dict):
            raise ArchitectureInputError(
                f"Requirement at index {index} is invalid."
            )

        requirement_id = requirement.get("id")
        statement = requirement.get("statement")

        if not _is_nonempty_string(requirement_id):
            raise ArchitectureInputError(
                f"Requirement at index {index} has no valid ID."
            )

        if requirement_id in requirement_ids:
            raise ArchitectureInputError(
                f"Duplicate requirement ID: {requirement_id}"
            )

        if not _is_nonempty_string(statement):
            raise ArchitectureInputError(
                f"Requirement {requirement_id} has no statement."
            )

        requirement_ids.add(requirement_id)

    return deepcopy(canonical)


# ============================================================
# 5. LLM RESPONSE PROCESSING
# ============================================================

def _extract_response_text(response: Any) -> str:
    """
    Extract text from a supported LLM response.

    Supports plain strings and message-like responses.
    """

    if isinstance(response, str):
        text = response

    elif isinstance(getattr(response, "content", None), str):
        text = response.content

    else:
        raise ArchitectureResponseError(
            "Unsupported LLM response type."
        )

    text = text.strip()

    if not text:
        raise ArchitectureResponseError(
            "The LLM returned an empty response."
        )

    return text


def _reject_duplicate_keys(pairs: list) -> dict:
    """Reject ambiguous JSON objects with duplicate keys."""

    result = {}

    for key, value in pairs:

        if key in result:
            raise ArchitectureResponseError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


def _reject_invalid_constant(value: str) -> None:
    """Reject non-standard JSON numerical constants."""

    raise ArchitectureResponseError(
        f"Invalid JSON constant: {value}"
    )


def _parse_json_response(raw_response: str) -> dict:
    """
    Parse a complete JSON object.

    Accepts plain JSON or a single Markdown JSON fence.
    Does not repair malformed JSON or extract arbitrary
    fragments from an otherwise invalid response.
    """

    text = raw_response.strip()

    if text.startswith("```"):

        lines = text.splitlines()

        if (
            len(lines) < 3
            or lines[0].strip().lower() not in ("```", "```json")
            or lines[-1].strip() != "```"
        ):
            raise ArchitectureResponseError(
                "Invalid Markdown JSON wrapper."
            )

        text = "\n".join(lines[1:-1]).strip()

    try:

        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_invalid_constant,
        )

    except json.JSONDecodeError as error:

        raise ArchitectureResponseError(
            f"Invalid JSON response: {error}"
        ) from error

    if not isinstance(parsed, dict):
        raise ArchitectureResponseError(
            "The LLM response must be a JSON object."
        )

    if not parsed:
        raise ArchitectureResponseError(
            "The LLM returned an empty JSON object."
        )

    return parsed


# ============================================================
# 6. PHASE A INPUT PREPARATION
# ============================================================

def _prepare_ownership_input(
    canonical: dict,
    target_requirement: dict,
    existing_assignments: list[dict],
) -> dict:
    """
    Prepare context for one responsibility ownership decision.

    All canonical E1 requirements remain available as context.
    Previous ownership assignments remain proposals.
    """

    return {
        "canonical_model": deepcopy(canonical),

        "target_requirement": deepcopy(
            target_requirement
        ),

        "previous_ownership_proposals": [
            {
                "requirement_id": item["requirement_id"],
                "owner": item["owner"],
                "responsibility": item["responsibility"],
            }
            for item in existing_assignments
        ],
    }


# ============================================================
# 7. PHASE A PROMPT
# ============================================================

def _build_ownership_prompt(
    ownership_input: dict,
    feedback: str | None = None,
) -> str:
    """
    Construct the Phase A responsibility planning prompt.

    The LLM proposes ownership.
    It does not approve its own proposal.
    """

    prompt = """
You are a software architecture responsibility planner.

You are executing Phase A of Engine 2 in an
architecture-aware software generation pipeline.

Your task is to assign one primary logical software
responsibility owner to the target requirement.

The canonical requirement model is authoritative.

Other requirements provide global system context.
Previous ownership proposals are unapproved suggestions.

RESPONSIBILITY PLANNING OBJECTIVES

1. Identify the responsibility required by the target.
2. Assign an appropriate primary logical owner.
3. Group related responsibilities when appropriate.
4. Avoid unnecessary responsibility fragmentation.
5. Preserve the complete meaning of the requirement.
6. Identify unresolved architectural uncertainties.

REQUIREMENT PRESERVATION

Preserve all explicitly specified:

- Actors
- Actions
- Resources
- Permissions
- Restrictions
- Conditions
- Numerical bounds
- Temporal constraints
- Technology constraints
- Expected outcomes
- Quality obligations

Do not introduce unsupported mandatory functionality.

Do not weaken, strengthen, or replace a requirement.

An architectural owner is a logical software
responsibility area, not a human actor.

Reuse an existing proposed owner only when the
responsibilities genuinely belong together.

Do not combine unrelated responsibilities merely
to reduce the number of owners.

PHASE A BOUNDARIES

Do not select an architecture style.
Do not select design patterns.
Do not generate source code.
Do not define physical files or directories.
Do not claim that your proposal has been approved.

OUTPUT CONTRACT

Return exactly one JSON object with the following shape:

{
    "requirement_id": "exact target requirement ID",
    "owner": "logical responsibility owner",
    "responsibility": "responsibility assigned to the owner",
    "ownership_reason": "reason for choosing this owner",
    "unresolved_questions": []
}

The first four fields must be nonempty strings.

The unresolved_questions field must be an array of strings.

Do not add fields outside this contract.

Return JSON only.
Do not include explanations outside the JSON object.

AUTHORITATIVE INPUT:
"""

    prompt += _to_json(ownership_input)

    if feedback:

        prompt += """

PREVIOUS ATTEMPT FEEDBACK:

The previous response failed output-contract validation.

Correct the following issue without changing the
authoritative requirement:

"""

        prompt += feedback

    return prompt


# ============================================================
# 8. PHASE A RESPONSE CONTRACT
# ============================================================

def _validate_ownership_response(
    candidate: dict,
    requirement: dict,
) -> dict:
    """
    Validate the structure of an ownership proposal.

    These checks establish output-contract validity only.
    They do not establish semantic correctness.
    """

    expected_fields = {
        "requirement_id",
        "owner",
        "responsibility",
        "ownership_reason",
        "unresolved_questions",
    }

    actual_fields = set(candidate)

    missing = expected_fields - actual_fields
    unexpected = actual_fields - expected_fields

    if missing:
        raise ArchitectureResponseError(
            "Missing fields: "
            + ", ".join(sorted(missing))
        )

    if unexpected:
        raise ArchitectureResponseError(
            "Unexpected fields: "
            + ", ".join(sorted(unexpected))
        )

    if candidate["requirement_id"] != requirement["id"]:
        raise ArchitectureResponseError(
            f"Expected requirement ID {requirement['id']}, "
            f"received {candidate['requirement_id']}."
        )

    for field in (
        "owner",
        "responsibility",
        "ownership_reason",
    ):

        if not _is_nonempty_string(candidate[field]):
            raise ArchitectureResponseError(
                f"Field '{field}' must be a nonempty string."
            )

    if not _is_string_list(candidate["unresolved_questions"]):
        raise ArchitectureResponseError(
            "unresolved_questions must be a list of strings."
        )

    # Preserve authoritative requirement information
    # directly from E1 rather than asking the LLM to copy it.

    return {
        "requirement_id": requirement["id"],

        "statement": requirement["statement"],

        "source_requirement": deepcopy(requirement),

        "owner": candidate["owner"].strip(),

        "responsibility": candidate[
            "responsibility"
        ].strip(),

        "ownership_reason": candidate[
            "ownership_reason"
        ].strip(),

        "unresolved_questions": deepcopy(
            candidate["unresolved_questions"]
        ),
    }


# ============================================================
# 9. PHASE A OWNERSHIP GENERATION
# ============================================================

def _generate_ownership_assignment(
    llm: Any,
    canonical: dict,
    requirement: dict,
    existing_assignments: list[dict],
    evidence: dict,
) -> dict:
    """
    Generate one responsibility ownership proposal.

    Retries are restricted to malformed responses and
    output-contract violations.

    No semantic approval is granted here.
    """

    requirement_id = requirement["id"]

    ownership_input = _prepare_ownership_input(
        canonical,
        requirement,
        existing_assignments,
    )

    feedback = None

    for attempt in range(1, MAX_OWNERSHIP_ATTEMPTS + 1):

        prompt = _build_ownership_prompt(
            ownership_input,
            feedback,
        )

        record = {
            "requirement_id": requirement_id,
            "attempt": attempt,
            "prompt": prompt,
            "raw_response": None,
            "parsed_candidate": None,
            "structural_valid": False,
            "semantic_approval": False,
            "status": "started",
            "error": None,
            "duration_seconds": None,
        }

        evidence["attempts"].append(record)

        started_at = time.perf_counter()

        try:

            # --------------------------------------------
            # Invoke the configured LLM.
            # JSON mode is intentionally not forced.
            # --------------------------------------------

            evidence["llm_calls"] += 1

            response = llm.invoke(prompt)

            raw_response = _extract_response_text(
                response
            )

            record["raw_response"] = raw_response

            # --------------------------------------------
            # Parse the complete JSON response.
            # --------------------------------------------

            candidate = _parse_json_response(
                raw_response
            )

            record["parsed_candidate"] = deepcopy(
                candidate
            )

            # --------------------------------------------
            # Validate the response contract.
            # --------------------------------------------

            assignment = _validate_ownership_response(
                candidate,
                requirement,
            )

            record["structural_valid"] = True
            record["status"] = "proposal_generated"

            return assignment

        except ArchitectureResponseError as error:

            record["status"] = "invalid_response"
            record["error"] = str(error)

            feedback = str(error)

            LOGGER.warning(
                "Phase A response rejected for %s, attempt %s: %s",
                requirement_id,
                attempt,
                error,
            )

        except Exception as error:

            record["status"] = "execution_failure"
            record["error"] = str(error)

            raise ArchitectureError(
                f"Phase A execution failed for "
                f"{requirement_id}: {error}"
            ) from error

        finally:

            record["duration_seconds"] = round(
                time.perf_counter() - started_at,
                6,
            )

    raise ArchitectureResponseError(
        f"Unable to generate a structurally valid "
        f"ownership proposal for {requirement_id} "
        f"after {MAX_OWNERSHIP_ATTEMPTS} attempts."
    )


# ============================================================
# 10. OWNERSHIP PLAN ASSEMBLY
# ============================================================

def _assemble_ownership_plan(
    canonical: dict,
    assignments: list[dict],
) -> dict:
    """
    Assemble individual proposals into one ownership plan.

    Python establishes requirement inventory and mappings.
    No architecture style or design pattern is selected.
    """

    expected_ids = [
        requirement["id"]
        for requirement in canonical["requirements"]
    ]

    actual_ids = [
        assignment["requirement_id"]
        for assignment in assignments
    ]

    if len(actual_ids) != len(set(actual_ids)):
        raise ArchitectureError(
            "Ownership plan contains duplicate assignments."
        )

    if set(expected_ids) != set(actual_ids):
        raise ArchitectureError(
            "Ownership plan does not match the E1 inventory."
        )

    owner_inventory = {}

    unresolved_questions = []

    for assignment in assignments:

        owner = assignment["owner"]

        if owner not in owner_inventory:

            owner_inventory[owner] = {
                "name": owner,
                "requirement_ids": [],
                "responsibilities": [],
            }

        owner_inventory[owner]["requirement_ids"].append(
            assignment["requirement_id"]
        )

        owner_inventory[owner]["responsibilities"].append(
            assignment["responsibility"]
        )

        for question in assignment["unresolved_questions"]:

            unresolved_questions.append({
                "requirement_id": assignment[
                    "requirement_id"
                ],
                "question": question,
            })

    return {
        "schema_version": "2.0",

        "phase": "responsibility_ownership_planning",

        "status": "pending_governance",

        "requirements": deepcopy(assignments),

        "owners": list(owner_inventory.values()),

        "unresolved_questions": unresolved_questions,

        "summary": {
            "requirement_count": len(expected_ids),
            "assignment_count": len(assignments),
            "owner_count": len(owner_inventory),
            "unresolved_question_count": len(
                unresolved_questions
            ),
        },

        "structural_validation": {
            "valid": True,
            "errors": [],
        },

        "semantic_approval": False,

        "approved": False,
    }


# ============================================================
# 11. PHASE A EXECUTION
# ============================================================

def _run_phase_a(
    state: AgentState,
    canonical: dict,
    evidence: dict,
) -> dict:
    """
    Execute responsibility ownership planning.

    Every approved canonical requirement receives
    exactly one proposed primary responsibility owner.
    """

    _add_log(
        state,
        "Phase A: Responsibility Ownership Planning started."
    )

    llm = get_llama_model()

    evidence["model"] = getattr(
        llm,
        "model",
        None,
    )

    evidence["temperature"] = getattr(
        llm,
        "temperature",
        None,
    )

    evidence["response_strategy"] = (
        "prompt_requested_json"
    )

    requirements = canonical["requirements"]

    assignments = []

    for index, requirement in enumerate(requirements, start=1):

        requirement_id = requirement["id"]

        evidence["current_requirement_id"] = requirement_id

        _add_log(
            state,
            f"Planning ownership for {requirement_id} "
            f"({index}/{len(requirements)})."
        )

        assignment = _generate_ownership_assignment(
            llm=llm,
            canonical=canonical,
            requirement=requirement,
            existing_assignments=assignments,
            evidence=evidence,
        )

        assignments.append(assignment)

        evidence["completed_assignments"] = deepcopy(
            assignments
        )

        _add_log(
            state,
            f"Ownership proposed: {requirement_id} "
            f"-> {assignment['owner']}"
        )

    plan = _assemble_ownership_plan(
        canonical,
        assignments,
    )

    evidence["current_requirement_id"] = None

    _add_log(
        state,
        "Phase A proposal generation completed."
    )

    return plan


# ============================================================
# 12. PHASE B BOUNDARY
# ============================================================

def _run_phase_b(
    state: AgentState,
    canonical: dict,
    ownership_plan: dict,
) -> dict:
    """
    Phase B: Architecture Composition.

    Intentionally unavailable during Phase A development.

    Phase B must consume independently approved ownership
    plans rather than raw LLM proposals.
    """

    raise ArchitectureError(
        "Phase B is not implemented in this development version."
    )


# ============================================================
# 13. ENGINE 2 STATE INITIALIZATION
# ============================================================

def _initialize_e2_state(state: AgentState) -> None:
    """
    Reset E2 artifacts before starting a new architecture run.

    Prevent previously approved architecture from being
    mistaken for the result of the current execution.
    """

    state["current_step"] = "architecture_reasoning"

    state["architecture"] = ""

    state["architecture_structured"] = {}

    state["approved_architecture_structured"] = {}

    state["candidate_architecture_structured"] = {}

    state["architecture_ownership_planning"] = {}

    state["architecture_attempt_count"] = 0

    state["architecture_generation_llm_calls"] = 0

    state["architecture_experiment_evidence"] = {}

    state["architecture_governance"] = {
        "valid": False,
        "approved": False,
        "status": "not_started",
        "errors": [],
        "warnings": [],
        "limitations": [],
    }


# ============================================================
# 14. ENGINE 2 ENTRY POINT
# ============================================================

def reason_architecture(state: AgentState) -> AgentState:
    """
    Public Engine 2 entry point.

    Execution order:

        1. Validate approved E1 input.
        2. Generate Phase A ownership proposals.
        3. Retain structured proposals and evidence.
        4. Await independent Phase A governance.

    The public interface is retained for LangGraph
    and Streamlit compatibility.
    """

    _initialize_e2_state(state)

    started_at = time.perf_counter()

    evidence = {
        "engine_version": ENGINE_VERSION,
        "engine": "E2",
        "phase": "phase_a",
        "status": "started",
        "model": None,
        "temperature": None,
        "llm_calls": 0,
        "attempts": [],
        "completed_assignments": [],
        "current_requirement_id": None,
        "failure_phase": None,
        "duration_seconds": None,
        "errors": [],
    }

    phase = "input_validation"

    _add_log(
        state,
        f"Architecture Engine {ENGINE_VERSION} started."
    )

    try:

        # --------------------------------------------
        # Step 1: Validate upstream E1 input.
        # --------------------------------------------

        canonical = _validate_e1_input(state)

        _add_log(
            state,
            "Recorded E1 approval and input checks passed."
        )

        # --------------------------------------------
        # Step 2: Execute Phase A.
        # --------------------------------------------

        phase = "phase_a"

        ownership_plan = _run_phase_a(
            state,
            canonical,
            evidence,
        )

        state["architecture_ownership_planning"] = {
            "enabled": True,
            "status": "pending_governance",
            "plan": ownership_plan,
            "approved": False,
            "structural_validation": deepcopy(
                ownership_plan["structural_validation"]
            ),
            "semantic_review": {
                "semantic_approval": False,
                "review_required": True,
                "status": "pending",
            },
            "llm_calls": evidence["llm_calls"],
        }

        # --------------------------------------------
        # Step 3: Preserve human-readable output.
        # --------------------------------------------

        state["architecture"] = _to_json({
            "engine": "E2",
            "phase": "Phase A",
            "status": "pending_governance",
            "ownership_plan": ownership_plan,
        })

        # --------------------------------------------
        # Step 4: Block architecture publication.
        # --------------------------------------------

        state["architecture_governance"] = {
            "valid": False,
            "approved": False,
            "status": "pending_phase_a_governance",

            "errors": [
                "Independent Phase A governance "
                "has not accepted the ownership plan."
            ],

            "warnings": [],

            "limitations": [
                "Structural validity does not establish "
                "semantic correctness.",

                "Phase B is intentionally blocked "
                "during Phase A development.",
            ],
        }

        evidence["status"] = "pending_governance"

        _add_log(
            state,
            "Phase A proposal retained. "
            "Phase B blocked pending independent governance."
        )

    except Exception as error:

        message = str(error)

        evidence["status"] = "failed"
        evidence["failure_phase"] = phase
        evidence["errors"].append(message)

        state["architecture_ownership_planning"] = {
            "enabled": True,
            "status": "failed",
            "approved": False,
            "plan": None,
            "partial_assignments": deepcopy(
                evidence["completed_assignments"]
            ),
            "errors": [message],
            "llm_calls": evidence["llm_calls"],
        }

        state["architecture_governance"] = {
            "valid": False,
            "approved": False,
            "status": "failed",
            "errors": [message],
            "warnings": [],
            "limitations": [],
        }

        state["architecture"] = (
            f"Architecture generation failed "
            f"during {phase}: {message}"
        )

        _add_log(
            state,
            f"Architecture generation failed: {message}"
        )

        LOGGER.exception(
            "Engine 2 failed during %s.",
            phase,
        )

    finally:

        evidence["duration_seconds"] = round(
            time.perf_counter() - started_at,
            6,
        )

        state["architecture_generation_llm_calls"] = (
            evidence["llm_calls"]
        )

        state["architecture_experiment_evidence"] = (
            evidence
        )

        _add_log(
            state,
            f"E2 finished with status: {evidence['status']}."
        )

        _add_log(
            state,
            f"Total LLM calls: {evidence['llm_calls']}."
        )

        _add_log(
            state,
            f"Execution time: "
            f"{evidence['duration_seconds']} seconds."
        )

    return state
