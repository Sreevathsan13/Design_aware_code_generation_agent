
"""
Constraint-Governed Software Evaluator
======================================

Final LangGraph evaluation node for:

Constraint-Governed Architecture-Preserving Software
Generation and Repair with Large Language Models.

Responsibilities
----------------
1. Collect available pipeline evidence.
2. Invoke deterministic Evaluation Governance.
3. Preserve governance decisions and research metrics.
4. Construct stage-level governance traceability.
5. Assess revision-bound repair effectiveness.
6. Apply a final, fail-closed acceptance decision.
7. Produce a structured evaluation and readable report.
8. Return an AgentState update.

This module does not:
- Call an LLM.
- Execute generated code.
- Modify generated project files.
- Retest repaired projects.
- Claim formal architecture preservation.
- Treat missing evidence as successful verification.

Expected integration
--------------------
agent.nodes.evaluation_governance:
    govern_evaluation(state) -> dict
    generate_evaluation_report(evaluation) -> str

LangGraph entry point:
    evaluate_solution(state: AgentState) -> AgentState
"""

from __future__ import annotations
from agent.diagnostics import log_exception, observed_stage

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from agent.state import AgentState
from agent.nodes.evaluation_governance import (
    govern_evaluation,
    generate_evaluation_report,
)


EVALUATOR_VERSION = "2.0.0"
EVALUATION_STEP_NAME = "evaluate_solution"

MAX_DISPLAY_ERRORS = 20
MAX_DISPLAY_WARNINGS = 20

STAGE_DIMENSIONS = {
    "requirement_analysis": "requirements",
    "architecture_design": "architecture",
    "pattern_selection": "patterns",
    "project_design": "project_design",
    "code_generation": "code_generation",
    "project_completeness": "project_completeness",
    "testing": "testing",
    "code_repair": "repair",
    "architecture_preservation": "architecture_preservation",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def _as_dict(value: Any) -> dict:
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _as_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    return []


def _safe_int(
    value: Any,
    default: int = 0,
) -> int:
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    ):
        return value

    return default


def _unique_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]

    if not isinstance(value, list):
        return []

    result = []
    seen = set()

    for item in value:
        message = str(item).strip()

        if not message or message in seen:
            continue

        seen.add(message)
        result.append(message)

    return result


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fingerprint(value: Any) -> str | None:
    if (
        isinstance(value, str)
        and len(value) == 64
        and all(
            char in "0123456789abcdef"
            for char in value
        )
    ):
        return value

    return None


# ============================================================
# PIPELINE EVIDENCE
# ============================================================

def _pipeline_evidence(
    state: Mapping[str, Any],
) -> dict:
    """
    Summarize which evidence objects are present.

    Evidence presence is not evidence of governance success.
    """
    requirement = state.get("requirement")

    requirement_governance = _as_dict(
        state.get("requirement_governance")
    )

    analysis = _as_dict(
        state.get("analysis_structured")
    )

    architecture = _as_dict(
        state.get("architecture_structured")
    )

    patterns = _as_dict(
        state.get("pattern_details")
    )

    project_design = _as_dict(
        state.get("project_design_structured")
    )

    project_validation = _as_dict(
        state.get("project_design_validation")
    )

    generated_files = _as_dict(
        state.get("generated_files")
    )

    generation_diagnostics = _as_dict(
        state.get("generation_diagnostics")
    )

    test_details = _as_dict(
        state.get("test_details")
    )

    review = _as_dict(
        state.get("review_structured")
    )

    test_governance = _as_dict(
        test_details.get("test_governance")
    )

    return {
        "requirement_present": (
            isinstance(requirement, str)
            and bool(requirement.strip())
        ),
        "requirement_governance_present": bool(
            requirement_governance
        ),
        "analysis_present": bool(analysis),
        "architecture_present": bool(architecture),
        "pattern_decisions_present": bool(patterns),
        "project_design_present": bool(project_design),
        "candidate_file_count": len(_as_list(project_design.get('files'))),
        "approved_project_contract_present": project_validation.get('valid') is True,
        "approved_file_count": (len(_as_list(project_design.get('files')))
                                if project_validation.get('valid') is True else 0),
        "project_design_validation_present": bool(
            project_validation
        ),
        "generated_file_count": len(generated_files),
        "generation_diagnostics_present": bool(
            generation_diagnostics
        ),
        "test_details_present": bool(test_details),
        "test_governance_present": bool(test_governance),
        "test_governance_accepted": (
            test_governance.get("accepted") is True
        ),
        "review_present": bool(review),
        "refinement_attempts": _safe_int(
            state.get("refinement_attempts")
        ),
    }


# ============================================================
# GOVERNANCE TRACEABILITY
# ============================================================

def _governance_traceability(
    evaluation: dict,
) -> dict:
    """
    Map each pipeline stage to its deterministic
    evaluation dimension.
    """
    dimensions = _as_dict(
        evaluation.get("dimensions")
    )

    stages = []

    for stage_name, dimension_name in (
        STAGE_DIMENSIONS.items()
    ):
        dimension = _as_dict(
            dimensions.get(dimension_name)
        )

        status = dimension.get(
            "status",
            "insufficient",
        )

        stages.append({
            "stage": stage_name,
            "dimension": dimension_name,
            "status": status,
            "passed": status == "passed",
            "applicable": dimension.get(
                "applicable", True
            ),
            "evidence": _as_dict(
                dimension.get("evidence")
            ),
        })

    return {
        "stages": stages,
        "stage_count": len(stages),
        "passed_stage_count": sum(
            stage["passed"]
            for stage in stages
        ),
        "failed_stage_count": sum(
            stage["status"] == "failed"
            for stage in stages
        ),
        "insufficient_stage_count": sum(
            stage["status"] == "insufficient"
            for stage in stages
        ),
        "not_applicable_stage_count": sum(
            stage["status"] == "not_applicable"
            for stage in stages
        ),
    }


# ============================================================
# REPAIR EFFECTIVENESS
# ============================================================

def _repair_effectiveness(
    state: Mapping[str, Any],
    evaluation: dict,
) -> dict:
    """
    Report repair effectiveness using the authoritative
    Repair and Testing dimensions from Evaluation Governance.

    This node does not independently promote a repair
    to "verified" based on a fingerprint comparison alone.
    """
    refinement_attempts = _safe_int(
        state.get("refinement_attempts")
    )

    review = _as_dict(
        state.get("review_structured")
    )

    dimensions = _as_dict(
        evaluation.get("dimensions")
    )

    repair_dimension = _as_dict(
        dimensions.get("repair")
    )

    testing_dimension = _as_dict(
        dimensions.get("testing")
    )

    repair_evidence = _as_dict(
        repair_dimension.get("evidence")
    )

    testing_evidence = _as_dict(
        testing_dimension.get("evidence")
    )

    modified_files = _as_list(
        review.get("refined_files")
    )

    created_files = _as_list(
        review.get("created_files")
    )

    repair_status = repair_dimension.get(
        "status",
        "insufficient",
    )

    test_status = testing_dimension.get(
        "status",
        "insufficient",
    )

    applicable = (
        refinement_attempts > 0
        or repair_dimension.get("applicable") is True
    )

    current_fingerprint = _fingerprint(
        evaluation.get("project_fingerprint")
    )

    tested_fingerprint = _fingerprint(
        testing_evidence.get(
            "tested_project_fingerprint"
        )
    )

    approved_fingerprint = _fingerprint(
        repair_evidence.get(
            "approved_project_fingerprint"
        )
    )

    original_fingerprint = _fingerprint(
        repair_evidence.get(
            "original_project_fingerprint"
        )
    )

    revision_bound = (
        current_fingerprint is not None
        and tested_fingerprint == current_fingerprint
        and testing_evidence.get(
            "source_revision_verified"
        ) is True
    )

    repair_revision_bound = (
        approved_fingerprint is not None
        and current_fingerprint == approved_fingerprint
        and original_fingerprint is not None
        and current_fingerprint != original_fingerprint
    )

    governance_accepted = (
        repair_evidence.get(
            "proposal_accepted"
        ) is True
        and repair_evidence.get(
            "project_accepted_for_retest"
        ) is True
    )

    post_repair_tests_accepted = (
        test_status == "passed"
        and testing_evidence.get(
            "governance_accepted"
        ) is True
        and testing_evidence.get(
            "acceptance_level"
        ) == "tests_passed"
        and revision_bound
        and testing_evidence.get(
            "retest_pending"
        ) is False
    )

    effectiveness_verified = (
        applicable
        and repair_status == "passed"
        and governance_accepted
        and repair_revision_bound
        and post_repair_tests_accepted
    )

    if not applicable:
        status = "not_applicable"
        explanation = (
            "No completed governed refinement cycle "
            "was recorded."
        )

    elif effectiveness_verified:
        status = "verified_effective"
        explanation = (
            "The governed repair was accepted, the "
            "approved repaired source revision matches "
            "the current project, and the automated "
            "retest was accepted for that revision."
        )

    elif repair_status == "failed":
        status = "failed"
        explanation = (
            "Repair governance rejected the repair "
            "or detected inconsistent revision evidence."
        )

    elif governance_accepted:
        status = "awaiting_verified_retest"
        explanation = (
            "A repair was approved, but complete "
            "revision-bound retest evidence has "
            "not been established."
        )

    else:
        status = "insufficient"
        explanation = (
            "The available evidence does not establish "
            "the effectiveness of the recorded repair."
        )

    return {
        "applicable": applicable,
        "status": status,
        "refinement_attempts": refinement_attempts,
        "files_modified": len(modified_files),
        "files_created": len(created_files),
        "modified_files": modified_files,
        "created_files": created_files,
        "governance_accepted": governance_accepted,
        "post_repair_tests_accepted": (
            post_repair_tests_accepted
        ),
        "revision_bound_test_evidence": revision_bound,
        "approved_repair_revision_verified": (
            repair_revision_bound
        ),
        "effectiveness_verified": (
            effectiveness_verified
        ),
        "current_project_fingerprint": (
            current_fingerprint
        ),
        "tested_project_fingerprint": (
            tested_fingerprint
        ),
        "approved_project_fingerprint": (
            approved_fingerprint
        ),
        "original_project_fingerprint": (
            original_fingerprint
        ),
        "explanation": explanation,
    }


# ============================================================
# FINAL ACCEPTANCE
# ============================================================

def _final_acceptance(
    evaluation: dict,
    repair_effectiveness: dict,
) -> dict:
    """
    Apply final acceptance without changing the original
    Evaluation Governance decision.

    A repair that has not been verified cannot be accepted.
    """
    governance_accepted = (
        evaluation.get("valid") is True
        and evaluation.get("accepted") is True
        and evaluation.get("outcome") == "verified_success"
    )

    repair_applicable = (
        repair_effectiveness.get("applicable") is True
    )

    repair_verified = (
        repair_effectiveness.get(
            "effectiveness_verified"
        ) is True
    )

    if governance_accepted and (
        not repair_applicable
        or repair_verified
    ):
        return {
            "accepted": True,
            "outcome": "verified_success",
            "reason": (
                "All required governance and automated "
                "test acceptance checks passed."
                if not repair_applicable
                else
                "All required governance checks passed, "
                "and the governed repair was verified "
                "against accepted retest evidence for "
                "the approved source revision."
            ),
            "governance_accepted": True,
            "repair_verification_required": (
                repair_applicable
            ),
            "repair_verified": repair_verified,
        }

    if governance_accepted and repair_applicable:
        return {
            "accepted": False,
            "outcome": "partial_validation",
            "reason": (
                "Evaluation Governance reported success, "
                "but the evaluator could not independently "
                "establish revision-bound repair effectiveness."
            ),
            "governance_accepted": True,
            "repair_verification_required": True,
            "repair_verified": False,
        }

    return {
        "accepted": False,
        "outcome": evaluation.get(
            "outcome",
            "insufficient_evidence",
        ),
        "reason": evaluation.get(
            "outcome_explanation",
            "Final governance acceptance was not established.",
        ),
        "governance_accepted": False,
        "repair_verification_required": (
            repair_applicable
        ),
        "repair_verified": repair_verified,
    }


# ============================================================
# FINAL REPORT
# ============================================================

def _build_final_report(
    evaluation: dict,
    evidence: dict,
    traceability: dict,
    repair_effectiveness: dict,
    final_acceptance: dict,
) -> str:
    """
    Extend the deterministic governance report with
    pipeline evidence, traceability and final acceptance.
    """
    base_report = generate_evaluation_report(
        evaluation
    )

    lines = [
        base_report,
        "",
        "=" * 72,
        "FINAL PIPELINE ASSESSMENT",
        "=" * 72,
        "",
        "Final outcome: "
        + str(final_acceptance.get(
            "outcome",
            "insufficient_evidence",
        )),
        "Final accepted: "
        + str(final_acceptance.get(
            "accepted",
            False,
        )),
        "",
        str(final_acceptance.get(
            "reason",
            "",
        )),
        "",
        "PIPELINE TRACEABILITY",
        "-" * 72,
    ]

    for stage in traceability.get("stages", []):
        lines.append(
            "- "
            + str(stage.get("stage", "unknown"))
            + ": "
            + str(stage.get(
                "status",
                "insufficient",
            ))
        )

    lines.extend([
        "",
        "REPAIR EFFECTIVENESS",
        "-" * 72,
        "Status: "
        + str(repair_effectiveness.get(
            "status",
            "insufficient",
        )),
        "Refinement cycles: "
        + str(repair_effectiveness.get(
            "refinement_attempts",
            0,
        )),
        "Files modified: "
        + str(repair_effectiveness.get(
            "files_modified",
            0,
        )),
        "Files created: "
        + str(repair_effectiveness.get(
            "files_created",
            0,
        )),
        "Governance accepted: "
        + str(repair_effectiveness.get(
            "governance_accepted",
            False,
        )),
        "Post-repair tests accepted: "
        + str(repair_effectiveness.get(
            "post_repair_tests_accepted",
            False,
        )),
        "Approved repair revision verified: "
        + str(repair_effectiveness.get(
            "approved_repair_revision_verified",
            False,
        )),
        "Effectiveness verified: "
        + str(repair_effectiveness.get(
            "effectiveness_verified",
            False,
        )),
        "",
        str(repair_effectiveness.get(
            "explanation",
            "",
        )),
        "",
        "PIPELINE EVIDENCE",
        "-" * 72,
    ])

    for key, value in evidence.items():
        lines.append(
            f"{key}: {value}"
        )

    lines.extend([
        "",
        "RESEARCH INTERPRETATION",
        "-" * 72,
        (
            "A verified success means the implemented "
            "deterministic governance checks passed and "
            "automated test evidence met the acceptance "
            "requirements for the current source revision."
        ),
        (
            "It does not establish complete semantic "
            "correctness or formally prove GoF pattern "
            "conformance or architecture preservation."
        ),
        "",
        "=" * 72,
        "END OF FINAL PIPELINE ASSESSMENT",
        "=" * 72,
    ])

    return "\n".join(lines)


# ============================================================
# FAIL-CLOSED EVALUATION ERROR
# ============================================================

def _evaluation_failure(
    error: Exception,
) -> dict:
    """
    Return a serializable, non-accepted result when
    Evaluation Governance itself raises an exception.
    """
    message = (
        "Evaluation Governance encountered an error: "
        + str(error)
    )

    return {
        "valid": False,
        "accepted": False,
        "evaluation_version": "unavailable",
        "outcome": "insufficient_evidence",
        "outcome_explanation": (
            "The evaluation could not be completed reliably."
        ),
        "dimensions": {},
        "metrics": {},
        "errors": [message],
        "warnings": [],
        "project_fingerprint": None,
        "tested_project_fingerprint": None,
        "source_revision_verified": False,
        "limitations": [
            "The evaluation failed before a reliable "
            "governance verdict could be established."
        ],
    }


# ============================================================
# MAIN LANGGRAPH NODE
# ============================================================

@observed_stage
def evaluate_solution(
    state: AgentState,
) -> AgentState:
    """
    Final deterministic evaluation node.

    Reads the existing AgentState and returns a partial
    LangGraph state update containing:

        evaluation
        evaluation_structured
        current_step
        logs

    Generated files, test results, and repair evidence
    are never modified by this node.
    """
    logs = list(
        _as_list(state.get("logs"))
    )

    timestamp = _utc_timestamp()

    # --------------------------------------------------------
    # DETERMINISTIC EVALUATION GOVERNANCE
    # --------------------------------------------------------

    try:
        evaluation = govern_evaluation(state)

        if not isinstance(evaluation, dict):
            raise TypeError(
                "Evaluation Governance returned a "
                "non-dictionary verdict."
            )

        metrics = _as_dict(
            evaluation.get("metrics")
        )

    except Exception as error:
        log_exception(__name__)
        evaluation = _evaluation_failure(error)
        metrics = {}

    # --------------------------------------------------------
    # PIPELINE EVIDENCE AND TRACEABILITY
    # --------------------------------------------------------

    evidence = _pipeline_evidence(state)

    traceability = _governance_traceability(
        evaluation
    )

    # --------------------------------------------------------
    # REVISION-BOUND REPAIR EFFECTIVENESS
    # --------------------------------------------------------

    repair_effectiveness = _repair_effectiveness(
        state,
        evaluation,
    )

    # --------------------------------------------------------
    # FINAL ACCEPTANCE
    # --------------------------------------------------------

    final_acceptance = _final_acceptance(
        evaluation,
        repair_effectiveness,
    )

    # --------------------------------------------------------
    # STRUCTURED EVALUATION
    # --------------------------------------------------------

    evaluation_structured = dict(evaluation)

    # Keep the original governance verdict intact.
    # The final acceptance result is stored separately.
    evaluation_structured.update({
        "evaluator_version": EVALUATOR_VERSION,
        "evaluated_at_utc": timestamp,
        "metrics": metrics,
        "pipeline_evidence": evidence,
        "governance_traceability": traceability,
        "repair_effectiveness": repair_effectiveness,
        "final_acceptance": final_acceptance,
        "final_accepted": final_acceptance["accepted"],
        "final_outcome": final_acceptance["outcome"],
        "final_outcome_explanation": (
            final_acceptance["reason"]
        ),
    })

    # --------------------------------------------------------
    # HUMAN-READABLE REPORT
    # --------------------------------------------------------

    try:
        report = _build_final_report(
            evaluation=evaluation,
            evidence=evidence,
            traceability=traceability,
            repair_effectiveness=repair_effectiveness,
            final_acceptance=final_acceptance,
        )

    except Exception as error:
        log_exception(__name__)
        report = "\n".join([
            "FINAL CONSTRAINT-GOVERNED EVALUATION",
            "",
            "Outcome: "
            + str(final_acceptance["outcome"]),
            "Accepted: "
            + str(final_acceptance["accepted"]),
            "",
            "The detailed report could not be formatted.",
        ])

        warnings = _unique_strings(
            evaluation_structured.get("warnings")
        )

        warnings.append(
            "Human-readable report formatting failed: "
            + str(error)
        )

        evaluation_structured["warnings"] = (
            _unique_strings(warnings)
        )

    # --------------------------------------------------------
    # TERMINAL SUMMARY
    # --------------------------------------------------------


    errors = _unique_strings(
        evaluation_structured.get("errors")
    )

    warnings = _unique_strings(
        evaluation_structured.get("warnings")
    )


    # --------------------------------------------------------
    # LANGGRAPH STATE UPDATE
    # --------------------------------------------------------

    return {
        "evaluation": report,
        "evaluation_structured": evaluation_structured,
        "current_step": EVALUATION_STEP_NAME,
        "logs": logs + [
            (
                "Evaluation completed: "
                + final_acceptance["outcome"]
                + "; accepted="
                + str(final_acceptance["accepted"])
            )
        ],
    }
