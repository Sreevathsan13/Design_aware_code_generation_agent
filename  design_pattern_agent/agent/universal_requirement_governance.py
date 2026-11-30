"""Standalone, offline policy for Requirement Model v1.0; no pipeline integration.

Approval means structural and explicit relationship-policy checks passed. It is
not evidence of semantic completeness, entailment, satisfiability, or test success.

Policy: repeated directed (type, target_id) entries and decomposition cycles are
errors. Declaring a pair both duplicates and conflicts_with is an inconsistent
relationship declaration, not a determination that their statements contradict.
Other declared conflicts and incomplete obligation/verification information need
review and are advisory. Dependency cycles alone are not decomposition cycles.

Verification convention (within the model's existing extensible attributes):
attributes.verification is a nonempty description, a nonempty list of descriptions,
or an object with nonempty method and criteria (text or a list of text criteria).
Relationships, including constrains links from verification-classified
requirements, never substitute for the target's own attributes.verification.
"""
from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
import re
from typing import Any

from agent.requirement_model import validate_requirement_model


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _descriptions(value: Any) -> bool:
    return _text(value) or (isinstance(value, list) and bool(value)
                            and all(_text(item) for item in value))


def _verification(value: Any) -> bool:
    return _descriptions(value) or (isinstance(value, dict)
                                   and _text(value.get('method'))
                                   and _descriptions(value.get('criteria')))


def govern_universal_requirements(model: Any, source_text: Any) -> dict:
    """Return deterministic diagnostics without modifying inputs or inferring meaning.

    Diagnostic codes are stable policy identifiers. requirement_id is None for
    document-level issues or an unusable/missing requirement identifier.
    """
    diagnostics: list[dict] = []

    def emit(code, severity, message, requirement_id=None):
        diagnostics.append({'code': code, 'severity': severity, 'message': message,
                            'requirement_id': requirement_id})

    def result(structural_valid):
        errors = [item['message'] for item in diagnostics if item['severity'] == 'error']
        warnings = [item['message'] for item in diagnostics if item['severity'] == 'warning']
        return {'approved': structural_valid and not errors,
                'structural_valid': structural_valid, 'errors': errors,
                'warnings': warnings, 'diagnostics': diagnostics}

    # Always invoke the canonical validator first. Failure or exceptions can
    # never be converted into approval, and invalid shapes are not traversed.
    try:
        structural = validate_requirement_model(model, source_text)
    except Exception as exc:
        emit('STRUCTURAL_VALIDATION_EXCEPTION', 'error',
             f'Structural validation could not complete ({type(exc).__name__}).')
        return result(False)
    if structural.get('valid') is not True or structural.get('errors'):
        for message in sorted(set(structural.get('errors', []))):
            rid = None
            match = re.match(r'requirements\[(\d+)\]', message)
            if match and isinstance(model, dict) and isinstance(model.get('requirements'), list):
                index = int(match.group(1))
                if index < len(model['requirements']):
                    item = model['requirements'][index]
                    if isinstance(item, dict) and _text(item.get('id')):
                        rid = item['id']
            if message.startswith('duplicate requirement id: '):
                rid = message.removeprefix('duplicate requirement id: ')
            emit('STRUCTURAL_VALIDATION_ERROR', 'error', message, rid)
        if not diagnostics:
            emit('STRUCTURAL_VALIDATION_ERROR', 'error', 'Canonical structural validation did not pass.')
        return result(False)

    requirements = model['requirements']
    by_id = {item['id']: item for item in requirements}
    decomposition = {rid: set() for rid in by_id}
    pairs: dict[tuple[str, str], set[str]] = {}
    children: dict[str, set[str]] = {}

    for req in requirements:
        rid = req['id']
        parent = req.get('parent_id')
        if parent is not None:
            decomposition[rid].add(parent)
            children.setdefault(parent, set()).add(rid)
        seen = set()
        for rel in req.get('relationships', []):
            kind, target = rel['type'], rel['target_id']
            key = (kind, target)
            if key in seen:
                emit('DUPLICATE_RELATIONSHIP', 'error',
                     f'{rid}: repeated {kind} relationship to {target}.', rid)
                continue
            seen.add(key)
            pairs.setdefault(tuple(sorted((rid, target))), set()).add(kind)
            if kind == 'refines':
                decomposition[rid].add(target)
                children.setdefault(target, set()).add(rid)

    # Stable ordering avoids set/hash-order differences between Python processes.
    ordered_graph = {rid: sorted(decomposition[rid]) for rid in sorted(decomposition)}
    try:
        TopologicalSorter(ordered_graph).prepare()
    except CycleError as exc:
        cycle = exc.args[1]
        emit('DECOMPOSITION_CYCLE', 'error',
             'Decomposition cycle across parent_id/refines declarations: ' + ' -> '.join(cycle) + '.', cycle[0])

    for (left, right), kinds in sorted(pairs.items()):
        if {'duplicates', 'conflicts_with'} <= kinds:
            emit('INCONSISTENT_RELATIONSHIP_TYPES', 'error',
                 f'{left} / {right}: the pair is declared both duplicates and conflicts_with.', left)
        elif 'conflicts_with' in kinds:
            emit('DECLARED_CONFLICT_REVIEW', 'warning',
                 f'{left} / {right}: review the declared conflict and its resolution; statement contradiction is not established.', left)

    for parent, child_ids in sorted(children.items()):
        emit('DECOMPOSITION_REVIEW', 'warning',
             f'{parent}: review whether children {", ".join(sorted(child_ids))} preserve all parent conditions and outcomes; structural links do not prove complete decomposition.', parent)
        parent_source = by_id[parent]['source']
        for child in sorted(child_ids):
            source = by_id[child]['source']
            if source['start'] < parent_source['start'] or source['end'] > parent_source['end']:
                emit('DECOMPOSITION_SOURCE_REVIEW', 'warning',
                     f'{child}: its source span is outside parent {parent}; review the decomposition evidence.', child)

    for req in requirements:
        rid = req['id']
        verification = req.get('attributes', {}).get('verification')
        if not _verification(verification):
            code = 'MISSING_VERIFICATION' if verification is None else 'INCOMPLETE_VERIFICATION'
            emit(code, 'warning',
                 f'{rid}: verification information is missing or incomplete; review and record a method and expected criteria.', rid)
        functional = any(label == 'functional' or label.startswith('functional.')
                         for label in req['classifications'])
        obligation = req.get('obligation')
        if functional or obligation is not None:
            # Actor, conditions and failure outcome are not universally applicable.
            # Even action/target/outcome omissions are advisory, not inferred faults.
            missing = [key for key in ('action', 'target', 'expected_outcome')
                       if not _text((obligation or {}).get(key))]
            if missing:
                emit('INCOMPLETE_OBLIGATION', 'warning',
                     f'{rid}: obligation lacks {", ".join(missing)}; review applicability and preserve any requested conditions or outcomes.', rid)

    emit('SEMANTIC_REVIEW_REQUIRED', 'warning',
         'Structural provenance and relationship checks do not prove semantic entailment, completeness, absence of contradictions, or successful verification; independent review is required.')
    return result(True)
