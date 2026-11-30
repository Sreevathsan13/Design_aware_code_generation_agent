"""Standalone canonical-to-legacy projection; never integrated into graph state.

Optional attributes.legacy contains one explicitly supplied object per structured
legacy field (actors, entities, responsibilities, technical_challenges, or
quality_requirements). Objects must have exactly the legacy keys. Quality reason
is required and may be null or nonempty text; absent reasons are projected as null. Substantive
responsibility/challenge/quality text must equal the requirement statement.
For constraints/business rules, attributes.legacy.source may explicitly specify
'implied' as an unverified assertion (with a warning). 'explicit' requires
statement equality with the anchored source quote, regardless of hints. Supplied
structured annotations are shape-checked, not semantically verified.

Success means canonical approval and projection compatibility, not legacy semantic
governance approval or downstream acceptance. Unrepresentable information remains
in diagnostics; callers must retain these alongside the nine-field projection.
"""
from copy import deepcopy
from typing import Any

from agent.universal_requirement_governance import govern_universal_requirements

FIELDS = ('functional_reqs', 'actors', 'entities', 'business_rules',
          'responsibilities', 'constraints', 'technical_challenges',
          'quality_requirements', 'uncertainties')
SHAPES = {
    'actors': (('name',), ('capabilities',)),
    'entities': (('name', 'responsibility'), ('attributes', 'behaviors')),
    'responsibilities': (('area', 'responsibility'), ()),
    'technical_challenges': (('area', 'challenge', 'reason'), ()),
    'quality_requirements': (('quality', 'reason'), ()),
}
STATEMENT_FIELDS = {'responsibilities': 'responsibility',
                    'technical_challenges': 'challenge',
                    'quality_requirements': 'quality'}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def adapt_requirements_to_legacy(model: Any, source_text: Any) -> dict:
    """Validate first, then project deterministically without mutating inputs."""
    verdict = govern_universal_requirements(model, source_text)
    diagnostics = deepcopy(verdict['diagnostics'])

    def emit(code, severity, message, rid=None, **metadata):
        diagnostics.append(dict(code=code, severity=severity, message=message,
                                requirement_id=rid, **metadata))

    def result(legacy=None):
        errors = [d['message'] for d in diagnostics if d['severity'] == 'error']
        return {'success': legacy is not None and not errors,
                'legacy_analysis': legacy if not errors else None,
                'errors': errors,
                'warnings': [d['message'] for d in diagnostics if d['severity'] == 'warning'],
                'diagnostics': diagnostics}

    if verdict['approved'] is not True:
        emit('CANONICAL_REJECTED', 'error', 'Canonical governance rejected the artifact; no projection was performed.')
        return result()
    emit('CANONICAL_APPROVED', 'info', 'Canonical governance approved; legacy compatibility is checked separately.')
    legacy = {field: [] for field in FIELDS}
    parents = {c['id']: c.get('parent') for c in model['classification_registry']}

    def root(label):
        while parents[label] is not None:
            label = parents[label]
        return label

    for req in model['requirements']:
        rid, statement = req['id'], req['statement']
        roots = {root(label) for label in req['classifications']}
        destinations = []

        def append(field, value):
            legacy[field].append(deepcopy(value))
            destinations.append({'field': field, 'index': len(legacy[field]) - 1})

        hints = req.get('attributes', {}).get('legacy', {})
        if not isinstance(hints, dict) or hints.keys() - (SHAPES.keys() | {'source'}):
            emit('INVALID_LEGACY_ATTRIBUTES', 'error', f'{rid}: attributes.legacy must contain only supported structured fields or source.', rid)
            hints = {}
        if 'functional' in roots:
            append('functional_reqs', statement)
        for category, field, key in (('constraint', 'constraints', 'constraint'),
                                      ('business_rule', 'business_rules', 'rule')):
            if category not in roots:
                continue
            provenance = hints.get('source')
            if provenance == 'implied':
                emit('UNVERIFIED_IMPLIED_PROVENANCE', 'warning',
                     f'{rid}: {field} source=implied is a supplied, unverified assertion; source support and semantic relevance require review.', rid,
                     field=field)
                append(field, {key: statement, 'source': 'implied'})
            elif (provenance is None or provenance == 'explicit') and statement == req['source']['quote']:
                append(field, {key: statement, 'source': 'explicit'})
            else:
                emit('UNREPRESENTABLE_PROVENANCE', 'error',
                     f'{rid}: {field} cannot assign safe legacy provenance: explicit requires exact anchored quotation equality; an explicit hint is not independent evidence. Only a supplied implied assertion can represent a non-verbatim statement, with a review warning.', rid)

        if 'source' in hints and hints['source'] not in ('explicit', 'implied'):
            emit('INVALID_LEGACY_ATTRIBUTES', 'error', f'{rid}: attributes.legacy.source must be explicit or implied.', rid)
        for field, (strings, lists) in SHAPES.items():
            if field not in hints:
                continue
            value = hints[field]
            valid = (isinstance(value, dict) and set(value) == set(strings + lists)
                     and all((_text(value.get(k)) or (field == 'quality_requirements' and k == 'reason' and value[k] is None)) for k in strings)
                     and all(isinstance(value.get(k), list) and all(_text(v) for v in value[k]) for k in lists))
            content = STATEMENT_FIELDS.get(field)
            if not valid or (content and value[content] != statement):
                emit('INVALID_LEGACY_ATTRIBUTES', 'error', f'{rid}: attributes.legacy.{field} must match the exact legacy shape and preserve statement text where applicable.', rid)
            else:
                append(field, value)
                emit('UNVERIFIED_LEGACY_ANNOTATION', 'warning',
                     f'{rid}: attributes.legacy.{field} is a supplied annotation; its source support and semantic relevance have not been verified, including its relationship to the registered classifications.', rid,
                     field=field)
        if 'quality' in roots and 'quality_requirements' not in hints:
            append('quality_requirements', {'quality': statement, 'reason': None})
            emit('QUALITY_REASON_NOT_SUPPLIED', 'warning', f'{rid}: quality statement preserved with reason=null; no supported justification was supplied or invented.', rid)
        for label in req['classifications']:
            if root(label) not in {'functional', 'constraint', 'business_rule', 'quality'}:
                emit('UNMAPPED_CLASSIFICATION', 'warning', f'{rid}: classification {label} has no automatic legacy destination.', rid, classification=label)
        if 'quality' in roots and req.get('modality') in ('mandatory', 'prohibited'):
            # Require actual statement representation, not diagnostic retention or
            # occurrence in a reason/name. Never fabricate a required quality reason.
            represented = (statement in legacy['functional_reqs'] or any(
                isinstance(item, dict) and item.get(key) == statement
                for field, key in (('business_rules', 'rule'), ('constraints', 'constraint'),
                                   ('responsibilities', 'responsibility'),
                                   ('technical_challenges', 'challenge'),
                                   ('quality_requirements', 'quality'))
                for item in legacy[field]))
            if not represented:
                emit('MANDATORY_QUALITY_UNREPRESENTABLE', 'error',
                     f'{rid}: mandatory/prohibited quality statement {statement!r} has no exact representation in legacy requirement fields. quality_requirements requires quality and an explicit nullable reason; mandatory statement representation failed. Canonical approval does not authorize dropping this obligation. Provide supported canonical annotations or an explicitly classified compatible requirement; no reason or classification was invented.', rid)
        emit('REQUIREMENT_PROJECTION', 'info', f'{rid}: canonical information retained outside the legacy object.', rid,
             destinations=destinations, canonical_requirement=deepcopy(req))
    emit('PROJECTION_LIMITATION', 'warning',
         'Legacy arrays cannot encode IDs, classification hierarchy, relationships, source spans, typed modality, obligations or arbitrary attributes. Retain projection diagnostics. Actors, entities, responsibilities and technical challenges require explicit attributes.legacy objects; uncertainties are not inferred. Text is preserved, but semantic completeness and legacy governance acceptance are not established.')
    if not legacy['functional_reqs']:
        emit('LEGACY_REQUIRES_FUNCTIONAL_REQUIREMENT', 'error',
             'Canonical artifact is approved, but legacy compatibility requires at least one functional requirement; none was invented.')
    return result(legacy)
