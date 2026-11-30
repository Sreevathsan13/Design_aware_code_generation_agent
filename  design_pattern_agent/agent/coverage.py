"""Auditable lexical coverage checks, independent of architecture style/layout.

These checks catch missing declared responsibilities, not semantic correctness.
Evidence must occur in substantive ownership/file-purpose fields, not merely in
copied requirements, validation metadata or design notes. Extend vocabulary for
additional paraphrases; uncertain matches are reported as missing for review.
"""
import re
from agent.technology_constraints import detect_constraints, SOURCE_SUFFIXES


def detect_e2_constraints(text):
    """E2 catalog extension; default E1 technology detection is unchanged."""
    return detect_constraints(text, additional_databases={'Neo4j': ('neo4j',)}, scope_persistence_clauses=True)


def database_ownership_errors(databases, architecture):
    """Require technology declaration and linked substantive storage ownership."""
    errors = []
    for database in databases:
        declared = any(isinstance(item, dict) and item.get('persistence_required') is True
                       and database in detect_e2_constraints(item.get('technology', ''))['required']['databases']
                       for item in as_list(architecture.get('data_management')))
        owned = any(
            re.search(r'\b(?:store|stores|stored|storing|persist|persists|persisted|persisting|persistence|storage|save|saves|saved|saving)\b', clause, re.I)
            and database in detect_e2_constraints(clause)['required']['databases']
            and not re.search(r'\b(?:not|never|without|no)\b', clause, re.I)
            for item in as_list(architecture.get('components')) if isinstance(item, dict)
            for clause in re.split(r'[;\n]|[.!?](?=\s|$)', str(item.get('responsibility', ''))))
        if not declared or not owned:
            errors.append(f'Missing persistence coverage and component ownership for mandatory database: {database}. '
                          'Declare persistence_required=true with the database in data_management.technology and assign a component responsibility explicitly storing/persisting data using that database; technology decisions alone are insufficient.')
    return errors

STOP = set('a an the and or to of for from in on at by with into as is are be must should can may shall will software system application project implement implementation requirement required explicit implied support provide include ensure handle allow build develop using use functionality functional responsibility responsibilities component components service layer module engine logic generic data processing business'.split())
GROUPS = {
    'manage': 'manage manages managing management crud',
    'create': 'create creates creating creation add adds adding addition book books booking schedule schedules scheduling reserve reserves reservation',
    'cancel': 'cancel cancels cancelling canceling cancellation revoke revokes',
    'update': 'update updates updating edit edits editing modify modifies modification change changes changing',
    'delete': 'delete deletes deleting remove removes removing removal deletion',
    'read': 'read reads view views viewing list lists listing retrieve retrieves search searches searching',
    'borrow': 'borrow borrows borrowing borrowed',
    'authenticate': 'authenticate authenticates authentication login signin identity',
    'authorize': 'authorize authorizes authorization permission permissions rbac role roles',
    'persist': 'persist persists persistence store stores storing storage save saves saving database databases repository repositories',
    'concurrent': 'concurrent concurrency simultaneous simultaneously atomic atomicity race races',
    'prevent': 'prevent prevents prevention reject rejects avoid avoids prohibit prohibits disallow disallows',
}
SYNONYMS = {word: canonical for canonical, words in GROUPS.items() for word in words.split()}
ACTIONS = {'manage', 'create', 'cancel', 'update', 'delete', 'read', 'authenticate', 'authorize', 'persist', 'prevent', 'borrow'}


def tokens(text):
    # A noun naming the target of an action nominalization is not a booking verb.
    # This complements explicit verb-object disambiguation below.
    text = re.sub(r'\bbook(?=\s+(?:addition|removal|search|borrowing)\b)',
                  'bookitems', str(text), flags=re.I)
    # Disambiguate the plural object in explicit add/remove/search/borrow phrases.
    # Keep booking verbs elsewhere unchanged (e.g. books appointments).
    text = re.sub(r'\b(add(?:s|ing)?|remov(?:e|es|ing)|borrow(?:s|ing|ed)?|search(?:es|ing)?(?:\s+for)?)\s+(?:(?:available|the|some|new)\s+)*books\b',
                  lambda match: re.sub(r'books$', 'bookitems', match[0], flags=re.I),
                  str(text), flags=re.I)
    text = re.sub(r'\b(?:do|must|shall)\s+not\s+(?:allow|permit)\b', 'prevent', str(text), flags=re.I)
    result = set()
    for word in re.findall(r'[a-z0-9]+', str(text).casefold()):
        if word in STOP or len(word) < 3:
            continue
        word = SYNONYMS.get(word, word)
        if word not in SYNONYMS.values() and word.endswith('s') and not word.endswith('ss'):
            word = word[:-1]
        result.add(SYNONYMS.get(word, word))
    return result


def as_list(value):
    return value if isinstance(value, list) else []


def strings(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return ' '.join(strings(item) for item in value)
    if isinstance(value, dict):
        return ' '.join(strings(item) for key, item in value.items()
                        if key not in {'validation', 'source', 'requirement_basis'})
    return ''


def covers(obligation, evidence):
    needed, actual = tokens(obligation), tokens(evidence)
    if not needed:
        return False
    if {'create', 'update', 'delete'} <= actual:
        actual.add('manage')
    actions = needed & ACTIONS
    subjects = needed - ACTIONS - {'concurrent'}
    # Every explicit operation must survive. A domain subject must survive too;
    # action words alone cannot ground an otherwise generic component.
    return (actions <= actual and bool((subjects or needed) & actual))


def obligations(requirement, analysis):
    """Extract accepted responsibilities plus explicit original-input clauses.

    Accepted analysis contributes functional requirements and explicit business
    rules. Original clauses independently retain identifiable operations and
    concurrency invariants even when upstream extraction omitted them.
    """
    result = []
    if isinstance(analysis, dict):
        result.extend(value for value in as_list(analysis.get('functional_reqs')) if isinstance(value, str))
        result.extend(item['rule'] for item in as_list(analysis.get('business_rules'))
                      if isinstance(item, dict) and item.get('source') == 'explicit' and isinstance(item.get('rule'), str))
    explicit_constraints = [item['constraint'] for item in as_list(analysis.get('constraints'))
                            if isinstance(item, dict) and item.get('source') == 'explicit'
                            and isinstance(item.get('constraint'), str)] if isinstance(analysis, dict) else []
    texts = [requirement if isinstance(requirement, str) else '', *explicit_constraints]
    for clause in re.split(r'[;\n]|[.!?](?=\s|$)', '\n'.join(texts)):
        clause = clause.strip(' -*\t')
        if re.match(r'^(?:build|develop)\b', clause, re.I) and tokens(clause) & ACTIONS == {'manage'}:
            continue  # A product title is not an additional operation.
        if clause and (tokens(clause) & ACTIONS or is_concurrency(clause) or is_security(clause)):
            # Optional suggestions and prohibitions do not introduce new
            # positive functional responsibilities.
            if not re.search(r'\b(?:may|optional|prefer|do not use|must not use|never use|no authentication|without authentication)\b', clause, re.I):
                result.append(clause)
    # Preserve substantive wording and modality. Only presentation differences
    # (case, whitespace and terminal sentence punctuation) identify duplicates.
    unique = {}
    for unit in result:
        key = re.sub(r"\s+", " ", unit.strip()).rstrip(".!?").strip().casefold()
        unique.setdefault(key, unit)
    return list(unique.values())


def is_security(text):
    return bool(re.search(r'\b(?:authentica\w*|authoriz\w*|login|access[- ]control|role[- ]based|encrypt\w*|tls|https|password\w*|credential\w*)\b', text, re.I))


def is_concurrency(text):
    return bool(re.search(r'\b(?:concurren\w*|simultaneous\w*|race conditions?|atomic\w*|double[- ](?:booking|reservation|allocation|spend)|duplicate|overbook\w*|uniqueness)\b', text, re.I))


def coverage_records(units, witnesses):
    records, errors = [], []
    for unit in units:
        owners = [name for name, text in witnesses if covers(unit, text)]
        if not owners:
            subjects = tokens(unit) - ACTIONS - {'concurrent'}
            relevant = [(name, text) for name, text in witnesses if subjects & tokens(text)]
            # A compound requirement may have several legitimate owners.
            if relevant and covers(unit, ' '.join(text for _, text in relevant)):
                owners = [name for name, _ in relevant]
        records.append({'requirement': unit, 'covered_by': owners})
        if not owners:
            errors.append(f'Uncovered responsibility: {unit}')
    return records, errors


def numerical_rule_covers(obligation, responsibility):
    """Return None for non-numerical bounds; otherwise require one explicit owner.

    Only substantive responsibility text is evidence. Numbers elsewhere, IDs and
    joined responsibilities cannot supply a missing bound or simultaneous scope.
    """
    numbers = {word: str(i) for i, word in enumerate(
        ('zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve'))}
    def quantities(text):
        return {numbers.get(w, w) for w in re.findall(r'\b(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b', text.casefold())}
    bound = r'\b(?:cannot|must not|shall not|do not|no more than|at most|maximum|limit(?:ed)? to)\b'
    temporal = r'\b(?:at once|simultaneous\w*|concurrent\w*)\b'
    expected = quantities(obligation)
    if not expected or not re.search(bound, obligation, re.I):
        return None
    # Bounded equivalent: "an entity cannot have more than N objects ..."
    # versus "no entity has more than N objects ...". Match the actual bound
    # phrase, entity, resource and grouping together, not scattered number tokens.
    source_limit = re.search(r'\b(?:a |an |the )?([\w-]+)\s+(?:cannot|must not|shall not)\s+(?:have|hold)\s+more than\s+(\d+|\w+)\s+(.+)', obligation, re.I)
    negative_limit = re.search(r'\bno\s+([\w-]+)\s+(?:has|have|holds?)\s+more than\s+(\d+|\w+)\s+(.+)', responsibility, re.I) if isinstance(responsibility, str) else None
    if negative_limit:
        if not source_limit or re.search(r'\b(?:not|never|may|might|could|optional)\b', responsibility[:negative_limit.start()], re.I):
            return False
        def governed(value):
            # "scheduled for" versus "in" does not change appointment cardinality.
            return tokens(re.sub(r'\bscheduled\b', '', value, flags=re.I))
        return (tokens(source_limit[1]) == tokens(negative_limit[1])
                and quantities(source_limit[2]) == quantities(negative_limit[2])
                and bool(quantities(source_limit[2]))
                and governed(source_limit[3]) == governed(negative_limit[3])
                and covers(obligation, responsibility))
    return (isinstance(responsibility, str) and covers(obligation, responsibility)
            and expected <= quantities(responsibility)
            and bool(re.search(bound, responsibility, re.I))
            and (not re.search(temporal, obligation, re.I) or bool(re.search(temporal, responsibility, re.I))))


def _storage_only_responsibility(text):
    """Conservative role distinction: every declared clause is storage/retrieval.

    Explicit search/borrow clauses remain eligible even on a persistence component;
    component names and IDs are not evidence of user-facing responsibility.
    """
    clauses = [c.strip() for c in re.split(r'[;\n]', text) if c.strip()]
    return bool(clauses) and all(re.match(
        r'^(?:store|stores|stored|storing|persist|persists|persisted|persisting|save|saves|saved|saving|retrieve|retrieves|retrieving|record|records|recording|log|logs|logging|archive|archives|archiving|storage|data storage)\b',
        clause, re.I) for clause in clauses)


def temporal_eligibility_covers(obligation, responsibility):
    """Bounded relative-time ownership check, used only by E2.

    Recognize numeric inclusive bounds before/after an explicit reference event.
    Match one substantive clause, including the source actor and action target;
    neither storage records nor combined metadata can supply missing eligibility.
    Unsupported paraphrases remain missing for review, not semantic approval.
    """
    pattern = (r'\b(at least|no less than|at most|no more than)\s+'
               r'(\d+)\s*[- ]\s*(seconds?|minutes?|hours?|days?|weeks?)\s+'
               r'(before|after)\s+(.+)')
    expected = re.search(pattern, obligation, re.I)
    if not expected:
        return None

    def event(text):
        text = re.sub(r'\b(?:begins?|commences?)\b', 'start', text, flags=re.I)
        return tokens(text) - {'their', 'its', 'time'}

    def bound(match):
        return ('minimum' if match[1].casefold() in {'at least', 'no less than'} else 'maximum',
                int(match[2]), match[3].casefold().rstrip('s'), match[4].casefold())

    # Preserve actor/target terms in the action prefix, including explicit roles.
    prefix = tokens(obligation[:expected.start()]) - {'their', 'its', 'only'}
    reference = event(expected[5])
    for clause in re.split(r'[;\n]|[.!?](?=\s|$)', str(responsibility)):
        actual = re.search(pattern, clause, re.I)
        if not actual or _storage_only_responsibility(clause.strip()):
            continue
        action = clause[:actual.start()]
        # "no less/more than" belongs to the bound, not action negation.
        if (tokens(action) & {'persist', 'record', 'log', 'archive'}
                or re.search(r'\b(?:no|not|never|without|may|might|could)\b', action, re.I)):
            continue
        if (prefix <= tokens(action) and prefix & ACTIONS
                and bound(expected) == bound(actual)
                and reference == event(actual[5]) - (prefix - ACTIONS)):
            return True
    return False


def architecture_coverage(requirement, analysis, architecture):
    components = as_list(architecture.get('components'))
    witnesses = [(str(item.get('name', index)), ' '.join(str(item.get(key, '')) for key in ('name', 'responsibility')))
                 for index, item in enumerate(components) if isinstance(item, dict)] if isinstance(components, list) else []
    units = obligations(requirement, analysis)
    records, errors = coverage_records(units, witnesses)
    for record in records:
        unit = record['requirement']
        if re.search(r'\b(?:search\w*|borrow\w*|cancel\w*|revok\w*)\b', unit, re.I):
            eligible = [(item.get('name', ''), item.get('responsibility', '')) for item in components
                        if isinstance(item, dict) and isinstance(item.get('responsibility'), str)
                        and not _storage_only_responsibility(item['responsibility'])]
            reviewed, _ = coverage_records([unit], eligible)
            record['covered_by'] = reviewed[0]['covered_by']
            error = 'Uncovered responsibility: ' + unit
            errors = [message for message in errors if message != error]
            if not record['covered_by']:
                errors.append(error)
    for record in records:
        unit = record['requirement']
        if temporal_eligibility_covers(unit, '') is None:
            continue
        record['covered_by'] = [item.get('name', '') for item in components
                                if isinstance(item, dict) and temporal_eligibility_covers(
                                    unit, item.get('responsibility', ''))]
        error = 'Uncovered responsibility: ' + unit
        errors = [message for message in errors if message != error]
        if not record['covered_by']:
            errors.append(error)
    for record in records:
        unit = record['requirement']
        if numerical_rule_covers(unit, '') is None:
            continue
        owners = [item.get('name', '') for item in components
                  if isinstance(item, dict) and numerical_rule_covers(unit, item.get('responsibility', ''))
                  and temporal_eligibility_covers(unit, item.get('responsibility', '')) is not False]
        record['covered_by'] = owners
        # Keep traceability consistent with the strict numerical ownership gate.
        error = 'Uncovered responsibility: ' + unit
        errors = [message for message in errors if message != error]
        if not owners:
            errors.append(error)
    required = detect_constraints(requirement)['required']
    security = architecture.get('security', [])
    security_text = strings(security)
    for name in required['other']:
        if name in {'JWT', 'RBAC'}:
            present = name in detect_constraints(security_text)['required']['other']
            owner_terms = {'authenticate', 'jwt', 'token'} if name == 'JWT' else {'authorize', 'access'}
            owners = [owner for owner, text in witnesses if tokens(text) & owner_terms]
            if not present or not owners:
                errors.append(f'Missing explicit security coverage and component ownership: {name}.')
            records.append({'requirement': name, 'section': 'security', 'covered_by': owners if present else []})
    # Named databases require a declared persistence concern, not a passing
    # mention in quality notes. No database is inferred for unspecified stacks.
    errors.extend(database_ownership_errors(detect_e2_constraints(requirement)['required']['databases'], architecture))
    for unit in units:
        if is_security(unit) or tokens(unit) & {'authenticate', 'authorize'}:
            if not any(covers(unit, strings(item)) for item in as_list(security) if isinstance(item, dict)):
                errors.append(f'Missing explicit security responsibility: {unit}')
        if 'persist' in tokens(unit):
            databases = detect_e2_constraints(unit)['required']['databases']
            # Named-technology persistence is already checked using both structured
            # technology declarations and explicit component ownership. Metadata
            # need not repeat storage verbs. Generic persistence keeps its old gate.
            verified_database_ownership = bool(databases) and not database_ownership_errors(databases, architecture)
            if not verified_database_ownership and not any(item.get('persistence_required') is True and covers(unit, strings(item))
                       for item in as_list(architecture.get('data_management')) if isinstance(item, dict)):
                errors.append(f'Missing explicit persistence responsibility: {unit}')
    concurrency = [unit for unit in units if is_concurrency(unit)]
    declared = as_list(architecture.get('consistency_and_concurrency'))
    for unit in concurrency:
        # Ownership alone is insufficient: the consistency property must also
        # be stated in the dedicated architectural concern section.
        if not any(covers(unit, strings(item)) for item in declared if isinstance(item, dict)):
            errors.append(f'Missing explicit concurrency invariant: {unit}')
    return records, errors


def project_coverage(requirement, analysis, architecture, design):
    files = design.get('files', [])
    suffixes = tuple({suffix for values in SOURCE_SUFFIXES.values() for suffix in values} | {'.sql', '.vue', '.svelte', '.html'})
    witnesses = [(item.get('path', ''), item.get('purpose', '')) for item in as_list(files)
                 if isinstance(item, dict) and isinstance(item.get('path'), str) and isinstance(item.get('purpose'), str)
                 and item['path'].lower().endswith(suffixes)
                 and not re.search(r'(^|/)(tests?|__tests__|specs?)/|(^|/)test_|\.(test|spec)\.|\.d\.ts$', item['path'], re.I)]
    records, errors = coverage_records(obligations(requirement, analysis), witnesses)
    # Map accepted responsibilities to file purposes; architecture names alone
    # do not prove that the physical plan implements the responsibility.
    for component in as_list(architecture.get('components')) if isinstance(architecture, dict) else []:
        if isinstance(component, dict) and isinstance(component.get('responsibility'), str) and component['responsibility'].strip():
            responsibility = component['responsibility']
            # A conceptual component may legitimately span multiple files.
            owners = [path for path, purpose in witnesses if tokens(purpose) & tokens(responsibility)]
            covered = covers(responsibility, ' '.join(purpose for _, purpose in witnesses))
            records.append({'requirement': responsibility, 'covered_by': owners if covered else []})
            if not covered:
                errors.append('Architecture-to-file mapping missing: ' + responsibility)
    return records, errors
