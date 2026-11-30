"""Deterministic, shared technology contracts; no LLM or runtime inference.

Unqualified positive stack declarations are binding. Explicit preferences,
options and disjunctions remain advisory. Unknown names are not guessed.
Extend ALIASES and SOURCE_SUFFIXES to support additional technologies.
"""
import re

FIELDS = ('languages', 'frameworks', 'databases', 'build_tools', 'test_tools', 'other')
ALIASES = {
    'languages': {
        'Python': ('python',), 'TypeScript': ('typescript',),
        'JavaScript': ('javascript',), 'Java': ('java',),
        'C++': ('c++', 'cpp'), 'C#': ('c#', 'csharp'), 'Go': ('golang',),
        'Rust': ('rust',), 'Ruby': ('ruby',), 'PHP': ('php',),
        'Swift': ('swift',), 'Kotlin': ('kotlin',), 'Scala': ('scala',), 'Dart': ('dart',),
    },
    'frameworks': {
        'Next.js': ('next.js', 'nextjs', 'next js'), 'React': ('react',),
        'Angular': ('angular',), 'Vue': ('vue', 'vue.js'), 'Svelte': ('svelte',),
        'Django': ('django',), 'Flask': ('flask',), 'FastAPI': ('fastapi',),
        'Spring Boot': ('spring boot',), 'Express': ('express', 'express.js'),
        'NestJS': ('nestjs', 'nest.js'), 'Electron': ('electron',),
    },
    'databases': {
        'MySQL': ('mysql',), 'PostgreSQL': ('postgresql', 'postgres'),
        'SQLite': ('sqlite',), 'MongoDB': ('mongodb',), 'Redis': ('redis',), 'H2': ('h2',),
    },
    'build_tools': {'npm': ('npm',), 'Yarn': ('yarn',), 'pnpm': ('pnpm',),
                    'Maven': ('maven',), 'Gradle': ('gradle',), 'Vite': ('vite',)},
    'test_tools': {'pytest': ('pytest',), 'Jest': ('jest',), 'Vitest': ('vitest',),
                   'JUnit': ('junit',), 'Mocha': ('mocha',), 'unittest': ('unittest',)},
    'other': {
        'Node.js': ('node.js', 'nodejs', 'node js'),
        'JWT': ('jwt', 'json web token', 'json web tokens'),
        'REST': ('rest', 'restful', 'rest apis', 'rest api'),
        'GraphQL': ('graphql',), 'RBAC': ('rbac', 'role-based access', 'role based access'),
    },
}
SOURCE_SUFFIXES = {
    'Python': ('.py',), 'TypeScript': ('.ts', '.tsx'), 'JavaScript': ('.js', '.jsx', '.mjs', '.cjs'),
    'Java': ('.java',), 'C++': ('.cpp', '.cc', '.cxx', '.hpp', '.h'),
    'C#': ('.cs',), 'Go': ('.go',), 'Rust': ('.rs',), 'Ruby': ('.rb',),
    'PHP': ('.php',), 'Swift': ('.swift',), 'Kotlin': ('.kt', '.kts'),
    'Scala': ('.scala',), 'Dart': ('.dart',),
}


def matches(text, aliases):
    return list(re.finditer(r'(?<![\w])(?:' + '|'.join(re.escape(a) for a in sorted(aliases, key=len, reverse=True)) + r')(?![\w])', text, re.I))


def detect_constraints(text, *, additional_databases=None, scope_persistence_clauses=False):
    """Return required/prohibited/advisory names per category.

    Scope is a sentence or semicolon/newline clause. Commas and 'but' reset
    local qualifiers. Natural-language ambiguity is exposed, not resolved by
    inventing a stack. This is a bounded lexical policy, not an NLP proof.
    """
    result = {kind: {field: [] for field in FIELDS} for kind in ('required', 'prohibited', 'advisory')}
    if not isinstance(text, str):
        return result
    catalog = {**ALIASES, 'databases': {**ALIASES['databases'], **(additional_databases or {})}}
    for clause in re.split(r'[;\n]|[.!?](?=\s|$)', text):
        for field, names in catalog.items():
            for name, aliases in names.items():
                for match in matches(clause, aliases):
                    prefix = clause[:match.start()]
                    scope = re.split(r'\bbut\b', prefix, flags=re.I)[-1]
                    if scope_persistence_clauses and re.search(r'\b(?:such as|for example)\b', scope, re.I):
                        # A separate affirmative predicate ends an earlier example
                        # list. Opt-in for E2; E1's default extraction is unchanged.
                        independent = re.search(r'\band\s+(?:ensures?|provides?)\b(?=[^;.!?]*\b(?:persistence|storage)\b)', scope, re.I)
                        if independent:
                            preceding = scope[:independent.start()]
                            if not re.search(r'\b(?:may|might|could|optional\w*|prefer\w*|not|never|without|no)\b', preceding, re.I):
                                scope = scope[independent.end():]
                    local = scope.split(',')[-1]
                    # Qualifiers carry through a comma-separated list until a
                    # new imperative or stack label explicitly resets them.
                    if not re.search(r'\b(?:use|require|must|frontend|backend|database|authentication)\b|:', local, re.I):
                        local = scope
                    suffix = clause[match.end():]
                    negative = r'\b(?:not|never|without|avoid|exclude|prohibit\w*|no|instead of|rather than)\b'
                    optional = r'\b(?:may|might|could|optional\w*|prefer\w*|consider\w*|recommend\w*|e\.g|such as)\b'
                    kind = 'required'
                    if (re.search(r'\b(?:not (?:required|mandatory|necessary)|no need)\b', local, re.I)
                            or re.match(r'\s+(?:(?:is|are)\s+)?(?:optional|preferred|not required|not mandatory)\b', suffix, re.I)):
                        kind = 'advisory'
                    elif (re.search(negative, local, re.I)
                          or re.match(r'\s+(?:(?:is|are)\s+)?(?:prohibited|forbidden|not allowed)\b', suffix, re.I)):
                        kind = 'prohibited'
                    elif re.search(optional, local, re.I) or re.search(r'\b(?:or|either)\b', clause, re.I):
                        kind = 'advisory'
                    if name not in result[kind][field]:
                        result[kind][field].append(name)
    return result


def canonical_values(values, field):
    """Canonicalize whole metadata values; avoid substring matches (Java/JS)."""
    result = set()
    for value in values if isinstance(values, list) else []:
        if not isinstance(value, str):
            continue
        unversioned = re.sub(r'(?:\s+|@)v?\d[\w.+-]*(?:\s+(?:lts|stable))?$', '', value, flags=re.I)
        key = re.sub(r'[\s._-]+', '', unversioned.casefold())
        for name, aliases in ALIASES[field].items():
            if key in {re.sub(r'[\s._-]+', '', a.casefold()) for a in (*aliases, name)}:
                result.add(name)
    return result



def technology_constraint_instructions(requirement):
    """Render detected input constraints in the Analyzer's canonical list schema.

    This is prompt guidance only. Never use it to fill or repair LLM output:
    every returned constraint must still pass schema validation and governance.
    Modality stays in the text; source records provenance, not obligation.
    """
    detected = detect_constraints(requirement)
    templates = {
        'required': 'Must use {name}.',
        'prohibited': 'Must not use {name}.',
        'advisory': 'May use {name} (optional).',
    }
    return [
        {'constraint': templates[kind].format(name=name), 'source': 'explicit'}
        for kind in templates
        for names in detected[kind].values()
        for name in names
    ]


def analysis_constraint_errors(requirement, analysis):
    expected = detect_constraints(requirement)
    constraints = analysis.get('constraints', [])
    # A malformed representation is a schema defect, not evidence that the
    # model omitted every technology. Do not coerce nested objects to lists.
    if not isinstance(constraints, list):
        return ['analysis.constraints must be a list of {constraint, source} objects; nested categories are unsupported.']
    malformed = []
    for index, item in enumerate(constraints):
        if (not isinstance(item, dict)
                or not isinstance(item.get('constraint'), str)
                or not item['constraint'].strip()
                or item.get('source') not in ('explicit', 'implied')):
            malformed.append(f'analysis.constraints[{index}] must contain non-empty constraint text and source explicit or implied.')
    if malformed:
        return malformed
    explicit = '\n'.join(item.get('constraint', '') for item in constraints
                         if isinstance(item, dict) and item.get('source') == 'explicit'
                         and isinstance(item.get('constraint'), str)) if isinstance(constraints, list) else ''
    actual = detect_constraints(explicit)
    errors = []
    for kind in ('required', 'prohibited'):
        opposite = 'prohibited' if kind == 'required' else 'required'
        for field, names in expected[kind].items():
            for name in names:
                if name not in actual[kind][field]:
                    errors.append(f'Explicit {kind} technology constraint missing from analysis: {name}.')
                if name in actual[opposite][field]:
                    errors.append(f'Analysis contradicts {kind} technology constraint: {name}.')
    for field, names in expected['advisory'].items():
        for name in names:
            # Advisory mentions do not create mandatory implementation choices.
            # Reject an explicit analysis that changes only an advisory mention
            # into a requirement or a prohibition.
            if name in expected['required'][field] or name in expected['prohibited'][field]:
                continue
            if name in actual['required'][field] or name in actual['prohibited'][field]:
                errors.append(f'Analysis changes advisory technology into a binding constraint: {name}.')
    return errors


def project_artifact_contract(requirement):
    """Required tooling artifacts, without selecting an unspecified framework."""
    detected = detect_constraints(requirement)['required']
    required = {name for names in detected.values() for name in names}
    files = []
    if required & {'Node.js', 'Next.js', 'npm', 'Yarn', 'pnpm'}:
        files.append(['package.json'])
    if 'TypeScript' in required:
        files.append(['tsconfig.json'])
    if 'Maven' in required:
        files.append(['pom.xml'])
    if 'Gradle' in required:
        files.append(['build.gradle', 'build.gradle.kts'])
    tests_required = bool(re.search(r'\b(?:automated tests?|unit tests?|integration tests?|test suite|pytest|jest|vitest|junit|mocha)\b', requirement, re.I))
    return {'mandatory_file_alternatives': files,
            'build_command_required': bool(required & {'Next.js', 'TypeScript', 'Maven', 'Gradle'}),
            'test_command_required': tests_required}


def design_constraint_errors(requirement, design):
    expected = detect_constraints(requirement)
    technology = design.get('technology', {})
    technology = technology if isinstance(technology, dict) else {}
    errors = []
    actual = {field: canonical_values(technology.get(field), field) for field in FIELDS}
    for field in FIELDS:
        for name in expected['required'][field]:
            if name not in actual[field]:
                errors.append(f'Mandatory technology missing from technology.{field}: {name}.')
        for name in expected['prohibited'][field]:
            if name in actual[field]:
                errors.append(f'Prohibited technology selected: {name}.')
    files = design.get('files', [])
    paths = [item.get('path', '').lower() for item in files if isinstance(item, dict) and isinstance(item.get('path'), str)] if isinstance(files, list) else []
    # Tests and declaration files cannot substitute for application code.
    sources = [p for p in paths if not re.search(r'(^|/)(tests?|__tests__|specs?)/|(^|/)test_|\.(test|spec)\.|\.d\.ts$', p)]
    for name in expected['required']['languages']:
        suffixes = SOURCE_SUFFIXES.get(name)
        if suffixes and not any(p.endswith(suffixes) for p in sources):
            errors.append(f'Mandatory {name} stack has no application source files.')
    required = {name for names in expected['required'].values() for name in names}
    contract = project_artifact_contract(requirement)
    for alternatives in contract['mandatory_file_alternatives']:
        if not any(p == name or p.endswith('/' + name) for p in paths for name in alternatives):
            errors.append('Mandatory build/package file missing: ' + ' or '.join(alternatives) + '.')
    for section in ('build', 'test'):
        command = design.get(section, {})
        if contract[section + '_command_required'] and (not isinstance(command, dict) or not isinstance(command.get('command'), str) or not command['command'].strip()):
            errors.append(f'Mandatory {section} command missing for the required stack or explicit test obligation.')
    if 'Node.js' in required and not any(p.endswith(('.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx')) for p in sources):
        errors.append('Mandatory Node.js stack has no JavaScript or TypeScript application source files.')
    if 'Next.js' in required:
        if not any(re.search(r'(^|/)(app/(?:.*/)?(?:page|route)|pages/(?:.*/)?[^/]+)\.(?:tsx?|jsx?)$', p) for p in sources):
            errors.append('Mandatory Next.js stack has no App Router or Pages Router entry file.')
    return errors
