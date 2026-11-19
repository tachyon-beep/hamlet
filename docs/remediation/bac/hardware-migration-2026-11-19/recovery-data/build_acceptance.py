"""Generate planned traceability, never infer successful acceptance from a plan."""
import json
from pathlib import Path

ROOT = Path('/workspace/hamlet')
WORK = ROOT / '.superpowers/sdd/2026-11-01-bac-remediation-upgrades'
TASKS = json.loads((WORK / 'tasks.json').read_text())['tasks']
OLD = json.loads((ROOT / 'docs/remediation/bac/acceptance.json').read_text())
PLAN = (ROOT / 'docs/superpowers/plans/2026-11-01-bac-remediation-upgrades.md').read_text()
coverage = {}
for line in PLAN.splitlines():
    if not line.startswith('| '):
        continue
    cells = [c.strip() for c in line.strip('|').split('|')]
    if len(cells) >= 3:
        coverage[cells[0].split(' (')[0]] = cells[2]


def row(identifier, classification, title, task_key, task_field, severity, scope):
    tasks = [t for t in TASKS if task_key in t[task_field]]
    assert tasks or identifier == 'K06', identifier
    return {
        'id': identifier, 'classification': classification, 'title': title,
        'in_scope': True, 'acceptance_scope': scope,
        'tasks': [t['id'] for t in tasks] if tasks else ['FINAL-DOCUMENTATION'],
        'test_nodes': sorted({node for t in tasks for node in t['test_nodes']}),
        'command': [{'task': t['id'], 'command': t['red_green_command']} for t in tasks],
        'expected_assertion': coverage.get(task_key, scope),
        'candidate_sha': None, 'evidence_paths': [],
        'disposition': 'PLANNED; executable current-candidate acceptance owed',
        'remaining_severity': severity,
        'approval_reference': 'BAC-HISTORY-A-2026-11-01' if identifier in {'D01', 'X01', 'BAC-C05', 'BAC-C08', 'BAC-C10', 'K01'} else None,
        'package_evidence': [],
    }


rows = []
for item in OLD['requirements']:
    rows.append(row(item['id'], item['kind'], item['title'], item['id'], 'findings', item['priority'], coverage.get(item['id'], item['title'])))
for item in OLD['contracts']:
    rows.append(row(item['id'], 'adopted design contract', item['id'], item['id'], 'contracts', 'acceptance owed', 'Full adopted contract and joint interfaces; package tests alone do not establish closure'))
for item in OLD['known_roadmap']:
    rows.append(row(item['id'], 'known qualified/deferred scope', item['title'], item['id'], 'known_items', None, item['disposition']))
for item in OLD['unverified_candidates']:
    candidate = row('CANDIDATE-B04-C01', 'API robustness repair plus qualified reachability candidate', item['claim'], 'Candidate C01', 'findings', 'P2 candidate; ordinary production reachability not established', item['limitation'] + ' API robustness repair and explicit reachability disposition remain required.')
    candidate['historical_id'] = item['id']
    candidate['expected_assertion'] = coverage.get('Candidate C01', 'Finite large-priority API updates/sample restore; separate actual authored-learner reachability evidence')
    rows.append(candidate)
assert len(rows) == 51 and len({r['id'] for r in rows}) == 51
ledger = {
    'schema_version': 1, 'baseline_sha': OLD['baseline_sha'],
    'design': OLD['design'], 'approved_plan_sha256': OLD['approved_plan_sha256'],
    'phase': 'implementation and independent verification',
    'completion_bar': OLD['completion_bar'], 'requirements': rows,
    'approved_decisions': OLD['approved_decisions'], 'user_decisions_pending': [],
    'refuted_or_reconciled': OLD['refuted_or_reconciled'],
    'optional_p3': [], 'final_candidate_sha': None, 'final_gates': [], 'fresh_final_reviews': [],
    'note': 'Planned test nodes are traceability targets. Only recorded current-source execution and independent review can close a row. Earlier package observations never substitute for final acceptance.',
}
(WORK / 'acceptance-ledger.next.json').write_text(json.dumps(ledger, indent=2) + '\n')
print('Prepared 51 acceptance rows; all executable acceptance remains open.')
