// P3 only. Read the sealed local verdict for the exact round accepted by the
// preset. No fixture labels or reference answers are inputs to this projection.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createHash } from 'node:crypto'

function snapshot(run, round, contract) {
  const dir = join(run, 'verify-' + round)
  const bytes = readFileSync(join(dir, 'result.json'))
  const seal = JSON.parse(readFileSync(join(dir, 'complete.json')))
  const r = JSON.parse(bytes)
  if (!seal.evidence_complete || seal.files_sha256['result.json'] !== createHash('sha256').update(bytes).digest('hex')
      || r.round !== round || r.contract_hash !== contract || r.source_hash !== seal.binding.source_hash
      || r.backend !== 'ssh' || r.cache_hit) throw Error('Unbound P3 evidence')
  const metrics = r.verdicts.find(v => v.level === 'L2')?.metrics
  return { source: r.source_hash, cases: metrics?.correctness?.cases ?? [], metrics }
}

export function details(body) {
  const {round, contract_hash, source_hash, host_task} = body
  const get = n => snapshot(host_task.run_dir, n, contract_hash)
  const current = get(round)
  if (current.source !== source_hash) throw Error('Wrong P3 candidate')
  const prior = round > 1 ? get(round-1).cases : []
  const before = new Map(prior.map(c => [c.case_id, c.verdict]))
  const changes = {}
  const groups = {}
  for (const c of current.cases) {
    const change = (before.get(c.case_id) ?? 'new')+'->'+c.verdict
    changes[change] = (changes[change] ?? 0) + 1
    const group = c.layout + '/' + c.verdict
    groups[group] = (groups[group] ?? 0) + 1
  }
  const basic = m => [m?.first_bad_index, m?.bad_elements, m?.compared_elements, m?.max_error]
  const failed = current.cases.filter(c => c.verdict === 'failed')
  const controls = current.cases.filter(c => c.verdict === 'passed')
  controls.sort((a,b) => Number(failed.some(c=>c.shape_key===b.shape_key)) -
                         Number(failed.some(c=>c.shape_key===a.shape_key)))
  return JSON.stringify({primary: basic(current.metrics), groups, changes,
    columns:['case','previous','first_bad','bad','elements','max_abs'],
    failed: failed.slice(0,10).map(c=>[c.case_id,before.get(c.case_id),...basic(c.metrics)]),
    passed: controls.slice(0,5).map(c=>c.case_id)})
}
