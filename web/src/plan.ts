import type { Side } from './types'
import { alongIteration, type SequencePoint } from './ObjectiveChart'

export type SetupKind = 'rl' | 'anneal' | 'static'

export type Setup = {
  id: string
  kind: SetupKind
  saIterations: number
  perturbation: number
  patience: number
}

export type Plan = {
  turns: number[]
  attack: Setup[]
  defence: Setup[]
}

export type AlgoPayload = {
  agent: string
  sa_iterations: number
  perturbation: number
  patience: number
}

let setupSeq = 1

export function createSetup(kind: SetupKind = 'rl'): Setup {
  setupSeq += 1
  return {
    id: `setup-${setupSeq}`,
    kind,
    saIterations: 1000,
    perturbation: 0.5,
    patience: 1000,
  }
}

export function defaultPlan(): Plan {
  return {
    turns: [8],
    attack: [createSetup('rl')],
    defence: [createSetup('rl')],
  }
}

export function plannedTurns(plan: Plan) {
  return [...new Set(plan.turns)]
}

export function experimentCount(plan: Plan) {
  return plannedTurns(plan).length * plan.attack.length * plan.defence.length
}

export function agentName(role: 'attack' | 'defend', kind: SetupKind) {
  if (kind === 'static') return 'static'
  return kind === 'rl' ? `rl_${role}` : `anneal_${role}`
}

export function toAlgo(role: 'attack' | 'defend', setup: Setup): AlgoPayload {
  return {
    agent: agentName(role, setup.kind),
    sa_iterations: setup.saIterations,
    perturbation: setup.perturbation,
    patience: setup.patience,
  }
}

export function setupLabel(setup: Setup) {
  if (setup.kind === 'rl') return 'RL'
  if (setup.kind === 'static') return 'Static'
  const patience = setup.patience === setup.saIterations ? '' : `, patience ${setup.patience}`
  return `Anneal ${setup.saIterations} steps, ${setup.perturbation} m${patience}`
}

export function configKey(role: 'attack' | 'defend', config: AlgoPayload, turns: number) {
  if (config.agent.startsWith('anneal')) {
    return `${role}|${config.agent}|sa=${config.sa_iterations}|p=${config.perturbation}|pat=${config.patience}|turns=${turns}`
  }
  return `${role}|${config.agent}|turns=${turns}`
}

export function configLabel(config: AlgoPayload, turns: number) {
  const name = config.agent.startsWith('rl')
    ? 'RL'
    : config.agent === 'static'
      ? 'Static'
      : `Anneal ${config.sa_iterations} steps, ${config.perturbation} m${
          config.patience === config.sa_iterations ? '' : `, patience ${config.patience}`
        }`
  return `${name} · ${turns} adversarial ${turns === 1 ? 'iteration' : 'iterations'}`
}

export function pointsFromSeries(values: number[], attacking: Side): SequencePoint[] {
  return values.map((xt, index) => {
    const actor = index === 0 ? null : index % 2 === 1 ? 'home' : 'away'
    const kind = actor == null ? 'start' : actor === attacking ? 'attack' : 'defend'
    return {
      x: index === 0 ? 0 : alongIteration(index - 1),
      iteration: index === 0 ? 0 : Math.ceil(index / 2),
      kind,
      xt,
    }
  })
}

export function rankSide(
  rows: { key: string; label: string; finalXt: number }[],
  side: 'attack' | 'defence',
) {
  const groups = new Map<string, { label: string; finals: number[] }>()
  for (const row of rows) {
    const group = groups.get(row.key) ?? { label: row.label, finals: [] }
    group.finals.push(row.finalXt)
    groups.set(row.key, group)
  }
  const ranked = [...groups.entries()].map(([key, group]) => ({
    key,
    label: group.label,
    mean: group.finals.reduce((sum, value) => sum + value, 0) / group.finals.length,
    opponents: group.finals.length,
  }))
  ranked.sort((a, b) => (side === 'attack' ? b.mean - a.mean : a.mean - b.mean))
  return ranked[0] ?? null
}
