import type { Side } from './types'
import { alongIteration, type SequencePoint } from './ObjectiveChart'

export type SetupKind = 'rl' | 'anneal' | 'static'

export type Setup = {
  id: string
  kind: SetupKind
  saIterations: number[]
  perturbations: number[]
  patiences: number[]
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
    saIterations: [1000],
    perturbations: [0.5],
    patiences: [1000],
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

export function normalizeSetup(setup: Setup): Setup {
  const legacy = setup as Setup & {
    saIterations?: number | number[]
    perturbation?: number
    patience?: number
  }
  const steps = Array.isArray(setup.saIterations)
    ? setup.saIterations
    : [typeof legacy.saIterations === 'number' ? legacy.saIterations : 1000]
  return {
    ...setup,
    saIterations: steps.length > 0 ? steps : [1000],
    perturbations: Array.isArray(setup.perturbations) ? setup.perturbations : [legacy.perturbation ?? 0.5],
    patiences: Array.isArray(setup.patiences) ? setup.patiences : [legacy.patience ?? 1000],
  }
}

export function experimentCount(plan: Plan) {
  return expandPlan(plan).length
}

export function agentName(role: 'attack' | 'defend', kind: SetupKind) {
  if (kind === 'static') return 'static'
  return kind === 'rl' ? `rl_${role}` : `anneal_${role}`
}

export function expandSetup(role: 'attack' | 'defend', setup: Setup): AlgoPayload[] {
  const current = normalizeSetup(setup)
  const agent = agentName(role, current.kind)
  const steps = current.saIterations.length > 0 ? current.saIterations : [1000]
  if (current.kind !== 'anneal') {
    return [{ agent, sa_iterations: steps[0], perturbation: 0.5, patience: steps[0] }]
  }
  const perturbations = current.perturbations.length > 0 ? current.perturbations : [0.5]
  const patiences = current.patiences.length > 0 ? current.patiences : [steps[0]]
  return steps.flatMap((saIterations) =>
    perturbations.flatMap((perturbation) =>
      patiences.map((patience) => ({
        agent,
        sa_iterations: saIterations,
        perturbation,
        patience,
      })),
    ),
  )
}

export type ExperimentChoice = {
  id: string
  attack: AlgoPayload
  defence: AlgoPayload
  iterations: number
}

export function expandPlan(plan: Plan): ExperimentChoice[] {
  return plannedTurns(plan).flatMap((iterations) =>
    plan.attack.flatMap((attack) =>
      expandSetup('attack', attack).flatMap((attackConfig) =>
        plan.defence.flatMap((defence) =>
          expandSetup('defend', defence).map((defenceConfig) => ({
            id: `${configKey('attack', attackConfig, iterations)}::${configKey('defend', defenceConfig, iterations)}`,
            attack: attackConfig,
            defence: defenceConfig,
            iterations,
          })),
        ),
      ),
    ),
  )
}

export function configKey(role: 'attack' | 'defend', config: AlgoPayload, turns: number) {
  if (config.agent.startsWith('anneal')) {
    return `${role}|${config.agent}|sa=${config.sa_iterations}|p=${config.perturbation}|pat=${config.patience}|turns=${turns}`
  }
  return `${role}|${config.agent}|turns=${turns}`
}

type Titled = { attack: AlgoPayload; defence: AlgoPayload; iterations: number }

function kindOf(agent: string): SetupKind {
  if (agent === 'static') return 'static'
  if (agent.startsWith('rl')) return 'rl'
  return 'anneal'
}

export function sameSetup(choice: ExperimentChoice) {
  const attack = kindOf(choice.attack.agent)
  const defence = kindOf(choice.defence.agent)
  if (attack !== defence) return false
  if (attack !== 'anneal') return true
  return (
    choice.attack.sa_iterations === choice.defence.sa_iterations &&
    choice.attack.perturbation === choice.defence.perturbation &&
    choice.attack.patience === choice.defence.patience
  )
}

function kindName(kind: SetupKind) {
  if (kind === 'rl') return 'RL'
  if (kind === 'static') return 'Static'
  return 'Anneal'
}

function distinct<T>(values: T[]) {
  return new Set(values).size > 1
}

function annealValues(results: Titled[], role: 'attack' | 'defence', key: 'sa_iterations' | 'perturbation' | 'patience') {
  return results.filter((result) => kindOf(result[role].agent) === 'anneal').map((result) => result[role][key])
}

function sidePhrase(
  config: AlgoPayload,
  vary: { steps: boolean; perturbation: boolean; patience: boolean },
) {
  const kind = kindOf(config.agent)
  const name = kindName(kind)
  if (kind !== 'anneal') return name
  const details = [
    vary.steps ? `${config.sa_iterations} steps` : '',
    vary.perturbation ? `${config.perturbation}m perturbation` : '',
    vary.patience ? `patience ${config.patience}` : '',
  ].filter(Boolean)
  return details.length > 0 ? `${name} (${details.join(', ')})` : name
}

function variation(results: Titled[]) {
  return {
    attackSteps: distinct(annealValues(results, 'attack', 'sa_iterations')),
    attackPerturbation: distinct(annealValues(results, 'attack', 'perturbation')),
    attackPatience: distinct(annealValues(results, 'attack', 'patience')),
    defenceSteps: distinct(annealValues(results, 'defence', 'sa_iterations')),
    defencePerturbation: distinct(annealValues(results, 'defence', 'perturbation')),
    defencePatience: distinct(annealValues(results, 'defence', 'patience')),
    iterations: distinct(results.map((result) => result.iterations)),
  }
}

export type ChoiceStat = { label: string; value: string }

export type ChoiceSide = {
  role: 'Attack' | 'Defence'
  algorithm: string
  stats: ChoiceStat[]
}

export function choiceCards(result: Titled, results: Titled[]) {
  const vary = variation(results)
  const side = (
    role: 'Attack' | 'Defence',
    config: AlgoPayload,
    flags: { steps: boolean; perturbation: boolean; patience: boolean },
  ): ChoiceSide => {
    const kind = kindOf(config.agent)
    const stats: ChoiceStat[] = []
    if (kind === 'anneal') {
      if (flags.steps) stats.push({ label: 'Steps', value: String(config.sa_iterations) })
      if (flags.perturbation) stats.push({ label: 'Perturbation', value: `${config.perturbation} m` })
      if (flags.patience) stats.push({ label: 'Patience', value: String(config.patience) })
    }
    return { role, algorithm: kindName(kind), stats }
  }
  return {
    sides: [
      side('Attack', result.attack, {
        steps: vary.attackSteps,
        perturbation: vary.attackPerturbation,
        patience: vary.attackPatience,
      }),
      side('Defence', result.defence, {
        steps: vary.defenceSteps,
        perturbation: vary.defencePerturbation,
        patience: vary.defencePatience,
      }),
    ] as [ChoiceSide, ChoiceSide],
    iterations: vary.iterations
      ? { label: result.iterations === 1 ? 'Iteration' : 'Iterations', value: String(result.iterations) }
      : null,
  }
}

export function graphTitle(result: Titled, results: Titled[]) {
  const vary = variation(results)
  const attack = sidePhrase(result.attack, {
    steps: vary.attackSteps,
    perturbation: vary.attackPerturbation,
    patience: vary.attackPatience,
  })
  const defence = sidePhrase(result.defence, {
    steps: vary.defenceSteps,
    perturbation: vary.defencePerturbation,
    patience: vary.defencePatience,
  })
  const turns = vary.iterations
    ? `, ${result.iterations} adversarial ${result.iterations === 1 ? 'iteration' : 'iterations'}`
    : ''
  return `Attack: ${attack}, Defence: ${defence}${turns}`
}

export function sideSummary(role: 'attack' | 'defence', config: AlgoPayload, iterations: number, results: Titled[]) {
  const vary = variation(results)
  const phrase = sidePhrase(
    config,
    role === 'attack'
      ? { steps: vary.attackSteps, perturbation: vary.attackPerturbation, patience: vary.attackPatience }
      : { steps: vary.defenceSteps, perturbation: vary.defencePerturbation, patience: vary.defencePatience },
  )
  return vary.iterations
    ? `${phrase}, ${iterations} adversarial ${iterations === 1 ? 'iteration' : 'iterations'}`
    : phrase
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
