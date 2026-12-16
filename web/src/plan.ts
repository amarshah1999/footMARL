import type { Step } from './types'
import { alongIteration, type SequencePoint } from './ObjectiveChart'

export type SetupKind = 'anneal' | 'static'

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

export type AgentConfig = {
  kind: SetupKind
  iterations: number
  step_size_m: number
  patience: number
}

let setupSeq = 1

export function createSetup(kind: SetupKind = 'anneal'): Setup {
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
    attack: [createSetup('anneal')],
    defence: [createSetup('anneal')],
  }
}

export function plannedTurns(plan: Plan) {
  return [...new Set(plan.turns)]
}

export function normalizeSetup(setup: Setup): Setup {
  const legacy = setup as Setup & {
    kind: string
    saIterations?: number | number[]
    perturbation?: number
    patience?: number
  }
  const steps = Array.isArray(setup.saIterations)
    ? setup.saIterations
    : [typeof legacy.saIterations === 'number' ? legacy.saIterations : 1000]
  return {
    ...setup,
    kind: legacy.kind === 'static' ? 'static' : 'anneal',
    saIterations: steps.length > 0 ? steps : [1000],
    perturbations: Array.isArray(setup.perturbations) ? setup.perturbations : [legacy.perturbation ?? 0.5],
    patiences: Array.isArray(setup.patiences) ? setup.patiences : [legacy.patience ?? 1000],
  }
}

export function experimentCount(plan: Plan) {
  return expandPlan(plan).length
}

export function expandSetup(setup: Setup): AgentConfig[] {
  const current = normalizeSetup(setup)
  const steps = current.saIterations.length > 0 ? current.saIterations : [1000]
  if (current.kind !== 'anneal') {
    return [{ kind: current.kind, iterations: steps[0], step_size_m: 0.5, patience: steps[0] }]
  }
  const perturbations = current.perturbations.length > 0 ? current.perturbations : [0.5]
  const patiences = current.patiences.length > 0 ? current.patiences : [steps[0]]
  return steps.flatMap((iterations) =>
    perturbations.flatMap((stepSize) =>
      patiences.map((patience) => ({
        kind: current.kind,
        iterations,
        step_size_m: stepSize,
        patience,
      })),
    ),
  )
}

export type ExperimentChoice = {
  id: string
  attack: AgentConfig
  defence: AgentConfig
  rounds: number
}

export function expandPlan(plan: Plan): ExperimentChoice[] {
  return plannedTurns(plan).flatMap((rounds) =>
    plan.attack.flatMap((attack) =>
      expandSetup(attack).flatMap((attackConfig) =>
        plan.defence.flatMap((defence) =>
          expandSetup(defence).map((defenceConfig) => ({
            id: `${configKey('attack', attackConfig, rounds)}::${configKey('defend', defenceConfig, rounds)}`,
            attack: attackConfig,
            defence: defenceConfig,
            rounds,
          })),
        ),
      ),
    ),
  )
}

export function configKey(role: 'attack' | 'defend', config: AgentConfig, rounds: number) {
  if (config.kind === 'anneal') {
    return `${role}|${config.kind}|sa=${config.iterations}|p=${config.step_size_m}|pat=${config.patience}|turns=${rounds}`
  }
  return `${role}|${config.kind}|turns=${rounds}`
}

type Titled = { attack: AgentConfig; defence: AgentConfig; rounds: number }

export function sameSetup(choice: ExperimentChoice) {
  if (choice.attack.kind !== choice.defence.kind) return false
  if (choice.attack.kind !== 'anneal') return true
  return (
    choice.attack.iterations === choice.defence.iterations &&
    choice.attack.step_size_m === choice.defence.step_size_m &&
    choice.attack.patience === choice.defence.patience
  )
}

function kindName(kind: SetupKind) {
  return kind === 'static' ? 'Static' : 'Anneal'
}

function distinct<T>(values: T[]) {
  return new Set(values).size > 1
}

function annealValues(results: Titled[], role: 'attack' | 'defence', key: 'iterations' | 'step_size_m' | 'patience') {
  return results.filter((result) => result[role].kind === 'anneal').map((result) => result[role][key])
}

function sidePhrase(
  config: AgentConfig,
  vary: { steps: boolean; perturbation: boolean; patience: boolean },
) {
  const name = kindName(config.kind)
  if (config.kind !== 'anneal') return name
  const details = [
    vary.steps ? `${config.iterations} steps` : '',
    vary.perturbation ? `${config.step_size_m}m perturbation` : '',
    vary.patience ? `patience ${config.patience}` : '',
  ].filter(Boolean)
  return details.length > 0 ? `${name} (${details.join(', ')})` : name
}

function variation(results: Titled[]) {
  return {
    attackSteps: distinct(annealValues(results, 'attack', 'iterations')),
    attackPerturbation: distinct(annealValues(results, 'attack', 'step_size_m')),
    attackPatience: distinct(annealValues(results, 'attack', 'patience')),
    defenceSteps: distinct(annealValues(results, 'defence', 'iterations')),
    defencePerturbation: distinct(annealValues(results, 'defence', 'step_size_m')),
    defencePatience: distinct(annealValues(results, 'defence', 'patience')),
    rounds: distinct(results.map((result) => result.rounds)),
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
    config: AgentConfig,
    flags: { steps: boolean; perturbation: boolean; patience: boolean },
  ): ChoiceSide => {
    const stats: ChoiceStat[] = []
    if (config.kind === 'anneal') {
      if (flags.steps) stats.push({ label: 'Steps', value: String(config.iterations) })
      if (flags.perturbation) stats.push({ label: 'Perturbation', value: `${config.step_size_m} m` })
      if (flags.patience) stats.push({ label: 'Patience', value: String(config.patience) })
    }
    return { role, algorithm: kindName(config.kind), stats }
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
    rounds: vary.rounds
      ? { label: result.rounds === 1 ? 'Iteration' : 'Iterations', value: String(result.rounds) }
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
  const turns = vary.rounds
    ? `, ${result.rounds} adversarial ${result.rounds === 1 ? 'iteration' : 'iterations'}`
    : ''
  return `Attack: ${attack}, Defence: ${defence}${turns}`
}

export function sideSummary(role: 'attack' | 'defence', config: AgentConfig, rounds: number, results: Titled[]) {
  const vary = variation(results)
  const phrase = sidePhrase(
    config,
    role === 'attack'
      ? { steps: vary.attackSteps, perturbation: vary.attackPerturbation, patience: vary.attackPatience }
      : { steps: vary.defenceSteps, perturbation: vary.defencePerturbation, patience: vary.defencePatience },
  )
  return vary.rounds
    ? `${phrase}, ${rounds} adversarial ${rounds === 1 ? 'iteration' : 'iterations'}`
    : phrase
}

export function pointsFromSteps(steps: Step[]): SequencePoint[] {
  return steps.map((step) => ({
    x: step.index === 0 ? 0 : alongIteration(step.index - 1),
    iteration: step.index === 0 ? 0 : Math.ceil(step.index / 2),
    kind: step.role ?? 'start',
    xt: step.objective,
  }))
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
  ranked.sort((a, b) => (side === 'attack' ? a.mean - b.mean : b.mean - a.mean))
  return ranked[0] ?? null
}
