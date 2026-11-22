import { useEffect } from 'react'
import type { PlanExperiment } from './api'
import { ObjectiveChart } from './ObjectiveChart'
import {
  configKey,
  configLabel,
  createSetup,
  experimentCount,
  pointsFromSeries,
  rankSide,
  setupLabel,
  type Plan,
  type Setup,
  type SetupKind,
} from './plan'
import type { Side, Step } from './types'

const MAX_EXPERIMENTS = 24

function numberField(raw: string, fallback: number, min: number, max: number) {
  const parsed = Number(raw)
  if (!Number.isFinite(parsed)) return fallback
  return Math.min(max, Math.max(min, parsed))
}

function SetupEditor({
  setup,
  canRemove,
  onChange,
  onRemove,
}: {
  setup: Setup
  canRemove: boolean
  onChange: (setup: Setup) => void
  onRemove: () => void
}) {
  return (
    <div className="setup-card">
      <label className="field">
        <span>Algorithm</span>
        <select
          value={setup.kind}
          onChange={(event) => onChange({ ...setup, kind: event.target.value as SetupKind })}
        >
          <option value="rl">RL</option>
          <option value="anneal">Annealing</option>
          <option value="static">Static</option>
        </select>
      </label>
      {setup.kind === 'anneal' ? (
        <>
          <label className="field">
            <span>Annealing iterations</span>
            <input
              type="number"
              min={2}
              max={5000}
              value={setup.saIterations}
              onChange={(event) =>
                onChange({
                  ...setup,
                  saIterations: numberField(event.target.value, setup.saIterations, 2, 5000),
                })
              }
            />
          </label>
          <label className="field">
            <span>Perturbation (m)</span>
            <input
              type="number"
              min={0.1}
              max={10}
              step={0.1}
              value={setup.perturbation}
              onChange={(event) =>
                onChange({
                  ...setup,
                  perturbation: numberField(event.target.value, setup.perturbation, 0.1, 10),
                })
              }
            />
          </label>
          <label className="field">
            <span>Patience</span>
            <input
              type="number"
              min={1}
              max={5000}
              value={setup.patience}
              onChange={(event) =>
                onChange({ ...setup, patience: numberField(event.target.value, setup.patience, 1, 5000) })
              }
            />
          </label>
        </>
      ) : null}
      {canRemove ? (
        <button type="button" className="icon-btn" onClick={onRemove}>
          Remove
        </button>
      ) : null}
    </div>
  )
}

function replaceSetup(setups: Setup[], next: Setup) {
  return setups.map((setup) => (setup.id === next.id ? next : setup))
}

export function ExperimentScreen({
  plan,
  results,
  running,
  error,
  attacking,
  onPlan,
  onClose,
  onRun,
  onShow,
}: {
  plan: Plan
  results: PlanExperiment[] | null
  running: boolean
  error: string | null
  attacking: Side
  onPlan: (plan: Plan) => void
  onClose: () => void
  onRun: () => void
  onShow: (steps: Step[]) => void
}) {
  const count = experimentCount(plan)
  const tooMany = count > MAX_EXPERIMENTS

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const ranked = results
    ? {
        attack: rankSide(
          results.map((result) => ({
            key: configKey('attack', result.attack, result.iterations),
            label: configLabel(result.attack, result.iterations),
            finalXt: result.final_xt,
          })),
          'attack',
        ),
        defence: rankSide(
          results.map((result) => ({
            key: configKey('defend', result.defence, result.iterations),
            label: configLabel(result.defence, result.iterations),
            finalXt: result.final_xt,
          })),
          'defence',
        ),
      }
    : null

  return (
    <div className="experiment-screen" role="dialog" aria-modal="true" aria-labelledby="experiment-title">
      <section className="experiment-plan" aria-label="Experiment plan">
        <div className="dashboard-head">
          <h2 id="experiment-title">Experiments</h2>
          <button type="button" className="icon-btn" onClick={onClose}>
            Close
          </button>
        </div>
        <p className="hint">
          One attacking setup against one defending setup, for 8 adversarial iterations, is a single run. Add
          setups to cross them.
        </p>
        <div className="field">
          <span>Adversarial iterations</span>
          {plan.turns.map((turns, index) => (
            <div key={index} className="turn-add">
              <input
                type="number"
                min={1}
                max={200}
                value={turns}
                aria-label={`Adversarial iterations ${index + 1}`}
                onChange={(event) => {
                  const next = numberField(event.target.value, turns, 1, 200)
                  onPlan({
                    ...plan,
                    turns: plan.turns.map((value, item) => (item === index ? next : value)),
                  })
                }}
              />
              {plan.turns.length > 1 ? (
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => onPlan({ ...plan, turns: plan.turns.filter((_, item) => item !== index) })}
                >
                  Remove
                </button>
              ) : null}
            </div>
          ))}
          <button
            type="button"
            className="icon-btn"
            onClick={() => {
              const next = Math.min(200, Math.max(...plan.turns) + 1)
              if (plan.turns.includes(next)) return
              onPlan({ ...plan, turns: [...plan.turns, next] })
            }}
          >
            Add iteration count
          </button>
        </div>
        <div className="setup-column">
          <div className="section-head">
            <h2>Attack</h2>
          </div>
          {plan.attack.map((setup) => (
            <SetupEditor
              key={setup.id}
              setup={setup}
              canRemove={plan.attack.length > 1}
              onChange={(next) => onPlan({ ...plan, attack: replaceSetup(plan.attack, next) })}
              onRemove={() => onPlan({ ...plan, attack: plan.attack.filter((item) => item.id !== setup.id) })}
            />
          ))}
          <button
            type="button"
            className="icon-btn"
            onClick={() => onPlan({ ...plan, attack: [...plan.attack, createSetup(plan.attack.at(-1)?.kind ?? 'rl')] })}
          >
            Add attacking setup
          </button>
        </div>
        <div className="setup-column">
          <div className="section-head">
            <h2>Defence</h2>
          </div>
          {plan.defence.map((setup) => (
            <SetupEditor
              key={setup.id}
              setup={setup}
              canRemove={plan.defence.length > 1}
              onChange={(next) => onPlan({ ...plan, defence: replaceSetup(plan.defence, next) })}
              onRemove={() => onPlan({ ...plan, defence: plan.defence.filter((item) => item.id !== setup.id) })}
            />
          ))}
          <button
            type="button"
            className="icon-btn"
            onClick={() =>
              onPlan({ ...plan, defence: [...plan.defence, createSetup(plan.defence.at(-1)?.kind ?? 'rl')] })
            }
          >
            Add defending setup
          </button>
        </div>
        <p className="hint">
          {count} {count === 1 ? 'experiment' : 'experiments'}
          {plan.attack.some((setup) => setup.kind === 'anneal') || plan.defence.some((setup) => setup.kind === 'anneal')
            ? '. Patience stops an anneal that has not improved. Match it to the annealing iterations to run them all.'
            : ''}
        </p>
        {tooMany ? <p className="hint">A plan can run at most {MAX_EXPERIMENTS} experiments.</p> : null}
        {error ? <p className="status">{error}</p> : null}
        <button type="button" className="run" disabled={running || tooMany || count < 1} onClick={onRun}>
          {running ? 'Running' : 'Run experiments'}
        </button>
      </section>
      <section className="experiment-results" aria-label="Experiment results">
        {ranked?.attack && ranked.defence ? (
          <div className="experiment-summary">
            <p>
              <strong>Best attack.</strong> {ranked.attack.label}. Mean final xT {ranked.attack.mean.toFixed(3)} against{' '}
              {ranked.attack.opponents} defending {ranked.attack.opponents === 1 ? 'setup' : 'setups'}.
            </p>
            <p>
              <strong>Best defence.</strong> {ranked.defence.label}. Mean final xT {ranked.defence.mean.toFixed(3)}{' '}
              against {ranked.defence.opponents} attacking {ranked.defence.opponents === 1 ? 'setup' : 'setups'}.
            </p>
          </div>
        ) : (
          <p className="hint">Each finished experiment is one graph of xT against the adversarial iteration.</p>
        )}
        <div className="experiment-grid">
          {results?.map((result) => {
            const attackKey = configKey('attack', result.attack, result.iterations)
            const defenceKey = configKey('defend', result.defence, result.iterations)
            const bestAttack = ranked?.attack?.key === attackKey
            const bestDefence = ranked?.defence?.key === defenceKey
            const mark = bestAttack && bestDefence ? 'is-best-both' : bestAttack ? 'is-best-attack' : bestDefence ? 'is-best-defence' : ''
            return (
              <article key={result.index} className={`experiment-card ${mark}`}>
                <h3>
                  {setupLabel({
                    id: '',
                    kind: result.attack.agent === 'static' ? 'static' : result.attack.agent.startsWith('rl') ? 'rl' : 'anneal',
                    saIterations: result.attack.sa_iterations,
                    perturbation: result.attack.perturbation,
                    patience: result.attack.patience,
                  })}{' '}
                  vs{' '}
                  {setupLabel({
                    id: '',
                    kind: result.defence.agent === 'static' ? 'static' : result.defence.agent.startsWith('rl') ? 'rl' : 'anneal',
                    saIterations: result.defence.sa_iterations,
                    perturbation: result.defence.perturbation,
                    patience: result.defence.patience,
                  })}
                </h3>
                <p className="hint">
                  {result.iterations} adversarial {result.iterations === 1 ? 'iteration' : 'iterations'} · final xT{' '}
                  {result.final_xt.toFixed(3)}
                </p>
                <ObjectiveChart points={pointsFromSeries(result.xt, attacking)} />
                <button type="button" className="icon-btn" onClick={() => onShow(result.steps)}>
                  Show on pitch
                </button>
              </article>
            )
          })}
        </div>
      </section>
    </div>
  )
}
