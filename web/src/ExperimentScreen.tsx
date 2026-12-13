import { useEffect, useMemo, useRef, useState } from 'react'
import type { PlanExperiment } from './api'
import { ObjectiveChart } from './ObjectiveChart'
import {
  choiceCards,
  configKey,
  createSetup,
  normalizeSetup,
  expandPlan,
  pointsFromSeries,
  sameSetup,
  rankSide,
  sideSummary,
  type AlgoPayload,
  type ExperimentChoice,
  type Plan,
  type Setup,
  type SetupKind,
} from './plan'
import type { Side, Step } from './types'

const MAX_EXPERIMENTS = 24

function iterationCaption(played: number, requested: number) {
  const stopped = played < requested
  const count = stopped ? played : requested
  const noun = count === 1 ? 'iteration' : 'iterations'
  return stopped ? `stopped after ${count} adversarial ${noun}` : `${count} adversarial ${noun}`
}

function parseNumberList(raw: string, min: number, max: number, integer: boolean) {
  const seen = new Set<number>()
  const values: number[] = []
  for (const part of raw.split(/[,\s]+/)) {
    if (!part) continue
    const parsed = Number(part)
    if (!Number.isFinite(parsed)) continue
    const clamped = Math.min(max, Math.max(min, integer ? Math.round(parsed) : parsed))
    const value = integer ? clamped : Math.round(clamped * 1000) / 1000
    if (seen.has(value)) continue
    seen.add(value)
    values.push(value)
  }
  return values
}

function ArrayField({
  label,
  values,
  min,
  max,
  integer,
  placeholder,
  onChange,
}: {
  label: string
  values: number[]
  min: number
  max: number
  integer: boolean
  placeholder: string
  onChange: (values: number[]) => void
}) {
  const [text, setText] = useState(() => values.join(', '))
  const focused = useRef(false)
  const shown = values.join(', ')
  useEffect(() => {
    if (!focused.current) setText(shown)
  }, [shown])
  const commit = (raw: string) => {
    const parsed = parseNumberList(raw, min, max, integer)
    if (parsed.length === 0) {
      setText(shown)
      return
    }
    setText(parsed.join(', '))
    if (parsed.join(', ') !== shown) onChange(parsed)
  }
  return (
    <label className="field">
      <span>{label}</span>
      <input
        type="text"
        inputMode="decimal"
        placeholder={placeholder}
        value={text}
        onFocus={() => {
          focused.current = true
        }}
        onChange={(event) => setText(event.target.value)}
        onBlur={(event) => {
          focused.current = false
          commit(event.currentTarget.value)
        }}
        onKeyDown={(event) => {
          if (event.key === 'Enter') {
            commit(event.currentTarget.value)
            event.currentTarget.blur()
          }
        }}
      />
    </label>
  )
}

function ChoiceStats({
  item,
  items,
}: {
  item: { attack: AlgoPayload; defence: AlgoPayload; iterations: number }
  items: { attack: AlgoPayload; defence: AlgoPayload; iterations: number }[]
}) {
  const card = choiceCards(item, items)
  return (
    <div className="stat-sides">
      {card.sides.map((side) => (
        <div key={side.role} className={side.role === 'Attack' ? 'stat-side is-attack' : 'stat-side is-defence'}>
          <span className="stat-role">{side.role}</span>
          <strong className="stat-algorithm">{side.algorithm}</strong>
          {side.stats.map((stat) => (
            <p key={stat.label} className="stat">
              <strong>{stat.value}</strong>
              <span>{stat.label}</span>
            </p>
          ))}
        </div>
      ))}
      {card.iterations ? (
        <p className="stat stat-iterations">
          <strong>{card.iterations.value}</strong>
          <span>{card.iterations.label}</span>
        </p>
      ) : null}
    </div>
  )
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
  const current = normalizeSetup(setup)
  return (
    <div className="setup-card">
      <label className="field">
        <span>Algorithm</span>
        <select
          value={current.kind}
          onChange={(event) => onChange({ ...current, kind: event.target.value as SetupKind })}
        >
          <option value="rl">RL</option>
          <option value="anneal">Annealing</option>
          <option value="static">Static</option>
        </select>
      </label>
      {current.kind === 'anneal' ? (
        <>
          <ArrayField
            label="Annealing iterations"
            values={current.saIterations}
            min={2}
            max={5000}
            integer
            placeholder="200, 1000, 2000"
            onChange={(saIterations) => onChange({ ...current, saIterations })}
          />
          <ArrayField
            label="Perturbation (m)"
            values={current.perturbations}
            min={0.1}
            max={10}
            integer={false}
            placeholder="0.2, 0.5, 1"
            onChange={(perturbations) => onChange({ ...current, perturbations })}
          />
          <ArrayField
            label="Patience"
            values={current.patiences}
            min={1}
            max={5000}
            integer
            placeholder="100, 500, 1000"
            onChange={(patiences) => onChange({ ...current, patiences })}
          />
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
  onRun: (experiments: ExperimentChoice[]) => void
  onShow: (steps: Step[]) => void
}) {
  const choices = useMemo(() => expandPlan(plan), [plan])
  const [skipped, setSkipped] = useState<Set<string>>(() => new Set())
  const selected = choices.filter((choice) => !skipped.has(choice.id))
  const tooMany = selected.length > MAX_EXPERIMENTS
  useEffect(() => {
    const ids = new Set(choices.map((choice) => choice.id))
    setSkipped((current) => {
      const next = new Set([...current].filter((id) => ids.has(id)))
      return next.size === current.size ? current : next
    })
  }, [choices])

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
            label: sideSummary('attack', result.attack, result.iterations, results),
            finalXt: result.final_xt,
          })),
          'attack',
        ),
        defence: rankSide(
          results.map((result) => ({
            key: configKey('defend', result.defence, result.iterations),
            label: sideSummary('defence', result.defence, result.iterations, results),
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
          Separate values with commas. Annealing iterations, perturbation, patience, and adversarial iterations are
          crossed with each other, so one annealing setup can cover the whole sweep.
        </p>
        <ArrayField
          label="Adversarial iterations"
          values={plan.turns}
          min={1}
          max={200}
          integer
          placeholder="4, 8, 16"
          onChange={(turns) => onPlan({ ...plan, turns })}
        />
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
          {selected.length} of {choices.length} selected
          {plan.attack.some((setup) => setup.kind === 'anneal') || plan.defence.some((setup) => setup.kind === 'anneal')
            ? '. Patience stops an anneal that has not improved. Match it to the annealing iterations to run them all.'
            : ''}
        </p>
        {tooMany ? (
          <p className="hint">
            A plan can run at most {MAX_EXPERIMENTS} experiments. Skip {selected.length - MAX_EXPERIMENTS} more.
          </p>
        ) : null}
        {error ? <p className="status">{error}</p> : null}
        <button
          type="button"
          className="run"
          disabled={running || tooMany || selected.length < 1}
          onClick={() => onRun(selected)}
        >
          {running ? 'Running' : `Run ${selected.length} ${selected.length === 1 ? 'experiment' : 'experiments'}`}
        </button>
      </section>
      <section className="experiment-results" aria-label={results ? 'Experiment results' : 'Combinations'}>
        {results ? null : (
          <>
            <div className="combo-head">
              <p className="hint">Each tile is one combination. Click it to leave that combination out of the run.</p>
              <button
                type="button"
                className="icon-btn"
                disabled={!choices.some(sameSetup)}
                onClick={() =>
                  setSkipped(new Set(choices.filter((choice) => !sameSetup(choice)).map((choice) => choice.id)))
                }
              >
                Matched only
              </button>
            </div>
            <div className="combo-grid">
              {choices.map((choice) => {
                const included = !skipped.has(choice.id)
                return (
                  <button
                    type="button"
                    key={choice.id}
                    className={included ? 'combo-tile' : 'combo-tile is-off'}
                    aria-pressed={included}
                    onClick={() =>
                      setSkipped((current) => {
                        const next = new Set(current)
                        if (next.has(choice.id)) next.delete(choice.id)
                        else next.add(choice.id)
                        return next
                      })
                    }
                  >
                    <span className="combo-state">{included ? 'Included' : 'Skipped'}</span>
                    <ChoiceStats item={choice} items={choices} />
                  </button>
                )
              })}
            </div>
          </>
        )}
        {results && ranked?.attack && ranked.defence ? (
          <div className="experiment-summary">
            <p>
              <strong>Best attack.</strong> {ranked.attack.label}. Mean final objective {ranked.attack.mean.toFixed(3)} against{' '}
              {ranked.attack.opponents} defending {ranked.attack.opponents === 1 ? 'setup' : 'setups'}.
            </p>
            <p>
              <strong>Best defence.</strong> {ranked.defence.label}. Mean final objective {ranked.defence.mean.toFixed(3)}{' '}
              against {ranked.defence.opponents} attacking {ranked.defence.opponents === 1 ? 'setup' : 'setups'}.
            </p>
          </div>
        ) : results ? (
          <p className="hint">Each finished experiment is one graph of the objective against the adversarial iteration.</p>
        ) : null}
        {results ? <div className="experiment-grid">
          {results?.map((result) => {
            const attackKey = configKey('attack', result.attack, result.iterations)
            const defenceKey = configKey('defend', result.defence, result.iterations)
            const bestAttack = ranked?.attack?.key === attackKey
            const bestDefence = ranked?.defence?.key === defenceKey
            const mark = bestAttack && bestDefence ? 'is-best-both' : bestAttack ? 'is-best-attack' : bestDefence ? 'is-best-defence' : ''
            return (
              <article key={result.index} className={`experiment-card ${mark}`}>
                <ChoiceStats item={result} items={results} />
                <p className="hint">
                  {iterationCaption((result.xt.length - 1) / 2, result.iterations)} · final objective{' '}
                  {result.final_xt.toFixed(3)}
                </p>
                <ObjectiveChart points={pointsFromSeries(result.xt, attacking)} />
                <button type="button" className="icon-btn" onClick={() => onShow(result.steps)}>
                  Show on pitch
                </button>
              </article>
            )
          })}
        </div> : null}
      </section>
    </div>
  )
}
