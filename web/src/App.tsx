import { useCallback, useEffect, useRef, useState, type MouseEvent, type PointerEvent } from 'react'
import { Pitch, computeViewBox, createPitchProjection } from '@withqwerty/campos-stadia'
import { getFrame, getGame, listGames, scoreFrame, startPlan } from './api'
import type { PlanExperiment, XtScore } from './api'
import { ExperimentScreen } from './ExperimentScreen'
import { alongIteration, ObjectiveChart, type SequencePoint } from './ObjectiveChart'
import { configKey, defaultPlan, experimentCount, plannedTurns, rankSide, type ExperimentChoice, type Plan } from './plan'
import { clientToSvg, svgToMetres } from './coords'
import { BALL_DRAG_ID, trackingMarks } from './TrackingMarks'
import type { Ball, ExtractedFrame, GameCatalogItem, GameDetail, Side, SimFrame, Step } from './types'
import './App.css'

const attackingDirection = 'right' as const
const project = createPitchProjection('full', attackingDirection)
const viewBox = computeViewBox('full', attackingDirection)
const viewBoxValue = `${viewBox.minX} ${viewBox.minY} ${viewBox.width} ${viewBox.height}`
const fittedView = { panX: 0, panY: 0, zoom: 1 }
const minZoom = 0.6
const maxZoom = 12

type PitchSource = 'tracking' | 'sequence'

function signedTerm(weight: number, value: number) {
  const sign = weight < 0 ? '−' : '+'
  const magnitude = Math.abs(weight)
  const body = magnitude === 1 ? value.toFixed(3) : `${magnitude} × ${value.toFixed(3)}`
  return `${sign} ${body}`
}

function objectiveExpression(score: XtScore) {
  return `${score.shot.toFixed(3)} ${signedTerm(score.weight, score.pressure)} ${signedTerm(score.pitch_weight, score.pitch)}`
}

function actorLabel(actor: Side | null, attacking: Side | null) {
  if (actor == null) return 'start'
  if (attacking == null) return actor
  return actor === attacking ? 'attack' : 'defence'
}

function aborted(caught: unknown, signal: AbortSignal) {
  return signal.aborted || (caught instanceof DOMException && caught.name === 'AbortError')
}

function placeMark(frame: SimFrame, markId: string, x: number, y: number): SimFrame {
  const point = { x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100 }
  if (markId === BALL_DRAG_ID) {
    if (!frame.ball) return frame
    return { ...frame, ball: { ...frame.ball, ...point } }
  }
  const split = markId.indexOf(':')
  const side = markId.slice(0, split)
  const id = markId.slice(split + 1)
  if (side !== 'home' && side !== 'away') return frame
  return {
    ...frame,
    [side]: frame[side].map((player) => (player.id === id ? { ...player, ...point } : player)),
  }
}

function App() {
  const [games, setGames] = useState<GameCatalogItem[]>([])
  const [gameId, setGameId] = useState<string | null>(null)
  const [game, setGame] = useState<GameDetail | null>(null)
  const [frameId, setFrameId] = useState<number | null>(null)
  const [frameText, setFrameText] = useState('')
  const [extracted, setExtracted] = useState<ExtractedFrame | null>(null)
  const [plan, setPlan] = useState<Plan>(defaultPlan)
  const [planOpen, setPlanOpen] = useState(false)
  const [planResults, setPlanResults] = useState<PlanExperiment[] | null>(null)
  const [planRunning, setPlanRunning] = useState(false)
  const [planError, setPlanError] = useState<string | null>(null)
  const [draggingId, setDraggingId] = useState<string | null>(null)
  const [steps, setSteps] = useState<Step[] | null>(null)
  const [sequenceXt, setSequenceXt] = useState<SequencePoint[] | null>(null)
  const [dashboardOpen, setDashboardOpen] = useState(false)
  const [stepIndex, setStepIndex] = useState(0)
  const [source, setSource] = useState<PitchSource>('tracking')
  const [playingFrame, setPlayingFrame] = useState(false)
  const [playingSequence, setPlayingSequence] = useState(false)
  const [loadingFrame, setLoadingFrame] = useState(false)
  const [playerRadius, setPlayerRadius] = useState(1.15)
  const [score, setScore] = useState<XtScore | null>(null)
  const [attackingSide, setAttackingSide] = useState<Side | null>(null)
  const [baseline, setBaseline] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const frameFocused = useRef(false)
  const stageRef = useRef<HTMLDivElement>(null)
  const viewRef = useRef(fittedView)
  const [pitchView, setPitchView] = useState(fittedView)
  const [panning, setPanning] = useState(false)
  const draggingIdRef = useRef<string | null>(null)
  const stopDragRef = useRef<(() => void) | null>(null)
  const extractedRef = useRef(extracted)
  const sceneRef = useRef({
    source: 'tracking' as PitchSource,
    stepIndex: 0,
    pitch: { length: 105, width: 68 },
  })
  extractedRef.current = extracted

  useEffect(() => {
    let cancelled = false
    const wait = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms))
    const load = async () => {
      for (let attempt = 0; attempt < 30 && !cancelled; attempt += 1) {
        try {
          const catalog = await listGames()
          if (cancelled) return
          setGames(catalog)
          setError(null)
          if (!catalog[0]) {
            setError('No games are in data/games.')
            return
          }
          setGameId((current) => current ?? catalog[0].id)
          return
        } catch (caught) {
          if (cancelled) return
          if (attempt === 29) {
            setError(caught instanceof Error ? caught.message : 'Could not load games.')
          }
          await wait(1000)
        }
      }
    }
    void load()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!gameId) return
    const controller = new AbortController()
    setPlayingFrame(false)
    setPlayingSequence(false)
    getGame(gameId, controller.signal)
      .then((detail) => {
        setGame(detail)
        setFrameId(detail.defaultFrameId)
        setFrameText(String(detail.defaultFrameId))
        setSource('tracking')
      })
      .catch((caught: unknown) => {
        if (controller.signal.aborted) return
        setError(caught instanceof Error ? caught.message : 'Could not load the game.')
      })
    return () => controller.abort()
  }, [gameId])

  useEffect(() => {
    if (!gameId || frameId == null || playingFrame) return
    const shown = extractedRef.current
    if (shown && shown.gameId === gameId && shown.frameId === frameId) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setLoadingFrame(true)
      getFrame(gameId, frameId, controller.signal)
        .then((next) => {
          setExtracted(next)
          setAttackingSide(next.attackingSide)
          if (next.frameId !== frameId) {
            setFrameId(next.frameId)
            if (!frameFocused.current) setFrameText(String(next.frameId))
          }
          setError(null)
        })
        .catch((caught: unknown) => {
          if (aborted(caught, controller.signal)) return
          setError(caught instanceof Error ? caught.message : 'Could not load that frame.')
        })
        .finally(() => {
          if (!controller.signal.aborted) setLoadingFrame(false)
        })
    }, 120)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [frameId, gameId, playingFrame])

  useEffect(() => {
    if (!playingFrame || !gameId || !game) return
    const controller = new AbortController()
    const frameMs = 1000 / Math.max(game.frameRate, 1)
    const start = extractedRef.current

    async function run() {
      let cursor = start
      while (!controller.signal.aborted) {
        const upcoming = cursor?.nextFrameId
        if (upcoming == null) {
          setPlayingFrame(false)
          return
        }
        const started = performance.now()
        try {
          const next = await getFrame(gameId!, upcoming, controller.signal)
          if (controller.signal.aborted) return
          const wait = frameMs - (performance.now() - started)
          if (wait > 0) {
            await new Promise<void>((resolve) => {
              const timer = window.setTimeout(resolve, wait)
              controller.signal.addEventListener(
                'abort',
                () => {
                  window.clearTimeout(timer)
                  resolve()
                },
                { once: true },
              )
            })
          }
          if (controller.signal.aborted) return
          setExtracted(next)
          setAttackingSide(next.attackingSide)
          setFrameId(next.frameId)
          setFrameText(String(next.frameId))
          cursor = next
        } catch (caught: unknown) {
          if (aborted(caught, controller.signal)) return
          setPlayingFrame(false)
          setError(caught instanceof Error ? caught.message : 'Could not load that frame.')
          return
        }
      }
    }

    void run()
    return () => controller.abort()
  }, [game, gameId, playingFrame])

  useEffect(() => {
    if (!playingSequence || !steps) return
    const timer = window.setInterval(() => {
      setStepIndex((current) => {
        if (!steps || current >= steps.length - 1) {
          setPlayingSequence(false)
          return current
        }
        return current + 1
      })
    }, 450)
    return () => window.clearInterval(timer)
  }, [playingSequence, steps])

  const showTracking = useCallback((nextFrameId: number) => {
    setPlayingSequence(false)
    setSource('tracking')
    setFrameId(nextFrameId)
  }, [])

  const commitView = useCallback((next: typeof fittedView) => {
    viewRef.current = next
    setPitchView(next)
  }, [])

  useEffect(() => {
    const stage = stageRef.current
    if (!stage) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      const rect = stage.getBoundingClientRect()
      const cx = event.clientX - rect.left - rect.width / 2
      const cy = event.clientY - rect.top - rect.height / 2
      const current = viewRef.current
      let delta = event.deltaY
      if (event.deltaMode === 1) delta *= 16
      if (event.deltaMode === 2) delta *= rect.height
      const zoom = Math.min(maxZoom, Math.max(minZoom, current.zoom * Math.exp(-delta * 0.0016)))
      const ratio = zoom / current.zoom
      commitView({
        zoom,
        panX: cx - (cx - current.panX) * ratio,
        panY: cy - (cy - current.panY) * ratio,
      })
    }
    stage.addEventListener('wheel', onWheel, { passive: false })
    return () => stage.removeEventListener('wheel', onWheel)
  }, [commitView])

  const onStagePointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (event.button !== 0) return
      const target = event.target
      if (target instanceof Element && target.closest('.player-mark, .ball-mark')) return
      const origin = viewRef.current
      const startX = event.clientX
      const startY = event.clientY
      setPanning(true)
      const move = (next: globalThis.PointerEvent) => {
        commitView({
          zoom: origin.zoom,
          panX: origin.panX + next.clientX - startX,
          panY: origin.panY + next.clientY - startY,
        })
      }
      const finish = () => {
        setPanning(false)
        window.removeEventListener('pointermove', move)
        window.removeEventListener('pointerup', finish)
        window.removeEventListener('pointercancel', finish)
      }
      window.addEventListener('pointermove', move)
      window.addEventListener('pointerup', finish)
      window.addEventListener('pointercancel', finish)
    },
    [commitView],
  )

  const moveMark = useCallback((markId: string, clientX: number, clientY: number, svg: SVGSVGElement) => {
    const svgPoint = clientToSvg(svg, clientX, clientY)
    if (!svgPoint) return
    const metres = svgToMetres(svgPoint.x, svgPoint.y, sceneRef.current.pitch)
    const edit = (frame: SimFrame) => placeMark(frame, markId, metres.x, metres.y)
    if (sceneRef.current.source === 'sequence') {
      const index = sceneRef.current.stepIndex
      setSteps((current) =>
        current
          ? current.map((step, stepNumber) =>
              stepNumber === index ? { ...step, frame: edit(step.frame) } : step,
            )
          : current,
      )
      return
    }
    setExtracted((current) => (current ? { ...current, frame: edit(current.frame) } : current))
  }, [])

  const onPointerDown = useCallback(
    (markId: string, event: PointerEvent<SVGGElement> | MouseEvent<SVGGElement>) => {
      event.preventDefault()
      setPlayingFrame(false)
      setPlayingSequence(false)
      stopDragRef.current?.()
      draggingIdRef.current = markId
      setDraggingId(markId)
      if ('pointerId' in event) {
        try {
          event.currentTarget.setPointerCapture(event.pointerId)
        } catch {
          // Capture needs an active pointer. Window listeners still follow the cursor.
        }
      }
      const svg = event.currentTarget.ownerSVGElement
      const follow = (next: globalThis.PointerEvent | globalThis.MouseEvent) => {
        const active = draggingIdRef.current
        if (!active || !svg) return
        moveMark(active, next.clientX, next.clientY, svg)
      }
      const finish = () => {
        draggingIdRef.current = null
        setDraggingId(null)
        window.removeEventListener('pointermove', follow)
        window.removeEventListener('pointerup', finish)
        window.removeEventListener('pointercancel', finish)
        window.removeEventListener('mousemove', follow)
        window.removeEventListener('mouseup', finish)
        stopDragRef.current = null
      }
      stopDragRef.current = finish
      window.addEventListener('pointermove', follow)
      window.addEventListener('pointerup', finish)
      window.addEventListener('pointercancel', finish)
      window.addEventListener('mousemove', follow)
      window.addEventListener('mouseup', finish)
      if (svg) moveMark(markId, event.clientX, event.clientY, svg)
    },
    [moveMark],
  )

  const commitFrameText = useCallback(
    (raw: string) => {
      if (!game) return
      const parsed = Number(raw.trim())
      if (!Number.isFinite(parsed)) {
        setFrameText(frameId == null ? '' : String(frameId))
        return
      }
      const clamped = Math.min(game.maxFrame, Math.max(game.minFrame, Math.round(parsed)))
      setFrameText(String(clamped))
      showTracking(clamped)
    },
    [frameId, game, showTracking],
  )

  const showSequence = useCallback((next: Step[]) => {
    setPlayingFrame(false)
    setPlayingSequence(false)
    setSequenceXt(null)
    setSteps(next)
    setStepIndex(0)
    setSource('sequence')
  }, [])

  const onRunPlan = useCallback((experiments: ExperimentChoice[]) => {
    const frame = extracted?.frame
    if (!frame?.ball || !attackingSide) {
      setPlanError('This frame has no ball or attacking team.')
      return
    }
    setPlanRunning(true)
    setPlanError(null)
    setPlayingFrame(false)
    setPlayingSequence(false)
    startPlan({
      frame: { ...frame, ball: frame.ball, attacking: attackingSide },
      experiments: experiments.map(({ attack, defence, iterations }) => ({ attack, defence, iterations })),
    })
      .then((body) => {
        setPlanResults(body.experiments)
        const bestAttack = rankSide(
          body.experiments.map((result) => ({
            key: configKey('attack', result.attack, result.iterations),
            label: '',
            finalXt: result.final_xt,
          })),
          'attack',
        )
        const winner = body.experiments
          .filter((result) => configKey('attack', result.attack, result.iterations) === bestAttack?.key)
          .sort((a, b) => b.final_xt - a.final_xt)[0]
        if (winner) showSequence(winner.steps)
      })
      .catch((caught: unknown) => {
        setPlanError(caught instanceof Error ? caught.message : 'The experiments failed.')
      })
      .finally(() => setPlanRunning(false))
  }, [attackingSide, extracted, showSequence])

  useEffect(() => {
    const frame = source === 'sequence' ? steps?.[stepIndex]?.frame : extracted?.frame
    if (!frame?.ball) {
      setScore(null)
      return
    }
    const controller = new AbortController()
    const markBaseline = source === 'sequence' && stepIndex === 0
    scoreFrame({ ...frame, ball: frame.ball }, attackingSide, controller.signal)
      .then((body) => {
        setScore(body)
        if (markBaseline) setBaseline(body.total)
      })
      .catch((caught: unknown) => {
        if (aborted(caught, controller.signal)) return
        setError(caught instanceof Error ? caught.message : 'Could not score this frame.')
      })
    return () => controller.abort()
  }, [attackingSide, extracted, source, stepIndex, steps])

  useEffect(() => {
    if (!steps) {
      setSequenceXt(null)
      return
    }
    const frames = steps.filter(
      (step): step is Step & { frame: SimFrame & { ball: Ball } } => step.frame.ball != null,
    )
    const controller = new AbortController()
    Promise.all(
      frames.map((step) =>
        scoreFrame({ ...step.frame, ball: step.frame.ball }, attackingSide, controller.signal).then((body) => ({
          x: step.index === 0 ? 0 : alongIteration(step.index - 1),
          iteration: step.index === 0 ? 0 : Math.ceil(step.index / 2),
          kind: (step.index === 0 ? 'start' : step.actor === attackingSide ? 'attack' : 'defend') as SequencePoint['kind'],
          xt: body.total,
        })),
      ),
    )
      .then((scored) => {
        if (!controller.signal.aborted) setSequenceXt(scored)
      })
      .catch((caught: unknown) => {
        if (aborted(caught, controller.signal)) return
        setError(caught instanceof Error ? caught.message : 'Could not score this sequence.')
      })
    return () => controller.abort()
  }, [attackingSide, steps])

  useEffect(() => {
    if (!dashboardOpen) return
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setDashboardOpen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [dashboardOpen])

  const trackingFrame = extracted?.frame ?? null
  const sequenceFrame = steps?.[stepIndex]?.frame ?? null
  const shown: SimFrame | null = source === 'sequence' ? sequenceFrame : trackingFrame
  const pitch = shown
    ? { length: shown.pitch_length, width: shown.pitch_width }
    : { length: 105, width: 68 }
  const marker = game?.markers.find((item) => item.frameId === extracted?.frameId)
  const title =
    source === 'sequence' && steps
      ? `Step ${stepIndex} · ${actorLabel(steps[stepIndex]?.actor ?? null, attackingSide)}`
      : marker
        ? `${marker.label} · ${extracted?.clock ?? ''}`
        : extracted
          ? `Frame ${extracted.frameId}${extracted.clock ? ` · ${extracted.clock}` : ''}`
          : 'Pitch'
  const atLastFrame = extracted?.nextFrameId == null
  const objective = score?.total ?? null
  sceneRef.current = { source, stepIndex, pitch }

  return (
    <main className="page">
      <aside className="panel">
        <header className="panel-brand">
          <h1>footMARL</h1>
          <label className="field">
            <span>Game</span>
            <select
              value={gameId ?? ''}
              disabled={games.length === 0}
              onChange={(event) => setGameId(event.target.value)}
            >
              {games.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label}
                </option>
              ))}
            </select>
            {games.length === 0 && !error ? <p className="hint">Loading games…</p> : null}
          </label>
        </header>

        <section className="panel-section" aria-label="Frame">
          <div className="section-head">
            <h2>Frame</h2>
          </div>
          <div className="field">
            <span id="frame-label">
              Frame
              {game ? ` · ${game.minFrame}–${game.maxFrame}` : ''}
              {loadingFrame ? ' · loading' : ''}
            </span>
            <div className="frame-inputs">
              <button
                type="button"
                className="icon-btn"
                aria-label={playingFrame ? 'Pause frames' : 'Play frames'}
                aria-pressed={playingFrame}
                disabled={!game || atLastFrame && !playingFrame}
                onClick={() => {
                  setPlayingSequence(false)
                  setSource('tracking')
                  setPlayingFrame((current) => !current)
                }}
              >
                {playingFrame ? 'Pause' : 'Play'}
              </button>
              <input
                type="number"
                inputMode="numeric"
                aria-labelledby="frame-label"
                min={game?.minFrame}
                max={game?.maxFrame}
                disabled={!game}
                value={frameText}
                onFocus={() => {
                  frameFocused.current = true
                  setPlayingFrame(false)
                }}
                onBlur={(event) => {
                  frameFocused.current = false
                  commitFrameText(event.currentTarget.value)
                }}
                onKeyDown={(event) => {
                  if (event.key === 'Enter') {
                    commitFrameText(event.currentTarget.value)
                    event.currentTarget.blur()
                  }
                }}
                onChange={(event) => setFrameText(event.target.value)}
              />
              <input
                type="range"
                aria-labelledby="frame-label"
                min={game?.minFrame ?? 0}
                max={game?.maxFrame ?? 0}
                disabled={!game}
                value={frameId ?? game?.defaultFrameId ?? 0}
                onChange={(event) => {
                  setPlayingFrame(false)
                  const next = Number(event.target.value)
                  setFrameText(String(next))
                  showTracking(next)
                }}
              />
            </div>
          </div>
        </section>

        <section className="panel-section" aria-label="Experiments">
          <div className="section-head">
            <h2>Experiments</h2>
          </div>
          <p className="hint">
            {experimentCount(plan)} {experimentCount(plan) === 1 ? 'experiment' : 'experiments'} ·{' '}
            {plannedTurns(plan).length === 1
              ? `${plannedTurns(plan)[0]} adversarial ${plannedTurns(plan)[0] === 1 ? 'iteration' : 'iterations'}`
              : `adversarial iterations ${plannedTurns(plan).join(', ')}`}
          </p>
          <button type="button" className="run" onClick={() => setPlanOpen(true)} disabled={!extracted?.frame.ball || !attackingSide}>
            Plan experiments
          </button>
        </section>

        {steps ? (
          <section className="panel-section" aria-label="Sequence">
            <div className="section-head">
              <h2>Sequence</h2>
            </div>
            <div className="frame-inputs">
              <button
                type="button"
                className="icon-btn"
                aria-label={playingSequence ? 'Pause sequence' : 'Play sequence'}
                aria-pressed={playingSequence}
                onClick={() => {
                  setPlayingFrame(false)
                  setSource('sequence')
                  if (!playingSequence && steps && stepIndex >= steps.length - 1) setStepIndex(0)
                  setPlayingSequence((current) => !current)
                }}
              >
                {playingSequence ? 'Pause' : 'Play'}
              </button>
              <button type="button" className="icon-btn" onClick={() => setDashboardOpen(true)}>
                Dashboard
              </button>
              <input
                type="range"
                aria-label="Simulation step"
                min={0}
                max={Math.max(steps.length - 1, 0)}
                value={stepIndex}
                onChange={(event) => {
                  setPlayingSequence(false)
                  setSource('sequence')
                  setStepIndex(Number(event.target.value))
                }}
              />
            </div>
            <p className="hint">
              Step {stepIndex} of {steps.length - 1} · {actorLabel(steps[stepIndex]?.actor ?? null, attackingSide)}
            </p>
          </section>
        ) : null}

        {score ? (
          <section className="panel-section" aria-label="Objective">
            <div className="section-head">
              <h2>Components</h2>
            </div>
            <p className="hint">
              Shot quality is raw xT. Defensive pressure is weighted at −0.1. Pitch control is positive when the
              defence holds the dangerous space, and it is subtracted.
            </p>
            <div className="objective-parts">
              <p className="stat is-shot">
                <span>Shot quality</span>
                <strong>{score.shot.toFixed(3)}</strong>
              </p>
              <p className="stat is-pressure">
                <span>Defensive pressure</span>
                <strong>{score.pressure.toFixed(3)}</strong>
              </p>
              <p className="stat is-pitch">
                <span>Pitch control</span>
                <strong>{score.pitch.toFixed(3)}</strong>
              </p>
              <p className="stat stat-sum">
                <span>Sum</span>
                <strong>{score.total.toFixed(3)}</strong>
              </p>
            </div>
            <div className="component-scroll">
              <table className="components">
                <thead>
                  <tr>
                    <th>Player</th>
                    <th>xT</th>
                    <th>Goal open</th>
                  </tr>
                </thead>
                <tbody>
                  {[...score.players]
                    .sort((a, b) => b.value - a.value)
                    .map((player) => (
                      <tr key={`${player.side}-${player.id}`} className="is-attack">
                        <td>
                          <span className="swatch attack" />
                          {player.id}
                        </td>
                        <td>{player.xt.toFixed(3)}</td>
                        <td>{player.open.toFixed(3)}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </section>
        ) : null}

        {error ? <p className="status error">{error}</p> : null}
      </aside>

      <section className="stage" aria-label="Pitch">
        <div className="stage-chrome">
          <div className="glass-chip title-chip">
            <h2>{title}</h2>
            <p>
              {source === 'sequence'
                ? 'Agent sequence'
                : extracted?.period
                  ? `Period ${extracted.period}`
                  : 'Tracking'}
            </p>
          </div>
          <div className="chrome-right">
            <div className="glass-chip xfcs-chip" aria-live="polite">
              <span>Objective</span>
              <strong>{objective == null ? '—' : objective.toFixed(3)}</strong>
              <em className="part">
                {score == null ? '—' : objectiveExpression(score)}
              </em>
              {source === 'sequence' && baseline != null && objective != null ? (
                <em className={objective - baseline < 0 ? 'down' : undefined}>
                  {(objective - baseline >= 0 ? '+' : '') + (objective - baseline).toFixed(3)} from start
                </em>
              ) : null}
            </div>
            <label className="player-size glass-chip">
              <span id="player-size-label">Size</span>
              <input
                type="range"
                aria-labelledby="player-size-label"
                min={0.45}
                max={2.2}
                step={0.05}
                value={playerRadius}
                onChange={(event) => setPlayerRadius(Number(event.target.value))}
              />
            </label>
            <ul className="legend glass-chip">
            <li>
              <span className="swatch attack" /> Attack
            </li>
            <li>
              <span className="swatch defend" /> Defence
            </li>
            <li>
              <span className="swatch ball" /> Ball
            </li>
          </ul>
          </div>
        </div>
        <div
          ref={stageRef}
          className={panning ? 'pitch-stage is-panning' : 'pitch-stage'}
          title="Drag to pan. Scroll to zoom. Double-click to reset."
          onPointerDown={onStagePointerDown}
          onDoubleClick={(event) => {
            const target = event.target
            if (target instanceof Element && target.closest('.player-mark, .ball-mark')) return
            commitView(fittedView)
          }}
        >
          <div
            className="pitch-frame"
            style={{
              transform: `translate(calc(-50% + ${pitchView.panX}px), calc(-50% + ${pitchView.panY}px)) scale(${pitchView.zoom})`,
            }}
          >
            <Pitch
              crop="full"
              attackingDirection={attackingDirection}
              preset="green"
              grass={{ type: 'stripes', opacity: 0.35 }}
              ariaLabel={title}
            >
              {() => null}
            </Pitch>
            <svg
              className={draggingId ? 'tracking-overlay is-dragging' : 'tracking-overlay'}
              viewBox={viewBoxValue}
              preserveAspectRatio="xMidYMid meet"
            >
              {shown
                ? trackingMarks({
                    home: shown.home,
                    away: shown.away,
                    ball: shown.ball,
                    pitch,
                    project,
                    playerRadius,
                    draggingId,
                    attackingSide,
                    onPointerDown,
                  })
                : null}
            </svg>
          </div>
        </div>
      </section>
      {dashboardOpen ? (
        <div className="dashboard-backdrop" onClick={() => setDashboardOpen(false)}>
          <div
            className="dashboard-frame"
            role="dialog"
            aria-modal="true"
            aria-labelledby="dashboard-title"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="dashboard-head">
              <h2 id="dashboard-title">Dashboard</h2>
              <button type="button" className="icon-btn" onClick={() => setDashboardOpen(false)}>
                Close
              </button>
            </div>
            <p className="hint">
              Shot quality, minus 0.1 times defensive pressure, minus pitch control. Gold is the attacking team, blue is the defence.
            </p>
            <div className="dashboard-legend">
              <span>
                <i className="chart-key start" /> Start
              </span>
              <span>
                <i className="chart-key attack" /> Attack
              </span>
              <span>
                <i className="chart-key defend" /> Defence
              </span>
            </div>
            {sequenceXt == null ? <p className="hint">Scoring the sequence…</p> : <ObjectiveChart points={sequenceXt} />}
          </div>
        </div>
      ) : null}
      {planOpen && attackingSide && extracted?.frame.ball ? (
        <ExperimentScreen
          plan={plan}
          results={planResults}
          running={planRunning}
          error={planError}
          attacking={attackingSide}
          onPlan={(next) => {
            setPlan(next)
            setPlanResults(null)
          }}
          onClose={() => setPlanOpen(false)}
          onRun={onRunPlan}
          onShow={(next) => {
            showSequence(next)
            setPlanOpen(false)
          }}
        />
      ) : null}
    </main>
  )
}

export default App
