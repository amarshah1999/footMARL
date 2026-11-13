import { useCallback, useEffect, useRef, useState, type MouseEvent, type PointerEvent } from 'react'
import { Pitch, computeViewBox, createPitchProjection } from '@withqwerty/campos-stadia'
import { getFrame, getGame, getRun, listAgents, listGames, scoreFrame, startRun } from './api'
import type { XfcsPlayer } from './api'
import { clientToSvg, svgToMetres } from './coords'
import { BALL_DRAG_ID, trackingMarks } from './TrackingMarks'
import type { ExtractedFrame, GameCatalogItem, GameDetail, Side, SimFrame, Step } from './types'
import './App.css'

const attackingDirection = 'right' as const
const project = createPitchProjection('full', attackingDirection)
const viewBox = computeViewBox('full', attackingDirection)
const viewBoxValue = `${viewBox.minX} ${viewBox.minY} ${viewBox.width} ${viewBox.height}`

type PitchSource = 'tracking' | 'sequence'

function actorLabel(actor: Side | null) {
  if (actor === 'home') return 'home'
  if (actor === 'away') return 'away'
  return 'start'
}

function aborted(caught: unknown, signal: AbortSignal) {
  return signal.aborted || (caught instanceof DOMException && caught.name === 'AbortError')
}

function iterationCount(raw: string) {
  const trimmed = raw.trim()
  if (!/^\d+$/.test(trimmed)) return null
  const parsed = Number(trimmed)
  if (parsed < 1 || parsed > 200) return null
  return parsed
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
  const [agents, setAgents] = useState<string[]>([])
  const [homeAgent, setHomeAgent] = useState('nudge_home')
  const [awayAgent, setAwayAgent] = useState('nudge_away')
  const [iterations, setIterations] = useState(8)
  const [iterationsText, setIterationsText] = useState('8')
  const [draggingId, setDraggingId] = useState<string | null>(null)
  const [steps, setSteps] = useState<Step[] | null>(null)
  const [stepIndex, setStepIndex] = useState(0)
  const [source, setSource] = useState<PitchSource>('tracking')
  const [playingFrame, setPlayingFrame] = useState(false)
  const [playingSequence, setPlayingSequence] = useState(false)
  const [loadingFrame, setLoadingFrame] = useState(false)
  const [running, setRunning] = useState(false)
  const [playerRadius, setPlayerRadius] = useState(1.15)
  const [xfcs, setXfcs] = useState<number | null>(null)
  const [xfcsPlayers, setXfcsPlayers] = useState<XfcsPlayer[] | null>(null)
  const [attackingSide, setAttackingSide] = useState<Side | null>(null)
  const [baseline, setBaseline] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const frameFocused = useRef(false)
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
    const controller = new AbortController()
    listGames(controller.signal)
      .then((catalog) => {
        setGames(catalog)
        if (!catalog[0]) {
          setError('No games are in data/games.')
          return
        }
        setGameId(catalog[0].id)
      })
      .catch((caught: unknown) => {
        if (controller.signal.aborted) return
        setError(caught instanceof Error ? caught.message : 'Could not load games.')
      })
    listAgents(controller.signal)
      .then((body) => {
        setAgents(body.agents)
        if (body.agents.includes('nudge_home')) setHomeAgent('nudge_home')
        if (body.agents.includes('nudge_away')) setAwayAgent('nudge_away')
      })
      .catch((caught: unknown) => {
        if (controller.signal.aborted) return
        setError(
          caught instanceof Error
            ? caught.message
            : 'Could not load agents. Is the API running on port 8000?',
        )
      })
    return () => controller.abort()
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

  const commitIterations = useCallback(
    (raw: string) => {
      const next = iterationCount(raw)
      if (next != null) {
        setIterations(next)
        setIterationsText(String(next))
        return
      }
      const parsed = Number(raw.trim())
      if (Number.isFinite(parsed)) {
        const clamped = Math.min(200, Math.max(1, Math.round(parsed)))
        setIterations(clamped)
        setIterationsText(String(clamped))
        return
      }
      setIterationsText(String(iterations))
    },
    [iterations],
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

  const onRun = useCallback(() => {
    const frame = extracted?.frame
    if (!frame?.ball) {
      setError('This frame has no ball, so it cannot be the start of a run.')
      return
    }
    setPlayingFrame(false)
    setPlayingSequence(false)
    setRunning(true)
    setError(null)
    startRun({
      home_agent: homeAgent,
      away_agent: awayAgent,
      iterations,
      frame: { ...frame, ball: frame.ball },
    })
      .then((created) => getRun(created.id))
      .then((result) => {
        setSteps(result.steps)
        setStepIndex(0)
        setSource('sequence')
      })
      .catch((caught: unknown) => {
        setError(caught instanceof Error ? caught.message : 'The run failed.')
      })
      .finally(() => setRunning(false))
  }, [awayAgent, extracted, homeAgent, iterations])

  useEffect(() => {
    const frame = source === 'sequence' ? steps?.[stepIndex]?.frame : extracted?.frame
    if (!frame?.ball) {
      setXfcs(null)
      setXfcsPlayers(null)
      return
    }
    const controller = new AbortController()
    const markBaseline = source === 'sequence' && stepIndex === 0
    scoreFrame({ ...frame, ball: frame.ball }, attackingSide, controller.signal)
      .then((body) => {
        setXfcs(body.xfcs)
        setXfcsPlayers(body.players)
        if (markBaseline) setBaseline(body.xfcs)
      })
      .catch((caught: unknown) => {
        if (aborted(caught, controller.signal)) return
        setError(caught instanceof Error ? caught.message : 'Could not score this frame.')
      })
    return () => controller.abort()
  }, [attackingSide, extracted, source, stepIndex, steps])

  const trackingFrame = extracted?.frame ?? null
  const sequenceFrame = steps?.[stepIndex]?.frame ?? null
  const shown: SimFrame | null = source === 'sequence' ? sequenceFrame : trackingFrame
  const pitch = shown
    ? { length: shown.pitch_length, width: shown.pitch_width }
    : { length: 105, width: 68 }
  const marker = game?.markers.find((item) => item.frameId === extracted?.frameId)
  const title =
    source === 'sequence' && steps
      ? `Step ${stepIndex} · ${actorLabel(steps[stepIndex]?.actor ?? null)}`
      : marker
        ? `${marker.label} · ${extracted?.clock ?? ''}`
        : extracted
          ? `Frame ${extracted.frameId}${extracted.clock ? ` · ${extracted.clock}` : ''}`
          : 'Pitch'
  const atLastFrame = extracted?.nextFrameId == null
  const attackerContact =
    xfcsPlayers?.reduce((sum, player) => sum + (player.attack ? player.contact : 0), 0) ?? null
  const defenderContact =
    xfcsPlayers?.reduce((sum, player) => sum + (player.attack ? 0 : player.contact), 0) ?? null
  const weightedShot =
    attackerContact != null && xfcs != null && attackerContact > 1e-6 ? xfcs / attackerContact : null
  const rankedPlayers = xfcsPlayers
    ? [...xfcsPlayers].sort((a, b) => Number(b.attack) - Number(a.attack) || b.contact - a.contact)
    : null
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

        <section className="panel-section" aria-label="Agents">
          <div className="section-head">
            <h2>Agents</h2>
          </div>
          <label className="field">
            <span>Home</span>
            <select
              value={homeAgent}
              onChange={(event) => setHomeAgent(event.target.value)}
            >
              {agents.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Away</span>
            <select
              value={awayAgent}
              onChange={(event) => setAwayAgent(event.target.value)}
            >
              {agents.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Iterations</span>
            <input
              type="number"
              inputMode="numeric"
              min={1}
              max={200}
              value={iterationsText}
              onChange={(event) => {
                const raw = event.target.value
                setIterationsText(raw)
                const next = iterationCount(raw)
                if (next != null) setIterations(next)
              }}
              onBlur={(event) => commitIterations(event.currentTarget.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter') event.currentTarget.blur()
              }}
            />
          </label>
          <button
            type="button"
            className="run"
            disabled={running || !extracted?.frame.ball || iterationCount(iterationsText) == null}
            onClick={onRun}
          >
            {running ? 'Running' : 'Run from this frame'}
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
              Step {stepIndex} of {steps.length - 1} · {actorLabel(steps[stepIndex]?.actor ?? null)}
            </p>
          </section>
        ) : null}

        {rankedPlayers ? (
          <section className="panel-section" aria-label="xFCS components">
            <div className="section-head">
              <h2>Components</h2>
            </div>
            <p className="hint">xFCS sums contact × shot over attackers.</p>
            <div className="component-scroll">
              <table className="components">
                <thead>
                  <tr>
                    <th>Player</th>
                    <th>Contact</th>
                    <th>Shot | contact</th>
                  </tr>
                </thead>
                <tbody>
                  {rankedPlayers.map((player) => (
                    <tr key={`${player.side}-${player.id}`} className={player.attack ? 'is-attack' : undefined}>
                      <td>
                        <span className={`swatch ${player.side}`} />
                        {player.id}
                      </td>
                      <td>{player.contact.toFixed(3)}</td>
                      <td>{player.shot == null ? '—' : player.shot.toFixed(3)}</td>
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
              <span>xFCS</span>
              <strong>{xfcs == null ? '—' : xfcs.toFixed(3)}</strong>
              <em className="part">
                {attackerContact == null ? '—' : attackerContact.toFixed(3)} attacker contact
                {defenderContact == null ? '' : ` · ${defenderContact.toFixed(3)} defenders`}
              </em>
              <em className="part">
                {weightedShot == null ? '—' : weightedShot.toFixed(3)} shot | contact
              </em>
              {source === 'sequence' && baseline != null && xfcs != null ? (
                <em className={xfcs - baseline < 0 ? 'down' : undefined}>
                  {(xfcs - baseline >= 0 ? '+' : '') + (xfcs - baseline).toFixed(3)} from start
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
              <span className="swatch home" /> Home
            </li>
            <li>
              <span className="swatch away" /> Away
            </li>
            <li>
              <span className="swatch ball" /> Ball
            </li>
          </ul>
          </div>
        </div>
        <div className="pitch-stage">
          <div className="pitch-frame">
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
                    onPointerDown,
                  })
                : null}
            </svg>
          </div>
        </div>
      </section>
    </main>
  )
}

export default App
