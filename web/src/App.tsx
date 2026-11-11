import { useCallback, useEffect, useRef, useState } from 'react'
import { Pitch, computeViewBox, createPitchProjection } from '@withqwerty/campos-stadia'
import { getFrame, getGame, getRun, listAgents, listGames, startRun } from './api'
import { trackingMarks } from './TrackingMarks'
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
  const [steps, setSteps] = useState<Step[] | null>(null)
  const [stepIndex, setStepIndex] = useState(0)
  const [source, setSource] = useState<PitchSource>('tracking')
  const [playingFrame, setPlayingFrame] = useState(false)
  const [playingSequence, setPlayingSequence] = useState(false)
  const [loadingFrame, setLoadingFrame] = useState(false)
  const [running, setRunning] = useState(false)
  const [playerRadius, setPlayerRadius] = useState(1.15)
  const [error, setError] = useState<string | null>(null)
  const frameFocused = useRef(false)
  const extractedRef = useRef(extracted)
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
              min={1}
              max={200}
              value={iterations}
              onChange={(event) => {
                const next = Number(event.target.value)
                if (Number.isFinite(next)) setIterations(Math.min(200, Math.max(1, Math.round(next))))
              }}
            />
          </label>
          <button type="button" className="run" disabled={running || !extracted?.frame.ball} onClick={onRun}>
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
            <svg className="tracking-overlay" viewBox={viewBoxValue} preserveAspectRatio="xMidYMid meet">
              {shown
                ? trackingMarks({
                    home: shown.home,
                    away: shown.away,
                    ball: shown.ball,
                    pitch,
                    project,
                    playerRadius,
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
