import type { ProjectFn } from '@withqwerty/campos-stadia'
import { metresToCampos } from './coords'
import type { Ball, Player, Side } from './types'

const TEAM_COLOURS: Record<Side, string> = {
  home: '#f6c945',
  away: '#ff4d6d',
}

const VELOCITY_SECONDS = 1
const DEFAULT_PLAYER_RADIUS = 1.15
const BALL_RADIUS = 0.7

function velocityEnd(
  player: Player,
  origin: { x: number; y: number },
  pitch: { length: number; width: number },
) {
  if (Math.hypot(player.vx, player.vy) < 0.4) return null
  return {
    x: origin.x + ((player.vx * VELOCITY_SECONDS) / pitch.length) * 100,
    y: origin.y + ((player.vy * VELOCITY_SECONDS) / pitch.width) * 100,
  }
}

export function trackingMarks({
  home,
  away,
  ball,
  pitch,
  project,
  playerRadius = DEFAULT_PLAYER_RADIUS,
}: {
  home: Player[]
  away: Player[]
  ball: Ball | null
  pitch: { length: number; width: number }
  project: ProjectFn
  playerRadius?: number
}) {
  const scale = playerRadius / DEFAULT_PLAYER_RADIUS
  const fontSize = 1.35 * scale
  const strokeWidth = 0.28 * scale
  const players = [
    ...home.map((player) => ({ player, side: 'home' as const })),
    ...away.map((player) => ({ player, side: 'away' as const })),
  ]
  const marks = players.map(({ player, side }) => {
    const campos = metresToCampos(player.x, player.y, pitch)
    const point = project(campos.x, campos.y)
    const end = velocityEnd(player, campos, pitch)
    const endPoint = end ? project(end.x, end.y) : null
    const colour = TEAM_COLOURS[side]
    return (
      <g key={`${side}-${player.id}`} className="player-mark">
        {endPoint ? (
          <line
            x1={point.x}
            y1={point.y}
            x2={endPoint.x}
            y2={endPoint.y}
            stroke={colour}
            strokeWidth={0.35 * scale}
            strokeLinecap="round"
          />
        ) : null}
        <circle
          cx={point.x}
          cy={point.y}
          r={playerRadius}
          fill={colour}
          stroke="#101410"
          strokeWidth={strokeWidth}
        />
        <text
          x={point.x}
          y={point.y}
          textAnchor="middle"
          dominantBaseline="central"
          fill="#101410"
          fontSize={fontSize}
          fontWeight={700}
          fontFamily="system-ui, sans-serif"
        >
          {player.id}
        </text>
      </g>
    )
  })

  if (!ball) return marks
  const ballCampos = metresToCampos(ball.x, ball.y, pitch)
  const ballPoint = project(ballCampos.x, ballCampos.y)
  return [
    ...marks,
    <g key="ball" className="ball-mark">
      <circle
        cx={ballPoint.x}
        cy={ballPoint.y}
        r={BALL_RADIUS}
        fill="#f8faf8"
        stroke="#101410"
        strokeWidth={0.25}
      />
    </g>,
  ]
}
