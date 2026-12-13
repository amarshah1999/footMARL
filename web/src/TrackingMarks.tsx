import type { MouseEvent, PointerEvent } from 'react'
import type { ProjectFn } from '@withqwerty/campos-stadia'
import { metresToCampos } from './coords'
import type { Ball, Player, Side } from './types'

const TEAM_COLOURS: Record<Side, string> = {
  home: '#f6c945',
  away: '#7eb6ff',
}

const ROLE_COLOURS = {
  attack: '#f6c945',
  defend: '#7eb6ff',
}

const VELOCITY_SECONDS = 1
const DEFAULT_PLAYER_RADIUS = 1.15
const BALL_RADIUS = 0.7
const BALL_HIT_RADIUS = 2.2

export const BALL_DRAG_ID = 'ball'

export function playerDragId(side: Side, id: string) {
  return `${side}:${id}`
}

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
  draggingId = null,
  attackingSide = null,
  onPointerDown,
  onPointerMove,
  onPointerUp,
}: {
  home: Player[]
  away: Player[]
  ball: Ball | null
  pitch: { length: number; width: number }
  project: ProjectFn
  playerRadius?: number
  draggingId?: string | null
  attackingSide?: Side | null
  onPointerDown?: (markId: string, event: PointerEvent<SVGGElement> | MouseEvent<SVGGElement>) => void
  onPointerMove?: (event: PointerEvent<SVGGElement>) => void
  onPointerUp?: (event: PointerEvent<SVGGElement>) => void
}) {
  const scale = playerRadius / DEFAULT_PLAYER_RADIUS
  const fontSize = 1.35 * scale
  const strokeWidth = 0.28 * scale
  const hitRadius = Math.max(playerRadius * 1.8, 2.2)
  const players = [
    ...home.map((player) => ({ player, side: 'home' as const })),
    ...away.map((player) => ({ player, side: 'away' as const })),
  ]
  const ordered = draggingId
    ? [
        ...players.filter(({ player, side }) => playerDragId(side, player.id) !== draggingId),
        ...players.filter(({ player, side }) => playerDragId(side, player.id) === draggingId),
      ]
    : players
  const marks = ordered.map(({ player, side }) => {
    const markId = playerDragId(side, player.id)
    const campos = metresToCampos(player.x, player.y, pitch)
    const point = project(campos.x, campos.y)
    const end = velocityEnd(player, campos, pitch)
    const endPoint = end ? project(end.x, end.y) : null
    const colour = attackingSide
      ? side === attackingSide
        ? ROLE_COLOURS.attack
        : ROLE_COLOURS.defend
      : TEAM_COLOURS[side]
    const dragging = markId === draggingId
    return (
      <g
        key={markId}
        className={dragging ? 'player-mark is-dragging' : 'player-mark'}
        role="button"
        aria-label={`${attackingSide == null ? side : side === attackingSide ? 'attack' : 'defence'} ${player.id}`}
        onPointerDown={onPointerDown ? (event) => onPointerDown(markId, event) : undefined}
        onMouseDown={onPointerDown ? (event) => onPointerDown(markId, event) : undefined}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      >
        <circle cx={point.x} cy={point.y} r={hitRadius} fill="transparent" />
        {endPoint ? (
          <line
            x1={point.x}
            y1={point.y}
            x2={endPoint.x}
            y2={endPoint.y}
            stroke={colour}
            strokeWidth={0.35 * scale}
            strokeLinecap="round"
            pointerEvents="none"
          />
        ) : null}
        <circle
          cx={point.x}
          cy={point.y}
          r={playerRadius}
          fill={colour}
          stroke="#101410"
          strokeWidth={strokeWidth}
          pointerEvents="none"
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
          pointerEvents="none"
        >
          {player.id}
        </text>
      </g>
    )
  })

  if (!ball) return marks
  const ballCampos = metresToCampos(ball.x, ball.y, pitch)
  const ballPoint = project(ballCampos.x, ballCampos.y)
  const draggingBall = draggingId === BALL_DRAG_ID
  const ballMark = (
    <g
      key="ball"
      className={draggingBall ? 'ball-mark is-dragging' : 'ball-mark'}
      role="button"
      aria-label="Ball"
      onPointerDown={onPointerDown ? (event) => onPointerDown(BALL_DRAG_ID, event) : undefined}
      onMouseDown={onPointerDown ? (event) => onPointerDown(BALL_DRAG_ID, event) : undefined}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
    >
      <circle cx={ballPoint.x} cy={ballPoint.y} r={BALL_HIT_RADIUS} fill="transparent" />
      <circle
        cx={ballPoint.x}
        cy={ballPoint.y}
        r={BALL_RADIUS}
        fill="#f8faf8"
        stroke="#101410"
        strokeWidth={0.25}
        pointerEvents="none"
      />
    </g>
  )

  if (draggingId && draggingId !== BALL_DRAG_ID && marks.length > 0) {
    const dragMark = marks[marks.length - 1]
    return [...marks.slice(0, -1), ballMark, dragMark]
  }
  return [...marks, ballMark]
}
