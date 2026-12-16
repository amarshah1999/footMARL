export type Side = 'home' | 'away'

export type Player = {
  id: string
  x: number
  y: number
  vx: number
  vy: number
}

export type Ball = {
  x: number
  y: number
  z: number
}

export type SimFrame = {
  pitch_length: number
  pitch_width: number
  ball: Ball | null
  home: Player[]
  away: Player[]
}

export type GameCatalogItem = {
  id: string
  label: string
  defaultFrameId: number
}

export type GameDetail = GameCatalogItem & {
  date: string
  homeTeam: string
  awayTeam: string
  frameRate: number
  minFrame: number
  maxFrame: number
  pitch: { length: number; width: number }
  periods: { id: number; minFrame: number; maxFrame: number }[]
  markers: { frameId: number; label: string }[]
}

export type ExtractedFrame = {
  gameId: string
  frameId: number
  requestedFrameId: number
  period: number | null
  timestamp: string | null
  clock: string | null
  nextFrameId: number | null
  prevFrameId: number | null
  attackingSide: Side | null
  frame: SimFrame
}

export type Step = {
  index: number
  actor: Side | null
  role: 'attack' | 'defend' | null
  objective: number
  frame: SimFrame
}
