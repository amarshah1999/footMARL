import type { AlgoPayload } from './plan'
import type { Ball, ExtractedFrame, GameCatalogItem, GameDetail, Side, SimFrame, Step } from './types'

async function fetchJson<T>(url: string, signal?: AbortSignal, init?: RequestInit): Promise<T> {
  const response = await fetch(url, { ...init, signal })
  if (!response.ok) {
    let detail = response.statusText
    try {
      const body = (await response.json()) as { detail?: unknown }
      if (typeof body.detail === 'string') detail = body.detail
      else if (body.detail != null) detail = JSON.stringify(body.detail)
    } catch {
      // keep statusText
    }
    throw new Error(detail || `Request failed (${response.status})`)
  }
  return response.json() as Promise<T>
}

export function listGames(signal?: AbortSignal) {
  return fetchJson<GameCatalogItem[]>('/api/games', signal)
}

export function getGame(gameId: string, signal?: AbortSignal) {
  return fetchJson<GameDetail>(`/api/games/${gameId}`, signal)
}

export function getFrame(gameId: string, frameId: number, signal?: AbortSignal) {
  return fetchJson<ExtractedFrame>(`/api/games/${gameId}/frames/${frameId}`, signal)
}

export function listAgents(signal?: AbortSignal) {
  return fetchJson<{ agents: string[] }>('/api/agents', signal)
}

export function startRun(
  body: {
    home_agent: string
    away_agent: string
    iterations: number
    frame: NonNullable<ExtractedFrame['frame']> & { attacking?: Side | null }
  },
  signal?: AbortSignal,
) {
  return fetchJson<{ id: string; steps: number }>('/api/run', signal, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

export function startPlan(
  body: {
    frame: NonNullable<ExtractedFrame['frame']> & { attacking?: Side | null }
    experiments: {
      attack: AlgoPayload
      defence: AlgoPayload
      iterations: number
    }[]
  },
  signal?: AbortSignal,
) {
  return fetchJson<{ experiments: PlanExperiment[] }>('/api/plan', signal, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

export type PlanExperiment = {
  index: number
  attack: AlgoPayload
  defence: AlgoPayload
  iterations: number
  xt: number[]
  final_xt: number
  steps: Step[]
}

export function getRun(runId: string, signal?: AbortSignal) {
  return fetchJson<{ id: string; steps: Step[] }>(`/api/runs/${runId}`, signal)
}

export type XtPlayer = {
  side: 'home' | 'away'
  id: string
  attack: boolean
  xt: number
  open: number
  value: number
}

export type XtScore = {
  shot: number
  pressure: number
  weight: number
  pitch: number
  pitch_weight: number
  total: number
  players: XtPlayer[]
}

export function scoreFrame(
  frame: SimFrame & { ball: Ball },
  attacking: 'home' | 'away' | null,
  signal?: AbortSignal,
) {
  return fetchJson<XtScore>('/api/xt', signal, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...frame, attacking }),
  })
}
