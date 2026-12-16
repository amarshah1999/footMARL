import type { AgentConfig } from './plan'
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

export function runExperiments(
  body: {
    frame: NonNullable<ExtractedFrame['frame']> & { attacking?: Side | null }
    experiments: {
      attack: AgentConfig
      defence: AgentConfig
      rounds: number
    }[]
  },
  signal?: AbortSignal,
) {
  return fetchJson<{ experiments: ExperimentResult[] }>('/api/experiments', signal, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

export type ExperimentResult = {
  index: number
  attack: AgentConfig
  defence: AgentConfig
  rounds: number
  objective: number[]
  final_objective: number
  stopped_early: boolean
  steps: Step[]
}

export type Score = {
  pressure: number
  pitch_control: number
  pressure_weight: number
  pitch_control_weight: number
  total: number
}

export function scoreFrame(
  frame: SimFrame & { ball: Ball },
  attacking: 'home' | 'away',
  signal?: AbortSignal,
) {
  return fetchJson<Score>('/api/score', signal, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...frame, attacking }),
  })
}
