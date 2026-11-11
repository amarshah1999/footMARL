import type { ExtractedFrame, GameCatalogItem, GameDetail, Step } from './types'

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
    frame: NonNullable<ExtractedFrame['frame']>
  },
  signal?: AbortSignal,
) {
  return fetchJson<{ id: string; steps: number }>('/api/run', signal, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}

export function getRun(runId: string, signal?: AbortSignal) {
  return fetchJson<{ id: string; steps: Step[] }>(`/api/runs/${runId}`, signal)
}
