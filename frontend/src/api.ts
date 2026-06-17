const BASE = '/api';

async function fetchJson<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, options);
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  return res.json();
}

export const api = {
  health: () => fetchJson<{ status: string; dataset_events: number; active_events: number }>('/health'),
  stats: () => fetchJson<Record<string, unknown>>('/stats'),
  priorityQueue: () => fetchJson<import('./types').QueueItem[]>('/priority-queue'),
  corridorStress: () => fetchJson<import('./types').CorridorStress[]>('/corridors/stress'),
  junctionRisk: () => fetchJson<import('./types').JunctionRisk[]>('/junctions/risk'),
  getEvent: (id: string) => fetchJson<{ event: import('./types').Event; prediction: import('./types').Prediction }>(`/events/${id}`),
  strategies: (event: Record<string, unknown>) =>
    fetchJson<{ strategies: import('./types').Strategy[]; recommended: string; explanation: string; prediction: import('./types').Prediction }>(
      '/strategies',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(event) }
    ),
  opportunityWindow: (event: Record<string, unknown>) =>
    fetchJson<{ hourly_risk: { hour: number; risk_score: number; level: string }[]; deploy_before_hour: number; recommendation: string }>(
      '/opportunity-window',
      { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(event) }
    ),
  similarEvents: (event: Record<string, unknown>) =>
    fetchJson<import('./types').Event[]>('/similar-events', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(event),
    }),
  memory: (id: string) => fetchJson<Record<string, unknown>>(`/memory/${id}`),
  playbook: (event: Record<string, unknown>) => fetchJson<Record<string, unknown>>('/playbook', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(event),
  }),
  copilot: (question: string, contextEventId?: string) =>
    fetchJson<{ answer: string; data_sources: string[] }>('/copilot', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, context_event_id: contextEventId }),
    }),
  metadata: () => fetchJson<{ corridors: string[]; event_causes: string[]; event_types: string[] }>('/metadata'),
};
