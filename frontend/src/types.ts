export interface Event {
  id: string;
  event_type: string;
  event_cause: string;
  corridor: string;
  zone: string;
  junction?: string | null;
  priority: string;
  status: string;
  requires_road_closure?: boolean;
  address?: string | null;
  description?: string | null;
  latitude?: number | null;
  longitude?: number | null;
  start_datetime: string;
  severity_score: number;
  resolution_minutes?: number | null;
  hour: number;
}

export interface QueueItem extends Event {
  attention_score: number;
  impact_category: string;
  queue_rank: number;
}

export interface CorridorStress {
  corridor: string;
  stress_index: number;
  active_events: number;
  avg_severity: number;
  rank: number;
  predicted_impact_duration_min: number;
}

export interface JunctionRisk {
  junction: string;
  risk_score: number;
  corridor: string;
  rank: number;
  active_events: number;
}

export interface Prediction {
  severity_score: number;
  congestion_risk_score: number;
  impact_category: string;
  predicted_priority: string;
  predicted_duration_min: number;
  reasoning: Record<string, number>;
}

export interface Strategy {
  name: string;
  officers: number;
  barricades: number;
  diversion: boolean;
  expected_risk_pct: number;
  expected_duration_min: number;
}
