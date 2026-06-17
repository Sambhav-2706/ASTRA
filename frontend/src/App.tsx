import { useEffect, useState, useCallback } from 'react';
import { MapContainer, TileLayer, CircleMarker, Popup } from 'react-leaflet';
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, LineChart, Line,
} from 'recharts';
import { api } from './api';
import type { QueueItem, CorridorStress, JunctionRisk, Event, Prediction, Strategy } from './types';

const IMPACT_COLORS: Record<string, string> = {
  Critical: '#ef4444',
  High: '#f97316',
  Medium: '#eab308',
  Low: '#22c55e',
};

function Badge({ label, color }: { label: string; color: string }) {
  return (
    <span className="px-2 py-0.5 rounded text-xs font-semibold" style={{ background: color + '22', color, border: `1px solid ${color}44` }}>
      {label}
    </span>
  );
}

function StatCard({ title, value, sub }: { title: string; value: string | number; sub?: string }) {
  return (
    <div className="bg-astra-card border border-astra-border rounded-lg p-4">
      <div className="text-gray-400 text-sm">{title}</div>
      <div className="text-2xl font-bold mt-1">{value}</div>
      {sub && <div className="text-xs text-gray-500 mt-1">{sub}</div>}
    </div>
  );
}

export default function App() {
  const [queue, setQueue] = useState<QueueItem[]>([]);
  const [corridors, setCorridors] = useState<CorridorStress[]>([]);
  const [junctions, setJunctions] = useState<JunctionRisk[]>([]);
  const [stats, setStats] = useState<Record<string, unknown>>({});
  const [health, setHealth] = useState({ dataset_events: 0, active_events: 0 });
  const [selected, setSelected] = useState<QueueItem | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [strategies, setStrategies] = useState<Strategy[]>([]);
  const [recommended, setRecommended] = useState('');
  const [strategyExplanation, setStrategyExplanation] = useState('');
  const [hourlyRisk, setHourlyRisk] = useState<{ hour: number; risk_score: number; level: string }[]>([]);
  const [deployBefore, setDeployBefore] = useState(0);
  const [opportunityText, setOpportunityText] = useState('');
  const [similar, setSimilar] = useState<Event[]>([]);
  const [memory, setMemory] = useState<Record<string, unknown> | null>(null);
  const [copilotQ, setCopilotQ] = useState('');
  const [copilotA, setCopilotA] = useState('');
  const [loading, setLoading] = useState(true);
  const [tab, setTab] = useState<'overview' | 'strategies' | 'memory' | 'copilot'>('overview');

  const loadDashboard = useCallback(async () => {
    try {
      const [h, s, q, c, j] = await Promise.all([
        api.health(), api.stats(), api.priorityQueue(), api.corridorStress(), api.junctionRisk(),
      ]);
      setHealth(h);
      setStats(s);
      setQueue(q);
      setCorridors(c.slice(0, 10));
      setJunctions(j.slice(0, 8));
      if (q.length && !selected) setSelected(q[0]);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  }, [selected]);

  const loadEventDetail = useCallback(async (event: QueueItem) => {
    const eventPayload = {
      event_type: event.event_type,
      event_cause: event.event_cause,
      corridor: event.corridor,
      zone: event.zone,
      junction: event.junction || 'unknown',
      requires_road_closure: event.requires_road_closure || false,
      hour: event.hour,
      id: event.id,
    };
    try {
      const [detail, strat, opp, sim, mem] = await Promise.all([
        api.getEvent(event.id),
        api.strategies(eventPayload),
        api.opportunityWindow(eventPayload),
        api.similarEvents(eventPayload),
        api.memory(event.id),
      ]);
      setPrediction(detail.prediction);
      setStrategies(strat.strategies);
      setRecommended(strat.recommended);
      setStrategyExplanation(strat.explanation);
      setHourlyRisk(opp.hourly_risk);
      setDeployBefore(opp.deploy_before_hour);
      setOpportunityText(opp.recommendation);
      setSimilar(sim as Event[]);
      setMemory(mem);
    } catch (e) {
      console.error(e);
    }
  }, []);

  useEffect(() => { loadDashboard(); }, [loadDashboard]);
  useEffect(() => { if (selected) loadEventDetail(selected); }, [selected, loadEventDetail]);

  const askCopilot = async () => {
    if (!copilotQ.trim()) return;
    const res = await api.copilot(copilotQ, selected?.id);
    setCopilotA(res.answer);
  };

  const mapEvents = queue.filter(e => e.latitude && e.longitude).slice(0, 50);

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <div className="text-center">
          <div className="text-2xl font-bold text-blue-400">ASTRA</div>
          <div className="text-gray-400 mt-2">Loading real event data & ML models...</div>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen">
      {/* Header */}
      <header className="border-b border-astra-border bg-astra-card/80 backdrop-blur sticky top-0 z-50">
        <div className="max-w-[1600px] mx-auto px-4 py-3 flex items-center justify-between">
          <div>
            <h1 className="text-xl font-bold text-blue-400">ASTRA</h1>
            <p className="text-xs text-gray-500">AI Strategic Traffic Response & Analysis — Bengaluru Command Center</p>
          </div>
          <div className="flex items-center gap-4 text-sm">
            <span className="text-gray-400">{health.dataset_events.toLocaleString()} events in dataset</span>
            <Badge label={`${health.active_events} Active`} color="#3b82f6" />
            <span className="w-2 h-2 rounded-full bg-green-500 animate-pulse" title="Live" />
          </div>
        </div>
      </header>

      <main className="max-w-[1600px] mx-auto px-4 py-4 grid grid-cols-12 gap-4">
        {/* Left: Priority Queue */}
        <section className="col-span-12 lg:col-span-3 space-y-4">
          <div className="bg-astra-card border border-astra-border rounded-lg p-4">
            <h2 className="font-semibold text-sm text-gray-300 mb-3">City Attention Optimizer — Priority Queue</h2>
            <div className="space-y-2 max-h-[420px] overflow-y-auto">
              {queue.slice(0, 15).map(item => (
                <button
                  key={item.id}
                  onClick={() => setSelected(item)}
                  className={`w-full text-left p-3 rounded-lg border transition ${
                    selected?.id === item.id ? 'border-blue-500 bg-blue-500/10' : 'border-astra-border hover:border-gray-600'
                  }`}
                >
                  <div className="flex justify-between items-start">
                    <span className="text-xs text-gray-500">#{item.queue_rank}</span>
                    <Badge label={item.impact_category} color={IMPACT_COLORS[item.impact_category] || '#6b7280'} />
                  </div>
                  <div className="font-medium text-sm mt-1">{item.event_cause.replace(/_/g, ' ')}</div>
                  <div className="text-xs text-gray-400">{item.corridor}</div>
                  <div className="flex justify-between mt-2 text-xs">
                    <span>Score: {item.attention_score}</span>
                    <span className="text-gray-500">{item.id}</span>
                  </div>
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <StatCard title="Total Events" value={stats.total_events as number} />
            <StatCard title="Avg Resolution" value={`${stats.avg_resolution_min} min`} />
            <StatCard title="High Priority %" value={`${stats.high_priority_pct}%`} />
            <StatCard title="Active Now" value={health.active_events} />
          </div>
        </section>

        {/* Center: Map + Charts */}
        <section className="col-span-12 lg:col-span-6 space-y-4">
          <div className="bg-astra-card border border-astra-border rounded-lg p-4">
            <h2 className="font-semibold text-sm text-gray-300 mb-3">Live Event Map — Real Coordinates from Dataset</h2>
            <div className="h-[280px]">
              <MapContainer center={[12.97, 77.59]} zoom={11} style={{ height: '100%', width: '100%' }}>
                <TileLayer url="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png" attribution="&copy; OSM" />
                {mapEvents.map(e => (
                  <CircleMarker
                    key={e.id}
                    center={[e.latitude!, e.longitude!]}
                    radius={selected?.id === e.id ? 10 : 6}
                    pathOptions={{
                      color: IMPACT_COLORS[e.impact_category] || '#3b82f6',
                      fillColor: IMPACT_COLORS[e.impact_category] || '#3b82f6',
                      fillOpacity: 0.7,
                    }}
                    eventHandlers={{ click: () => setSelected(e) }}
                  >
                    <Popup>
                      <strong>{e.id}</strong><br />
                      {e.event_cause} — {e.corridor}<br />
                      Severity: {e.severity_score}
                    </Popup>
                  </CircleMarker>
                ))}
              </MapContainer>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="bg-astra-card border border-astra-border rounded-lg p-4">
              <h2 className="font-semibold text-sm text-gray-300 mb-3">Corridor Stress Index</h2>
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={corridors} layout="vertical" margin={{ left: 80 }}>
                  <XAxis type="number" domain={[0, 100]} tick={{ fill: '#9ca3af', fontSize: 10 }} />
                  <YAxis type="category" dataKey="corridor" tick={{ fill: '#9ca3af', fontSize: 9 }} width={75} />
                  <Tooltip contentStyle={{ background: '#111827', border: '1px solid #374151' }} />
                  <Bar dataKey="stress_index" radius={4}>
                    {corridors.map((_, i) => (
                      <Cell key={i} fill={i < 3 ? '#ef4444' : '#3b82f6'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="bg-astra-card border border-astra-border rounded-lg p-4">
              <h2 className="font-semibold text-sm text-gray-300 mb-3">Opportunity Window — Hourly Risk</h2>
              {hourlyRisk.length > 0 ? (
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={hourlyRisk}>
                    <XAxis dataKey="hour" tick={{ fill: '#9ca3af', fontSize: 10 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: '#9ca3af', fontSize: 10 }} />
                    <Tooltip contentStyle={{ background: '#111827', border: '1px solid #374151' }} />
                    <Line type="monotone" dataKey="risk_score" stroke="#3b82f6" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-[200px] flex items-center justify-center text-gray-500 text-sm">Select an event</div>
              )}
              {deployBefore > 0 && (
                <p className="text-xs text-yellow-400 mt-2">Deploy before {deployBefore}:00</p>
              )}
            </div>
          </div>
        </section>

        {/* Right: Event Intelligence */}
        <section className="col-span-12 lg:col-span-3 space-y-4">
          {selected && (
            <>
              <div className="bg-astra-card border border-astra-border rounded-lg p-4">
                <div className="flex gap-2 mb-3">
                  {(['overview', 'strategies', 'memory', 'copilot'] as const).map(t => (
                    <button
                      key={t}
                      onClick={() => setTab(t)}
                      className={`px-3 py-1 rounded text-xs ${tab === t ? 'bg-blue-600 text-white' : 'bg-gray-800 text-gray-400'}`}
                    >
                      {t}
                    </button>
                  ))}
                </div>

                {tab === 'overview' && prediction && (
                  <div className="space-y-3">
                    <div>
                      <div className="text-xs text-gray-500">{selected.id}</div>
                      <div className="font-semibold">{selected.event_cause.replace(/_/g, ' ')}</div>
                      <div className="text-sm text-gray-400">{selected.corridor}</div>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <div className="bg-gray-800/50 rounded p-2 text-center">
                        <div className="text-2xl font-bold" style={{ color: IMPACT_COLORS[prediction.impact_category] }}>
                          {prediction.severity_score}%
                        </div>
                        <div className="text-xs text-gray-400">Severity</div>
                      </div>
                      <div className="bg-gray-800/50 rounded p-2 text-center">
                        <div className="text-2xl font-bold text-orange-400">{prediction.congestion_risk_score}%</div>
                        <div className="text-xs text-gray-400">Congestion Risk</div>
                      </div>
                    </div>
                    <div>
                      <div className="text-xs text-gray-400 mb-1">Explainable AI — Reasoning</div>
                      {Object.entries(prediction.reasoning).map(([k, v]) => (
                        <div key={k} className="flex justify-between text-xs py-0.5">
                          <span className="text-gray-400">{k.replace(/_/g, ' ')}</span>
                          <span>{typeof v === 'number' ? v.toFixed(1) : v}</span>
                        </div>
                      ))}
                    </div>
                    <div className="text-xs text-gray-400">
                      Predicted duration: {prediction.predicted_duration_min} min · Priority: {prediction.predicted_priority}
                    </div>
                    {opportunityText && (
                      <div className="text-xs bg-yellow-500/10 border border-yellow-500/30 rounded p-2 text-yellow-200">
                        {opportunityText}
                      </div>
                    )}
                  </div>
                )}

                {tab === 'strategies' && (
                  <div className="space-y-3">
                    <div className="text-xs text-green-400 font-semibold">Recommended: {recommended}</div>
                    <p className="text-xs text-gray-400">{strategyExplanation}</p>
                    {strategies.map(s => (
                      <div
                        key={s.name}
                        className={`p-3 rounded border text-xs ${
                          s.name === recommended ? 'border-green-500 bg-green-500/10' : 'border-astra-border'
                        }`}
                      >
                        <div className="font-semibold">{s.name}</div>
                        <div className="grid grid-cols-2 gap-1 mt-2 text-gray-400">
                          <span>Officers: {s.officers}</span>
                          <span>Barricades: {s.barricades}</span>
                          <span>Risk: {s.expected_risk_pct}%</span>
                          <span>Duration: {s.expected_duration_min}m</span>
                        </div>
                        {s.diversion && <span className="text-yellow-400 mt-1">+ Diversion</span>}
                      </div>
                    ))}
                  </div>
                )}

                {tab === 'memory' && memory && (
                  <div className="space-y-3 text-xs">
                    <div>{memory.what_happened as string}</div>
                    {memory.avg_similar_resolution_min != null && (
                      <div>Avg similar resolution: {memory.avg_similar_resolution_min as number} min</div>
                    )}
                    {(memory.what_worked as string[])?.length > 0 && (
                      <div>
                        <div className="text-green-400 font-semibold mb-1">What worked</div>
                        {(memory.what_worked as string[]).map((w, i) => (
                          <div key={i} className="text-gray-400">{w}</div>
                        ))}
                      </div>
                    )}
                    {(memory.what_failed as string[])?.length > 0 && (
                      <div>
                        <div className="text-red-400 font-semibold mb-1">Slow resolutions</div>
                        {(memory.what_failed as string[]).map((w, i) => <div key={i} className="text-gray-400">{w}</div>)}
                      </div>
                    )}
                    <div className="text-gray-400 font-semibold">Similar events (KNN)</div>
                    {similar.slice(0, 4).map(s => (
                      <div key={s.id} className="border border-astra-border rounded p-2">
                        {s.id}: {s.event_cause} — {s.resolution_minutes ?? '?'} min
                      </div>
                    ))}
                  </div>
                )}

                {tab === 'copilot' && (
                  <div className="space-y-3">
                    <div className="text-xs text-gray-400">Ask about corridors, risk, strategies, similar incidents</div>
                    <input
                      className="w-full bg-gray-800 border border-astra-border rounded px-3 py-2 text-sm"
                      placeholder="Which corridor is most vulnerable?"
                      value={copilotQ}
                      onChange={e => setCopilotQ(e.target.value)}
                      onKeyDown={e => e.key === 'Enter' && askCopilot()}
                    />
                    <button onClick={askCopilot} className="w-full bg-blue-600 hover:bg-blue-500 rounded py-2 text-sm">
                      Ask Copilot
                    </button>
                    {copilotA && (
                      <div className="bg-gray-800/50 rounded p-3 text-xs whitespace-pre-wrap">{copilotA}</div>
                    )}
                  </div>
                )}
              </div>

              <div className="bg-astra-card border border-astra-border rounded-lg p-4">
                <h2 className="font-semibold text-sm text-gray-300 mb-3">Junction Risk Ranking</h2>
                <div className="space-y-2 max-h-[200px] overflow-y-auto">
                  {junctions.map(j => (
                    <div key={j.junction} className="flex justify-between text-xs py-1 border-b border-astra-border">
                      <span className="text-gray-300">#{j.rank} {j.junction}</span>
                      <span style={{ color: j.risk_score > 60 ? '#ef4444' : '#9ca3af' }}>{j.risk_score}</span>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}
        </section>
      </main>

      <footer className="text-center text-xs text-gray-600 py-4 border-t border-astra-border">
        ASTRA Prototype — 100% trained on Astram anonymized event dataset ({health.dataset_events} events).
        Models: XGBoost, Random Forest, KNN. No synthetic data.
      </footer>
    </div>
  );
}
