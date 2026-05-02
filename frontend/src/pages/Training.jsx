import { useEffect, useState, useCallback } from 'react'
import {
  LineChart, Line, AreaChart, Area,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
} from 'recharts'
import MetricCard from '../components/MetricCard.jsx'

export default function Training() {
  const [data, setData] = useState(null)
  const [autoRefresh, setAutoRefresh] = useState(false)

  const load = useCallback(() => {
    fetch('/api/training/logs').then(r => r.json()).then(setData)
  }, [])

  useEffect(() => { load() }, [load])

  useEffect(() => {
    if (!autoRefresh) return
    const id = setInterval(load, 5000)
    return () => clearInterval(id)
  }, [autoRefresh, load])

  const entries = data?.entries ?? []
  const last = entries[entries.length - 1] ?? {}

  const avgLast = (key, n = 10) => {
    const slice = entries.slice(-n).map(e => e[key] ?? 0)
    return slice.length ? (slice.reduce((a, b) => a + b, 0) / slice.length).toFixed(3) : '—'
  }

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
        <div>
          <h1 className="page-title">📊 Training Metrics</h1>
          <p className="page-subtitle">Monitor training progress, agent performance, and reward curves.</p>
        </div>
        <label style={{ display: 'flex', alignItems: 'center', gap: '.4rem', cursor: 'pointer', marginTop: '.25rem' }}>
          <input type="checkbox" checked={autoRefresh} onChange={e => setAutoRefresh(e.target.checked)} />
          Auto-refresh (5s)
        </label>
      </div>

      {!data && <div className="loading"><span className="spinner" />Loading...</div>}

      {data && !data.log_file && (
        <div className="alert alert-info">
          No training logs found. Start training with <code>make train</code>.
        </div>
      )}

      {data?.log_file && (
        <div className="alert alert-info">Log: <strong>{data.log_file}</strong></div>
      )}

      {entries.length > 0 && (
        <>
          <div className="metrics-row col-5">
            <MetricCard label="Episodes"       value={last.episode} />
            <MetricCard label="Prosecutor Avg" value={avgLast('prosecutor_reward')} />
            <MetricCard label="Defense Avg"    value={avgLast('defense_reward')} />
            <MetricCard label="Judge Avg"      value={avgLast('judge_reward')} />
            <MetricCard
              label="Judge Accuracy"
              value={last.judge_accuracy != null ? `${(last.judge_accuracy * 100).toFixed(1)}%` : '—'}
            />
          </div>

          <h2 className="section-title">Reward Trends</h2>
          <div className="card">
            <ResponsiveContainer width="100%" height={340}>
              <LineChart data={entries} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="episode" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="prosecutor_reward" name="Prosecutor" stroke="#EF553B" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="defense_reward"    name="Defense"    stroke="#00CC96" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="judge_reward"      name="Judge"      stroke="#AB63FA" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <h2 className="section-title">Judge Accuracy</h2>
          <div className="card">
            <ResponsiveContainer width="100%" height={260}>
              <AreaChart data={entries} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="episode" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Area
                  type="monotone"
                  dataKey="judge_accuracy"
                  name="Accuracy"
                  stroke="#636EFA"
                  fill="rgba(99,110,250,.18)"
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          <h2 className="section-title">Recent Episodes</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Episode</th>
                  <th>Prosecutor</th>
                  <th>Defense</th>
                  <th>Judge</th>
                  <th>Judge Accuracy</th>
                </tr>
              </thead>
              <tbody>
                {[...entries].slice(-10).reverse().map((e, i) => (
                  <tr key={i}>
                    <td>{e.episode}</td>
                    <td>{(e.prosecutor_reward ?? 0).toFixed(3)}</td>
                    <td>{(e.defense_reward ?? 0).toFixed(3)}</td>
                    <td>{(e.judge_reward ?? 0).toFixed(3)}</td>
                    <td>{e.judge_accuracy != null ? `${(e.judge_accuracy * 100).toFixed(1)}%` : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  )
}
