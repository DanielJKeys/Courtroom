import { useEffect, useState } from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
} from 'recharts'

const fmt = (iso) => { try { return new Date(iso).toLocaleString() } catch { return iso } }

export default function Checkpoints() {
  const [data, setData] = useState(null)
  const [tab, setTab] = useState('comparison')
  const [metric, setMetric] = useState('Judge Accuracy')
  const [selectedName, setSelectedName] = useState(null)

  const load = () => fetch('/api/checkpoints').then(r => r.json()).then(setData)
  useEffect(() => { load() }, [])

  const checkpoints = data?.checkpoints ?? []
  const sorted = [...checkpoints].sort((a, b) => (b.episode ?? 0) - (a.episode ?? 0))
  const chronological = [...checkpoints].sort((a, b) => (a.episode ?? 0) - (b.episode ?? 0))
    .map(cp => ({
      ...cp,
      prosecutor_reward: cp.rewards?.prosecutor,
      defense_reward:    cp.rewards?.defense,
      judge_reward:      cp.rewards?.judge,
    }))

  const total      = checkpoints.length
  const totalSize  = checkpoints.reduce((s, cp) => s + (cp.size_mb ?? 0), 0)
  const maxAcc     = total ? Math.max(...checkpoints.map(cp => cp.judge_accuracy ?? 0)) : 0
  const avgAcc     = total ? checkpoints.reduce((s, cp) => s + (cp.judge_accuracy ?? 0), 0) / total : 0
  const latestEp   = total ? Math.max(...checkpoints.map(cp => cp.episode ?? 0)) : 0

  const bestJudge   = checkpoints.find(cp => cp.checkpoint_type === 'best_judge'   || cp.name === 'best_judge')
  const bestRewards = checkpoints.find(cp => cp.checkpoint_type === 'best_rewards' || cp.name === 'best_rewards')

  const tabs = [
    { key: 'comparison', label: '📊 Comparison' },
    { key: 'trends',     label: '📈 Trends' },
    { key: 'best',       label: '🏆 Best Models' },
  ]

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
        <div>
          <h1 className="page-title">🔖 Model Checkpoints</h1>
          <p className="page-subtitle">Compare and manage all saved checkpoints.</p>
        </div>
        <button className="btn btn-outline" onClick={load}>🔄 Refresh</button>
      </div>

      {!data && <div className="loading"><span className="spinner" />Loading…</div>}

      {data && total === 0 && (
        <div className="alert alert-info">No checkpoints found yet. Start training to create checkpoints.</div>
      )}

      {total > 0 && (
        <>
          <div className="metrics-row col-5">
            <div className="metric-card"><div className="metric-label">Checkpoints</div><div className="metric-value">{total}</div></div>
            <div className="metric-card"><div className="metric-label">Total Storage</div><div className="metric-value">{totalSize.toFixed(0)} MB</div></div>
            <div className="metric-card"><div className="metric-label">Max Judge Acc</div><div className="metric-value">{(maxAcc * 100).toFixed(1)}%</div></div>
            <div className="metric-card"><div className="metric-label">Avg Judge Acc</div><div className="metric-value">{(avgAcc * 100).toFixed(1)}%</div></div>
            <div className="metric-card"><div className="metric-label">Latest Episode</div><div className="metric-value">{latestEp}</div></div>
          </div>

          <div style={{ display: 'flex', gap: '.5rem', marginBottom: '1.25rem', borderBottom: '1px solid var(--border)', paddingBottom: '.75rem' }}>
            {tabs.map(t => (
              <button key={t.key} className={`btn ${tab === t.key ? 'btn-primary' : 'btn-outline'}`} onClick={() => setTab(t.key)}>
                {t.label}
              </button>
            ))}
          </div>

          {/* ── Comparison ── */}
          {tab === 'comparison' && (
            <div className="card">
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Name</th><th>Type</th><th>Episode</th><th>Judge Acc</th>
                      <th>Prosecutor</th><th>Defense</th><th>Judge</th><th>Size</th><th>Saved</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sorted.map(cp => (
                      <tr key={cp.name} style={{ cursor: 'pointer' }} onClick={() => setSelectedName(selectedName === cp.name ? null : cp.name)}>
                        <td><code>{cp.name}</code></td>
                        <td>{cp.checkpoint_type ?? 'regular'}</td>
                        <td>{cp.episode ?? '—'}</td>
                        <td>{cp.judge_accuracy != null ? `${(cp.judge_accuracy * 100).toFixed(1)}%` : '—'}</td>
                        <td>{cp.rewards?.prosecutor?.toFixed(3) ?? '—'}</td>
                        <td>{cp.rewards?.defense?.toFixed(3) ?? '—'}</td>
                        <td>{cp.rewards?.judge?.toFixed(3) ?? '—'}</td>
                        <td>{cp.size_mb?.toFixed(1) ?? '—'} MB</td>
                        <td>{fmt(cp.timestamp)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {selectedName && (() => {
                const cp = checkpoints.find(c => c.name === selectedName)
                return cp ? (
                  <div style={{ marginTop: '1rem', background: 'var(--bg)', padding: '1rem', borderRadius: 'var(--radius)' }}>
                    <strong style={{ fontSize: '.875rem' }}>Metadata — {cp.name}</strong>
                    <pre style={{ marginTop: '.5rem', fontSize: '.75rem', whiteSpace: 'pre-wrap', wordBreak: 'break-all' }}>
                      {JSON.stringify(cp, null, 2)}
                    </pre>
                  </div>
                ) : null
              })()}
            </div>
          )}

          {/* ── Trends ── */}
          {tab === 'trends' && (
            <div className="card">
              <div className="form-group">
                <label className="form-label">Metric</label>
                <select className="form-control" style={{ maxWidth: '200px' }} value={metric} onChange={e => setMetric(e.target.value)}>
                  <option>Judge Accuracy</option>
                  <option>Rewards</option>
                </select>
              </div>
              <ResponsiveContainer width="100%" height={380}>
                <LineChart data={chronological} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="episode" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  {metric === 'Judge Accuracy' && (
                    <Line type="monotone" dataKey="judge_accuracy" name="Judge Accuracy" stroke="#1f77b4" dot strokeWidth={2} />
                  )}
                  {metric === 'Rewards' && <>
                    <Line type="monotone" dataKey="prosecutor_reward" name="Prosecutor" stroke="#d62728" dot strokeWidth={2} />
                    <Line type="monotone" dataKey="defense_reward"    name="Defense"    stroke="#2ca02c" dot strokeWidth={2} />
                    <Line type="monotone" dataKey="judge_reward"      name="Judge"      stroke="#9467bd" dot strokeWidth={2} />
                  </>}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}

          {/* ── Best ── */}
          {tab === 'best' && (
            <div className="metrics-row col-2">
              {[
                {
                  label: '🎯 Best Judge Accuracy',
                  cp: bestJudge,
                  value: bestJudge ? `${(bestJudge.judge_accuracy * 100).toFixed(1)}%` : null,
                },
                {
                  label: '💰 Best Reward Average',
                  cp: bestRewards,
                  value: bestRewards
                    ? (Object.values(bestRewards.rewards ?? {}).reduce((a, b) => a + b, 0) / 3).toFixed(3)
                    : null,
                },
              ].map(({ label, cp, value }) => (
                <div key={label} className="card">
                  <h3 style={{ fontSize: '.95rem', marginBottom: '1rem' }}>{label}</h3>
                  {cp ? (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '.6rem' }}>
                      <div className="metric-card"><div className="metric-label">Value</div><div className="metric-value">{value}</div></div>
                      <div className="metric-card"><div className="metric-label">Episode</div><div className="metric-value">{cp.episode ?? '—'}</div></div>
                      <div className="metric-card"><div className="metric-label">Saved</div><div className="metric-value" style={{ fontSize: '.85rem' }}>{fmt(cp.timestamp)}</div></div>
                    </div>
                  ) : (
                    <div className="alert alert-info">Not available yet.</div>
                  )}
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}
