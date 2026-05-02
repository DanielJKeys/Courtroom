import { useEffect, useState } from 'react'

export default function Inference() {
  const [search, setSearch] = useState('')
  const [cases, setCases] = useState([])
  const [selected, setSelected] = useState(null)
  const [maxTurns, setMaxTurns] = useState(5)
  const [running, setRunning] = useState(false)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [dbError, setDbError] = useState(false)

  useEffect(() => {
    setLoading(true)
    fetch(`/api/cases?per_page=50&search=${encodeURIComponent(search)}`)
      .then(r => r.json())
      .then(d => { setCases(d.cases ?? []); setDbError(false) })
      .catch(() => setDbError(true))
      .finally(() => setLoading(false))
  }, [search])

  const runDebate = () => {
    if (!selected) return
    setRunning(true)
    setResult(null)
    fetch('/api/inference/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ case_id: selected.case_id, max_turns: maxTurns }),
    })
      .then(r => r.json())
      .then(setResult)
      .finally(() => setRunning(false))
  }

  return (
    <div>
      <h1 className="page-title">🤖 Live Inference</h1>
      <p className="page-subtitle">
        Run the three agents on a case and watch them debate.
        (Using stub agents — load trained models for real LLMs.)
      </p>

      {dbError && (
        <div className="alert alert-error">
          Database not found. Run <code>make data</code> to download cases.
        </div>
      )}

      <h2 className="section-title">Select a Case</h2>
      <div className="card">
        <div className="form-group">
          <label className="form-label">Search</label>
          <input
            className="form-control"
            placeholder="Search by title or case ID..."
            value={search}
            onChange={e => { setSearch(e.target.value); setSelected(null); setResult(null) }}
          />
        </div>

        {loading && <div style={{ color: 'var(--text-muted)', fontSize: '.875rem' }}><span className="spinner" />Loading cases...</div>}

        {!loading && cases.length > 0 && (
          <div className="form-group" style={{ marginBottom: 0 }}>
            <label className="form-label">Case</label>
            <select
              className="form-control"
              value={selected?.case_id ?? ''}
              onChange={e => {
                setSelected(cases.find(c => c.case_id === e.target.value) ?? null)
                setResult(null)
              }}
            >
              <option value="">— Choose a case —</option>
              {cases.map(c => (
                <option key={c.case_id} value={c.case_id}>
                  {c.title} ({c.case_id.slice(0, 8)}…)
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {selected && (
        <>
          <h2 className="section-title">Case Details</h2>
          <div className="card">
            <div className="metrics-row col-4" style={{ marginBottom: selected.facts_summary ? '1rem' : 0 }}>
              <div className="metric-card">
                <div className="metric-label">Domain</div>
                <div className="metric-value" style={{ fontSize: '1rem' }}>{selected.domain}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Outcome</div>
                <div className="metric-value" style={{ fontSize: '1rem' }}>{selected.actual_outcome?.replace(/_/g, ' ')}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Year</div>
                <div className="metric-value" style={{ fontSize: '1rem' }}>{selected.year ?? 'N/A'}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Court</div>
                <div className="metric-value" style={{ fontSize: '.85rem' }}>{selected.court || 'N/A'}</div>
              </div>
            </div>
            {selected.facts_summary && (
              <div>
                <div className="form-label">Facts Summary</div>
                <div className="facts-text">{selected.facts_summary}</div>
              </div>
            )}
          </div>

          <h2 className="section-title">Run Debate</h2>
          <div className="card" style={{ display: 'flex', alignItems: 'center', gap: '2rem', flexWrap: 'wrap' }}>
            <div style={{ minWidth: '220px' }}>
              <div className="form-label">Max turns: {maxTurns}</div>
              <input
                type="range"
                min={2} max={20} value={maxTurns}
                onChange={e => setMaxTurns(Number(e.target.value))}
                style={{ width: '100%' }}
              />
            </div>
            <button className="btn btn-primary" onClick={runDebate} disabled={running}>
              {running ? <><span className="spinner" />Running…</> : '▶ Start Debate'}
            </button>
          </div>

          {result && (
            <>
              <h2 className="section-title">Debate Transcript</h2>
              {result.turns.map((turn, i) => (
                <div key={i} className={`debate-turn ${turn.agent}`}>
                  <div className="debate-turn-label">{turn.agent}</div>
                  {turn.text}
                </div>
              ))}

              <div className="debate-turn judge" style={{ marginTop: '1rem' }}>
                <div className="debate-turn-label">Judge's Ruling</div>
                <strong style={{ fontSize: '1.05rem' }}>{result.verdict.toUpperCase()}</strong>
              </div>

              <h2 className="section-title">Verdict Analysis</h2>
              <div className={`alert ${result.is_correct ? 'alert-success' : 'alert-error'}`}>
                {result.is_correct
                  ? '✅ Judge predicted correctly!'
                  : `❌ Judge was incorrect. Actual outcome: ${result.actual_outcome?.replace(/_/g, ' ')}`}
              </div>
            </>
          )}
        </>
      )}
    </div>
  )
}
