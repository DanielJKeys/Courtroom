import { useEffect, useState } from 'react'

const DOMAINS = [
  'criminal','civil','constitutional','tort','contract','property',
  'family','administrative','labor','immigration','intellectual_property','tax','bankruptcy','other',
]
const OUTCOMES = ['prosecution_wins', 'defense_wins', 'mixed', 'unknown']

export default function CaseBrowser() {
  const [cases, setCases] = useState([])
  const [total, setTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [perPage, setPerPage] = useState(25)
  const [search, setSearch] = useState('')
  const [domain, setDomain] = useState('')
  const [outcome, setOutcome] = useState('')
  const [split, setSplit] = useState('all')
  const [loading, setLoading] = useState(false)
  const [expanded, setExpanded] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    setLoading(true)
    const params = new URLSearchParams({ search, domain, outcome, split, page, per_page: perPage })
    fetch(`/api/cases?${params}`)
      .then(r => r.json())
      .then(d => { setCases(d.cases ?? []); setTotal(d.total ?? 0); setError(null) })
      .catch(() => setError('Could not load cases. Is the backend running?'))
      .finally(() => setLoading(false))
  }, [search, domain, outcome, split, page, perPage])

  const totalPages = Math.ceil(total / perPage)

  const outcomeBadge = (v) => {
    const map = { prosecution_wins: 'badge-prosecution_wins', defense_wins: 'badge-defense_wins', mixed: 'badge-mixed', unknown: 'badge-unknown' }
    return `badge ${map[v] ?? 'badge-default'}`
  }

  return (
    <div>
      <h1 className="page-title">📁 Case Browser</h1>
      <p className="page-subtitle">Explore and filter the training database.</p>

      {error && <div className="alert alert-error">{error}</div>}

      <div className="card">
        <div className="filters-row col-4">
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Search</label>
            <input className="form-control" placeholder="Title or ID…" value={search} onChange={e => { setSearch(e.target.value); setPage(1) }} />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Domain</label>
            <select className="form-control" value={domain} onChange={e => { setDomain(e.target.value); setPage(1) }}>
              <option value="">All domains</option>
              {DOMAINS.map(d => <option key={d} value={d}>{d.replace(/_/g, ' ')}</option>)}
            </select>
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Outcome</label>
            <select className="form-control" value={outcome} onChange={e => { setOutcome(e.target.value); setPage(1) }}>
              <option value="">All outcomes</option>
              {OUTCOMES.map(o => <option key={o} value={o}>{o.replace(/_/g, ' ')}</option>)}
            </select>
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Split</label>
            <select className="form-control" value={split} onChange={e => { setSplit(e.target.value); setPage(1) }}>
              <option value="all">All</option>
              <option value="train">Train</option>
              <option value="eval">Eval</option>
            </select>
          </div>
        </div>
      </div>

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '.75rem' }}>
        <span style={{ color: 'var(--text-muted)', fontSize: '.875rem' }}>
          {loading ? <><span className="spinner" />Loading…</> : `${total.toLocaleString()} cases`}
        </span>
        <select className="form-control" style={{ width: 'auto' }} value={perPage} onChange={e => { setPerPage(Number(e.target.value)); setPage(1) }}>
          {[10, 25, 50, 100].map(n => <option key={n} value={n}>{n} per page</option>)}
        </select>
      </div>

      {cases.map(c => (
        <div key={c.case_id} className="case-card">
          <div className="case-card-header" onClick={() => setExpanded(expanded === c.case_id ? null : c.case_id)}>
            <span className="case-card-title">{c.title}</span>
            <span className={outcomeBadge(c.actual_outcome)}>{c.actual_outcome?.replace(/_/g, ' ')}</span>
            <span className="badge badge-default">{c.domain}</span>
            <span style={{ color: 'var(--text-muted)', fontSize: '.72rem', whiteSpace: 'nowrap' }}>{c.case_id.slice(0, 8)}…</span>
            <span style={{ color: 'var(--text-muted)', fontSize: '.75rem' }}>{expanded === c.case_id ? '▲' : '▼'}</span>
          </div>

          {expanded === c.case_id && (
            <div className="case-card-body">
              <div className="case-meta-grid">
                <div className="case-meta-item"><label>Domain</label><span>{c.domain}</span></div>
                <div className="case-meta-item"><label>Outcome</label><span>{c.actual_outcome?.replace(/_/g, ' ')}</span></div>
                <div className="case-meta-item"><label>Court</label><span>{c.court || 'N/A'}</span></div>
                <div className="case-meta-item"><label>Year</label><span>{c.year ?? 'N/A'}</span></div>
                <div className="case-meta-item"><label>Usable</label><span>{c.is_usable ? '✅ Yes' : '❌ No'}</span></div>
              </div>
              {c.facts_summary && (
                <div>
                  <div className="form-label" style={{ marginBottom: '.25rem' }}>Facts Summary</div>
                  <div className="facts-text">
                    {c.facts_summary.length > 500 ? c.facts_summary.slice(0, 500) + '…' : c.facts_summary}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      ))}

      {totalPages > 1 && (
        <div className="pagination">
          <button className="btn btn-outline" onClick={() => setPage(1)} disabled={page === 1}>«</button>
          <button className="btn btn-outline" onClick={() => setPage(p => p - 1)} disabled={page === 1}>‹</button>
          <span style={{ padding: '0 .5rem', color: 'var(--text-muted)', fontSize: '.875rem' }}>
            Page {page} of {totalPages}
          </span>
          <button className="btn btn-outline" onClick={() => setPage(p => p + 1)} disabled={page === totalPages}>›</button>
          <button className="btn btn-outline" onClick={() => setPage(totalPages)} disabled={page === totalPages}>»</button>
        </div>
      )}
    </div>
  )
}
