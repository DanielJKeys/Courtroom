import { useEffect, useState } from 'react'
import MetricCard from '../components/MetricCard.jsx'

export default function Home() {
  const [status, setStatus] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetch('/api/status')
      .then(r => r.json())
      .then(setStatus)
      .catch(() => setError('Could not reach the API server. Is it running?'))
  }, [])

  const stats = status?.stats ?? {}

  return (
    <div>
      <h1 className="page-title">⚖️ AI Courtroom Dashboard</h1>
      <p className="page-subtitle">
        Three LLM agents — Prosecutor, Defense, and Judge — trained through adversarial legal debate on historical cases.
      </p>

      {error && <div className="alert alert-error">{error}</div>}
      {!status && !error && <div className="loading"><span className="spinner" />Loading...</div>}

      {status && !status.db_found && (
        <div className="alert alert-warning">
          ⚠️ Database not found. Run <code>make data</code> to download cases.
        </div>
      )}

      {status?.db_found && (
        <>
          <div className="metrics-row col-4">
            <MetricCard label="Total Cases"  value={stats.total?.toLocaleString()} />
            <MetricCard label="Train Cases"  value={stats.train?.toLocaleString()} />
            <MetricCard label="Eval Cases"   value={stats.eval?.toLocaleString()} />
            <MetricCard label="Stages"       value="1 – 3" />
          </div>

          <h2 className="section-title">By Outcome</h2>
          <div className="card">
            <div className="table-wrap">
              <table>
                <thead><tr><th>Outcome</th><th>Cases</th></tr></thead>
                <tbody>
                  {Object.entries(stats.by_outcome ?? {}).map(([outcome, count]) => (
                    <tr key={outcome}>
                      <td>
                        <span className={`badge badge-${outcome}`}>
                          {outcome.replace(/_/g, ' ')}
                        </span>
                      </td>
                      <td>{count.toLocaleString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <h2 className="section-title">By Domain</h2>
          <div className="card">
            <div className="table-wrap">
              <table>
                <thead><tr><th>Domain</th><th>Cases</th></tr></thead>
                <tbody>
                  {Object.entries(stats.by_domain ?? {})
                    .sort((a, b) => b[1] - a[1])
                    .map(([domain, count]) => (
                      <tr key={domain}>
                        <td>{domain.replace(/_/g, ' ')}</td>
                        <td>{count.toLocaleString()}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
