import { useEffect, useState } from 'react'
import { deleteAudit, getAudit, listAudits } from '../api/history'
import { describeStatus } from '../lib/format'

function formatDate(value) {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString()
}

/**
 * Past audits for this browser session. Rows come from GET /api/audits, and a
 * click loads the stored result back into the audit view above.
 */
export default function RecentAudits({ onOpen, refreshKey }) {
  const [runs, setRuns] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false

    listAudits()
      .then((rows) => {
        if (!cancelled) {
          setRuns(rows)
          setError('')
        }
      })
      .catch((err) => {
        if (!cancelled) setError(err.message)
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })

    return () => {
      cancelled = true
    }
  }, [refreshKey])

  async function handleOpen(id) {
    try {
      const run = await getAudit(id)
      onOpen(run.clause_text, run.result)
    } catch (err) {
      setError(err.message)
    }
  }

  async function handleDelete(id) {
    try {
      await deleteAudit(id)
      setRuns((rows) => rows.filter((row) => row.id !== id))
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <section className="no-print mt-6 rounded-md border border-slate-200 bg-white p-5 shadow-sm">
      <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-800">Recent Audits</h3>
      <p className="mt-0.5 text-xs text-slate-500">Saved in this browser. Click a row to reopen its report.</p>

      {error ? <p className="mt-3 text-xs font-medium text-rose-600">{error}</p> : null}
      {loading ? <p className="mt-3 text-xs text-slate-500">Loading history...</p> : null}

      {!loading && runs.length === 0 ? (
        <p className="mt-3 text-xs text-slate-400">No audits yet. Run one above and it will appear here.</p>
      ) : null}

      {runs.length > 0 ? (
        <ul className="mt-3 divide-y divide-slate-100">
          {runs.map((run) => {
            const status = describeStatus(run.status)
            return (
              <li key={run.id} className="flex items-start justify-between gap-4 py-2.5">
                <button type="button" onClick={() => handleOpen(run.id)} className="min-w-0 flex-1 text-left">
                  <p className="text-xs font-mono leading-relaxed text-slate-800">{run.preview}</p>
                  <p className="mt-0.5 text-xs text-slate-500">
                    {formatDate(run.created_at)} · <span className={status.color}>{status.label}</span>
                  </p>
                </button>
                <button
                  type="button"
                  onClick={() => handleDelete(run.id)}
                  className="shrink-0 text-xs font-medium text-slate-400 underline decoration-slate-300 underline-offset-2 hover:text-rose-600"
                >
                  Delete
                </button>
              </li>
            )
          })}
        </ul>
      ) : null}
    </section>
  )
}
