import { useState, useEffect } from 'react'
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis, ResponsiveContainer,
  LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, Legend,
} from 'recharts'
import medragApi, { EvalRun } from '../api/client'
import clsx from 'clsx'

const METRIC_LABELS: Record<string, string> = {
  faithfulness: 'Fidélité',
  answer_relevancy: 'Pertinence',
  context_precision: 'Précision contexte',
  context_recall: 'Rappel contexte',
  answer_correctness: 'Correction',
}

const MetricCard = ({ label, value, prev }: { label: string; value: number; prev?: number }) => {
  const pct = Math.round(value * 100)
  const delta = prev !== undefined ? Math.round((value - prev) * 100) : null
  const color = pct >= 75 ? 'text-green-600' : pct >= 50 ? 'text-yellow-600' : 'text-red-500'

  return (
    <div className="card p-4">
      <p className="text-xs text-gray-500 mb-1">{label}</p>
      <p className={clsx('text-2xl font-bold', color)}>{pct}%</p>
      {delta !== null && (
        <p className={clsx('text-xs mt-1', delta >= 0 ? 'text-green-500' : 'text-red-400')}>
          {delta >= 0 ? '↑' : '↓'} {Math.abs(delta)}pp vs. précédent
        </p>
      )}
      <div className="mt-2 h-1.5 rounded-full bg-gray-100 overflow-hidden">
        <div className={clsx('h-full rounded-full', pct >= 75 ? 'bg-green-400' : pct >= 50 ? 'bg-yellow-400' : 'bg-red-400')} style={{ width: `${pct}%` }} />
      </div>
    </div>
  )
}

export default function EvalPage() {
  const [history, setHistory] = useState<EvalRun[]>([])
  const [running, setRunning] = useState(false)
  const [sampleSize, setSampleSize] = useState(20)
  const [error, setError] = useState('')

  const loadHistory = async () => {
    try {
      const { data } = await medragApi.evalHistory()
      setHistory(data.reverse())
    } catch { }
  }

  useEffect(() => { loadHistory() }, [])

  const runEval = async () => {
    setRunning(true)
    setError('')
    try {
      await medragApi.runEval(sampleSize)
      await loadHistory()
    } catch (e: any) {
      setError(e?.response?.data?.detail || 'Erreur lors de l\'évaluation.')
    } finally {
      setRunning(false)
    }
  }

  const latest = history[0]
  const prev = history[1]

  // Radar data for latest run
  const radarData = latest
    ? Object.entries(latest.metrics).map(([k, v]) => ({
        metric: METRIC_LABELS[k] ?? k,
        value: Math.round(v * 100),
      }))
    : []

  // Trend data for line chart
  const trendData = [...history].reverse().map((run, i) => ({
    run: `Run ${i + 1}`,
    Fidélité: Math.round(run.metrics.faithfulness * 100),
    Pertinence: Math.round(run.metrics.answer_relevancy * 100),
    Précision: Math.round(run.metrics.context_precision * 100),
  }))

  return (
    <div className="p-6 max-w-5xl mx-auto">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-2xl font-semibold text-gray-900">Tableau d'évaluation</h1>
          <p className="text-gray-500 text-sm mt-1">Métriques RAGAS sur dataset golden généré automatiquement</p>
        </div>
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 text-sm">
            <label className="text-gray-600">Échantillons:</label>
            <select
              value={sampleSize}
              onChange={e => setSampleSize(Number(e.target.value))}
              className="border border-gray-200 rounded-lg px-2 py-1.5 text-sm"
              disabled={running}
            >
              {[10, 20, 30, 50].map(n => <option key={n} value={n}>{n}</option>)}
            </select>
          </div>
          <button onClick={runEval} disabled={running} className="btn-primary flex items-center gap-2">
            {running ? (
              <>
                <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                Évaluation...
              </>
            ) : '▶ Lancer l\'évaluation'}
          </button>
        </div>
      </div>

      {error && (
        <div className="mb-4 p-3 rounded-lg bg-red-50 border border-red-100 text-red-700 text-sm">{error}</div>
      )}

      {!latest && !running && (
        <div className="card p-12 text-center text-gray-400">
          <p className="text-4xl mb-3">📊</p>
          <p>Aucune évaluation disponible. Ingérez des documents puis lancez une évaluation.</p>
        </div>
      )}

      {latest && (
        <>
          {/* Metric cards */}
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3 mb-6">
            {Object.entries(latest.metrics).map(([k, v]) => (
              <MetricCard
                key={k}
                label={METRIC_LABELS[k] ?? k}
                value={v}
                prev={prev?.metrics[k as keyof typeof prev.metrics]}
              />
            ))}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-6">
            {/* Radar chart */}
            <div className="card p-4">
              <p className="font-medium text-gray-900 text-sm mb-4">Vue d'ensemble — dernière run</p>
              <ResponsiveContainer width="100%" height={220}>
                <RadarChart data={radarData}>
                  <PolarGrid stroke="#e5e7eb" />
                  <PolarAngleAxis dataKey="metric" tick={{ fontSize: 11, fill: '#6b7280' }} />
                  <Radar name="Score" dataKey="value" stroke="#4f46e5" fill="#4f46e5" fillOpacity={0.15} strokeWidth={2} />
                </RadarChart>
              </ResponsiveContainer>
            </div>

            {/* Trend chart */}
            {trendData.length > 1 && (
              <div className="card p-4">
                <p className="font-medium text-gray-900 text-sm mb-4">Tendance des métriques</p>
                <ResponsiveContainer width="100%" height={220}>
                  <LineChart data={trendData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                    <XAxis dataKey="run" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip formatter={(v: number) => `${v}%`} />
                    <Legend />
                    <Line type="monotone" dataKey="Fidélité" stroke="#4f46e5" dot={{ r: 3 }} strokeWidth={2} />
                    <Line type="monotone" dataKey="Pertinence" stroke="#22c55e" dot={{ r: 3 }} strokeWidth={2} />
                    <Line type="monotone" dataKey="Précision" stroke="#f59e0b" dot={{ r: 3 }} strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {/* History table */}
          <div className="card overflow-hidden">
            <div className="px-4 py-3 border-b border-gray-100">
              <p className="font-medium text-gray-900 text-sm">Historique des runs</p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead className="bg-gray-50">
                  <tr>
                    {['Date', 'Échantillons', 'Durée', 'Fidélité', 'Pertinence', 'Précision', 'Rappel', 'Correction'].map(h => (
                      <th key={h} className="px-4 py-2.5 text-left text-xs font-medium text-gray-500">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-50">
                  {history.map(run => (
                    <tr key={run.run_id} className="hover:bg-gray-50 transition-colors">
                      <td className="px-4 py-2.5 text-gray-600 whitespace-nowrap">
                        {new Date(run.timestamp).toLocaleDateString('fr-FR', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })}
                      </td>
                      <td className="px-4 py-2.5 text-gray-600">{run.sample_count}</td>
                      <td className="px-4 py-2.5 text-gray-600">{run.duration_seconds}s</td>
                      {Object.values(run.metrics).map((v, i) => (
                        <td key={i} className={clsx('px-4 py-2.5 font-medium', v >= 0.75 ? 'text-green-600' : v >= 0.5 ? 'text-yellow-600' : 'text-red-500')}>
                          {Math.round(v * 100)}%
                        </td>
                      ))}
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
