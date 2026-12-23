import { ChangeEvent, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { ApiError, api, download } from './api'

type PredictionRow = {
  transaction_number: string | number
  prediction: 'Genuine' | 'Fraud'
  fraud_probability: number
  risk_classification: string | null
  anomaly_score: number
  recommendation?: string
}

type PredictionRun = {
  run_id: string
  summary: {
    total_transactions: number
    genuine_transactions: number
    fraudulent_transactions: number
    fraud_percentage: number
  }
  results: PredictionRow[]
  sample_actual_class?: 0 | 1
}

type HistoryRow = PredictionRow & { id: string; created_at: string }

const MAX_UPLOAD_BYTES = 20 * 1024 * 1024

export default function FraudDetection() {
  const [run, setRun] = useState<PredictionRun | null>(null)
  const [history, setHistory] = useState<HistoryRow[]>([])
  const [busy, setBusy] = useState(false)
  const [loadingHistory, setLoadingHistory] = useState(true)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)

  const loadHistory = async () => {
    setLoadingHistory(true)
    try {
      const response = await api<{ data: HistoryRow[] }>('/fraud/history?per_page=100')
      setHistory(response.data || [])
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Session prediction results could not be loaded.')
    } finally {
      setLoadingHistory(false)
    }
  }

  useEffect(() => { void loadHistory() }, [])

  const submitFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    setError('')
    setNotice('')
    setRun(null)
    if (!file.name.toLowerCase().endsWith('.csv')) {
      setError('Choose a .csv file.')
      return
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setError('CSV exceeds the 20 MB upload limit.')
      return
    }

    setBusy(true)
    try {
      const form = new FormData()
      form.append('file', file)
      const response = await api<PredictionRun & { message: string }>(
        '/fraud/predict/csv',
        { method: 'POST', body: form },
      )
      setRun(response)
      setNotice(response.message)
      await loadHistory()
    } catch (requestError) {
      setError(requestError instanceof ApiError || requestError instanceof Error
        ? requestError.message
        : 'CSV fraud analysis failed.')
    } finally {
      setBusy(false)
    }
  }

  const runSample = async (sampleClass: 0 | 1) => {
    setBusy(true)
    setError('')
    setNotice('')
    setRun(null)
    try {
      const response = await api<PredictionRun & { message: string }>(
        '/fraud/sample',
        { method: 'POST', body: JSON.stringify({ class: sampleClass }) },
      )
      setRun(response)
      setNotice(response.message)
      await loadHistory()
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Original dataset sample could not be analyzed.')
    } finally {
      setBusy(false)
    }
  }

  const summary = run?.summary
  return <main className="fraud-page">
    <header className="page-heading">
      <div><span className="eyebrow">Existing supervised and anomaly models</span><h1>Fraud Detection</h1>
        <p>Upload transaction CSVs for batch predictions. Input rows are validated and processed in memory only.</p></div>
      <Link className="secondary-action" to="/">Original dataset overview</Link>
    </header>

    {error && <div className="notice notice-error" role="alert">{error}</div>}
    {notice && <div className="notice notice-success" role="status">{notice}</div>}

    <section className="surface fraud-upload-panel">
      <div className="surface-heading">
        <div><span>Primary workflow · up to 50,000 rows</span><h2>Analyze a CSV batch</h2></div>
      </div>
      <div className="fraud-upload-content">
        <p>The CSV must include <strong>Time</strong>, <strong>V1–V28</strong>, and <strong>Amount</strong>, in the same feature representation used by the trained models. V1–V28 are anonymized PCA components—not raw card details. Optional columns: <code>Class</code> (ignored), and one transaction identifier such as <code>TransactionID</code> or <code>id</code>.</p>
        <input ref={fileRef} type="file" accept=".csv,text/csv" hidden onChange={event => void submitFile(event)}/>
        <button className="drop-zone fraud-drop-zone" onClick={() => fileRef.current?.click()} disabled={busy}>
          <span className="drop-icon"><span aria-hidden="true">↑</span></span>
          <strong>{busy ? 'Analyzing transactions…' : 'Choose a CSV file'}</strong>
          <span>{busy ? 'Validating and running both existing models' : 'CSV only · 20 MB maximum · no disk or database storage'}</span>
          {busy && <progress aria-label="Fraud analysis in progress"/>}
        </button>
        <div className="fraud-sample-actions">
          <span>Try one actual row from the original dataset instead:</span>
          <button className="secondary-action" disabled={busy} onClick={() => void runSample(0)}>Test genuine sample</button>
          <button className="secondary-action" disabled={busy} onClick={() => void runSample(1)}>Test fraud sample</button>
        </div>
        <p className="field-help">Missing, non-numeric, non-finite, duplicate, extra, or incomplete model features are rejected. No PCA values are invented or reordered outside the trained pipeline.</p>
      </div>
    </section>

    {run && summary && <section className="fraud-run-section">
      <div className="fraud-run-heading">
        <div><span className="eyebrow">Temporary session result</span><h2>Analysis results</h2></div>
        <button className="primary-action" onClick={() => void download(
          `/fraud/runs/${run.run_id}/download`,
          'fraudshield_prediction_report.csv',
        )}>Download prediction report</button>
      </div>
      {run.sample_actual_class !== undefined && <p className="sample-truth">Original dataset label: {run.sample_actual_class === 1 ? 'Fraud' : 'Genuine'}</p>}
      <div className="fraud-summary-grid">
        <article className="overview-kpi"><span>Transactions analyzed</span><strong>{summary.total_transactions.toLocaleString()}</strong></article>
        <article className="overview-kpi"><span>Genuine</span><strong>{summary.genuine_transactions.toLocaleString()}</strong></article>
        <article className="overview-kpi tone-rose"><span>Fraud</span><strong>{summary.fraudulent_transactions.toLocaleString()}</strong></article>
        <article className="overview-kpi tone-amber"><span>Fraud percentage</span><strong>{summary.fraud_percentage.toFixed(2)}%</strong></article>
      </div>
      <section className="surface fraud-results-table">
        <div className="surface-heading"><div><span>Existing model outputs</span><h2>Transaction predictions</h2></div></div>
        {run.results.length ? <div className="table-wrap"><table>
          <thead><tr><th>Transaction / row</th><th>Prediction</th><th>Fraud probability</th><th>Risk classification</th><th>Anomaly score</th></tr></thead>
          <tbody>{run.results.map((item, index) => <tr key={`${item.transaction_number}-${index}`}>
            <td>{item.transaction_number}</td>
            <td><span className={`risk-pill ${item.prediction === 'Fraud' ? 'high' : 'low'}`}>{item.prediction}</span></td>
            <td>{(item.fraud_probability * 100).toFixed(2)}%</td>
            <td>{item.risk_classification?.replace(/_/g, ' ') || 'Not available'}</td>
            <td>{item.anomaly_score.toFixed(6)}</td>
          </tr>)}</tbody>
        </table></div> : <div className="empty-state"><h3>No results</h3><p>The prediction service returned no transaction rows.</p></div>}
      </section>
    </section>}

    <section className="surface history-surface">
      <div className="surface-heading"><div><span>Current browser workspace only</span><h2>Recent predictions</h2></div>
        <button className="secondary-action" onClick={() => void download('/fraud/history/export', 'fraudshield_session_predictions.csv')}>Export results</button></div>
      {loadingHistory ? <div className="loading-inline" role="status">Loading this session’s results…</div>
        : history.length ? <div className="table-wrap"><table>
          <thead><tr><th>Transaction / row</th><th>Prediction</th><th>Probability</th><th>Risk</th><th>Run time</th></tr></thead>
          <tbody>{history.map(item => <tr key={item.id}>
            <td>{item.transaction_number}</td>
            <td>{item.prediction}</td>
            <td>{(item.fraud_probability * 100).toFixed(2)}%</td>
            <td>{item.risk_classification?.replace(/_/g, ' ') || 'Not available'}</td>
            <td>{new Date(item.created_at).toLocaleString()}</td>
          </tr>)}</tbody>
        </table></div> : <div className="empty-state"><h3>No predictions in this session</h3><p>Results will be available here until this temporary workspace expires.</p></div>}
    </section>
  </main>
}
