import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { ApiError, api } from './api'

type OverviewData = {
  metrics: {
    total_transactions: number
    genuine_transactions: number
    fraudulent_transactions: number
    fraud_percentage: number
    total_transaction_amount: number
  }
  class_distribution: Array<{ name: string; value: number }>
  fraud_percentage: Array<{ name: string; value: number }>
  amount_distribution: Array<{
    range: string
    genuine: number
    fraud: number
    total: number
  }>
  time_trends: Array<{
    period: string
    genuine: number
    fraud: number
    total: number
  }>
  amount_comparison: Array<{
    name: string
    mean: number
    median: number
  }>
}

const chartColors = ['#168a83', '#e35f66']
const numeric = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 })

function OverviewCard({
  title,
  value,
  detail,
  tone,
}: {
  title: string
  value: string
  detail: string
  tone: string
}) {
  return <article className={`overview-kpi tone-${tone}`}>
    <span>{title}</span>
    <strong>{value}</strong>
    <small>{detail}</small>
  </article>
}

function ChartPanel({
  eyebrow,
  title,
  children,
}: {
  eyebrow: string
  title: string
  children: React.ReactNode
}) {
  return <section className="surface chart-surface overview-panel">
    <div className="surface-heading">
      <div><span>{eyebrow}</span><h2>{title}</h2></div>
    </div>
    {children}
  </section>
}

export default function Overview() {
  const [data, setData] = useState<OverviewData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const load = async () => {
    setLoading(true)
    setError('')
    try {
      const response = await api<{ data: OverviewData }>('/dashboard/overview')
      setData(response.data)
    } catch (requestError) {
      setError(requestError instanceof ApiError
        ? requestError.message
        : 'Original dataset statistics could not be loaded.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { void load() }, [])

  if (loading) {
    return <main className="overview-page">
      <header className="page-heading"><div><span className="eyebrow">Original dataset</span><h1>Overview</h1></div></header>
      <div className="loading-inline" role="status">Loading original dataset analytics…</div>
    </main>
  }

  if (!data) {
    return <main className="overview-page">
      <header className="page-heading"><div><span className="eyebrow">Original dataset</span><h1>Overview</h1><p>Credit-card fraud analytics from the project’s original dataset.</p></div></header>
      <div className="notice notice-error" role="alert">
        <div>{error || 'Dataset overview is unavailable.'}</div>
        <button className="notice-retry" onClick={() => void load()}>Retry</button>
      </div>
    </main>
  }

  const { metrics } = data
  return <main className="overview-page">
    <header className="page-heading">
      <div>
        <span className="eyebrow">Credit card fraud analytics · original dataset</span>
        <h1>Overview</h1>
        <p>Every metric and chart below is computed from the bundled, original dataset. Visitor uploads are excluded.</p>
      </div>
      <div className="inline-actions">
        <Link className="secondary-action" to="/fraud">Analyze a CSV</Link>
        <button className="secondary-action" onClick={() => void load()}>Refresh</button>
      </div>
    </header>

    <section className="overview-kpi-grid" aria-label="Original dataset key statistics">
      <OverviewCard title="Total transactions" value={metrics.total_transactions.toLocaleString()} detail="Original dataset rows" tone="teal"/>
      <OverviewCard title="Genuine transactions" value={metrics.genuine_transactions.toLocaleString()} detail="Class 0" tone="blue"/>
      <OverviewCard title="Fraudulent transactions" value={metrics.fraudulent_transactions.toLocaleString()} detail="Class 1" tone="rose"/>
      <OverviewCard title="Fraud percentage" value={`${metrics.fraud_percentage.toFixed(3)}%`} detail="Fraudulent / total" tone="amber"/>
      <OverviewCard title="Total transaction amount" value={numeric.format(metrics.total_transaction_amount)} detail="Sum of original Amount values" tone="violet"/>
    </section>

    <section className="overview-chart-grid">
      <ChartPanel eyebrow="Class labels · actual row counts" title="Genuine vs fraudulent transactions">
        {data.class_distribution.length ? <div className="overview-donut-wrap">
          <div className="overview-donut">
            <ResponsiveContainer>
              <PieChart>
                <Pie data={data.class_distribution} dataKey="value" nameKey="name" innerRadius="62%" outerRadius="88%" paddingAngle={2}>
                  {data.class_distribution.map((entry, index) => <Cell key={entry.name} fill={chartColors[index]}/>)}
                </Pie>
                <Tooltip formatter={(value: number) => value.toLocaleString()}/>
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="overview-legend">
            {data.class_distribution.map((entry, index) => <div key={entry.name}>
              <i style={{ background: chartColors[index] }}/>
              <span>{entry.name}</span><strong>{entry.value.toLocaleString()}</strong>
            </div>)}
          </div>
        </div> : <p className="chart-empty">No class labels were found.</p>}
      </ChartPanel>

      <ChartPanel eyebrow="Dataset label ratio · no smoothing" title="Fraud percentage">
        <div className="overview-rate">
          <strong>{metrics.fraud_percentage.toFixed(3)}%</strong>
          <span>of original transactions are labeled fraudulent</span>
          <div className="overview-rate-track" role="img" aria-label={`${metrics.fraud_percentage.toFixed(3)} percent fraud`}>
            <i style={{ width: `${Math.min(metrics.fraud_percentage, 100)}%` }}/>
          </div>
          <small>{metrics.fraudulent_transactions.toLocaleString()} fraud · {metrics.genuine_transactions.toLocaleString()} genuine</small>
        </div>
      </ChartPanel>

      <ChartPanel eyebrow="Amount bins · stacked class counts" title="Transaction amount distribution">
        {data.amount_distribution.length ? <div className="overview-chart-height">
          <ResponsiveContainer>
            <BarChart data={data.amount_distribution}>
              <CartesianGrid stroke="#e8edf2" strokeDasharray="3 5"/>
              <XAxis dataKey="range" stroke="#718096" tickLine={false} interval="preserveStartEnd"/>
              <YAxis allowDecimals={false} stroke="#718096" tickLine={false}/>
              <Tooltip formatter={(value: number) => value.toLocaleString()}/>
              <Bar dataKey="genuine" name="Genuine" stackId="a" fill={chartColors[0]}/>
              <Bar dataKey="fraud" name="Fraud" stackId="a" fill={chartColors[1]} radius={[4, 4, 0, 0]}/>
            </BarChart>
          </ResponsiveContainer>
        </div> : <p className="chart-empty">No amount values are available.</p>}
      </ChartPanel>

      <ChartPanel eyebrow="Time is elapsed seconds from the first recorded transaction" title="Transaction trends">
        {data.time_trends.length ? <div className="overview-chart-height">
          <ResponsiveContainer>
            <LineChart data={data.time_trends}>
              <CartesianGrid stroke="#e8edf2" strokeDasharray="3 5"/>
              <XAxis dataKey="period" stroke="#718096" tickLine={false}/>
              <YAxis allowDecimals={false} stroke="#718096" tickLine={false}/>
              <Tooltip formatter={(value: number) => value.toLocaleString()}/>
              <Line type="monotone" dataKey="genuine" name="Genuine" stroke={chartColors[0]} strokeWidth={2.5} dot={false}/>
              <Line type="monotone" dataKey="fraud" name="Fraud" stroke={chartColors[1]} strokeWidth={2.5} dot={{ r: 3 }}/>
            </LineChart>
          </ResponsiveContainer>
        </div> : <p className="chart-empty">The original dataset contains no usable time values.</p>}
      </ChartPanel>

      <ChartPanel eyebrow="Computed from each original Class group" title="Genuine vs fraud amount comparison">
        {data.amount_comparison.length ? <div className="overview-chart-height">
          <ResponsiveContainer>
            <BarChart data={data.amount_comparison}>
              <CartesianGrid stroke="#e8edf2" strokeDasharray="3 5"/>
              <XAxis dataKey="name" stroke="#718096" tickLine={false}/>
              <YAxis stroke="#718096" tickLine={false}/>
              <Tooltip formatter={(value: number) => numeric.format(value)}/>
              <Bar dataKey="mean" name="Mean amount" fill="#168a83" radius={[4, 4, 0, 0]}/>
              <Bar dataKey="median" name="Median amount" fill="#6076c9" radius={[4, 4, 0, 0]}/>
            </BarChart>
          </ResponsiveContainer>
        </div> : <p className="chart-empty">No amount comparison is available.</p>}
      </ChartPanel>
    </section>
    <p className="overview-footnote">The dataset’s Time field is elapsed seconds, not a calendar timestamp. Amount is shown in the dataset’s native units.</p>
  </main>
}
