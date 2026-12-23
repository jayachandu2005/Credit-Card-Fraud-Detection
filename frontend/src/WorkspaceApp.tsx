import { FormEvent, ReactNode, useEffect, useMemo, useRef, useState } from 'react'
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import {
  Link, useLocation, useNavigate, useSearchParams,
} from 'react-router-dom'
import { ApiError, api, clearTemporaryWorkspace, download, downloadBlob, endTemporaryWorkspaceOnPageHide, getWorkspaceKey } from './api'
import FraudDetection from './FraudDetection'
import OriginalDatasetOverview from './Overview'
import { retainDatasetFile, getRetainedDatasetFile } from './workspaceFiles'
import {
  FRAUD_BATCH_EXAMPLE, FRAUD_FEATURES, FraudTransaction,
  parseFraudCsv, validateFraudTransactions,
} from './product'

type IconName =
  | 'grid' | 'shield' | 'database' | 'brain' | 'chat' | 'report'
  | 'search' | 'bell' | 'menu'
  | 'chevron' | 'plus' | 'upload' | 'download' | 'play' | 'close'
  | 'check' | 'alert' | 'filter' | 'arrow' | 'sparkles'

type Dataset = {
  id: number
  original_filename: string
  row_count: number
  column_count: number
  status: string
  dataset_type?: string
  target_column?: string | null
  task_type?: string | null
  created_at?: string
}

type ColumnAnalysis = {
  name: string
  data_type: string
  inferred_type: string
  missing_values: number
  missing_percentage: number
  unique_values: number
  is_constant: boolean
  is_identifier: boolean
  statistics?: Record<string, number | null>
  top_values?: Record<string, number>
}

type DatasetAnalysis = {
  summary: {
    row_count: number
    column_count: number
    duplicate_rows: number
    numeric_columns: number
    categorical_columns: number
    total_missing_values: number
    quality_score: number
  }
  columns: ColumnAnalysis[]
  insights: string[]
  recommendations?: string[]
}

type AutoModel = {
  id: number
  dataset_id: number
  model_name: string
  algorithm: string
  task_type: string
  target_column: string
  status: string
  metrics?: {
    test_metrics?: Record<string, number | null>
    comparison?: Array<{ algorithm: string; validation_score?: number; error?: string }>
    training_rows?: number
    validation_rows?: number
    testing_rows?: number
    feature_count?: number
  }
  created_at?: string
}

type Prediction = {
  id: number | string
  prediction_type: string
  predicted_class: number
  fraud_probability: number
  anomaly_score?: number
  risk_category?: string
  created_at?: string
}

type Report = {
  id: number
  title: string
  report_type: string
  dataset_id?: number | null
  automl_model_id?: number | null
  prediction_id?: number | string | null
  status: string
  summary?: string
  created_at?: string
}

type DashboardPayload = {
  metrics: {
    dataset_count: number
    total_dataset_rows: number
    automl_model_count: number
    trained_model_count: number
    prediction_count: number
    report_count: number
  }
  datasets: Dataset[]
  models: AutoModel[]
  predictions: Prediction[]
  reports: Report[]
  selected_dataset: Dataset | null
  analysis: DatasetAnalysis | null
}

type DatasetCharts = {
  target_distribution?: { column: string; categories: Array<{ label: string; count: number }> } | null
  numeric_distributions?: Array<{ column: string; bins: Array<{ start: number; end: number; count: number }> }>
  categorical_distributions?: Array<{ column: string; categories: Array<{ label: string; count: number }> }>
  missing_values?: Array<{ column: string; count: number }>
  correlation_matrix?: { columns: string[]; values: Array<Array<number | null>> }
}

const COLORS = ['#28c7ba', '#6d72f5', '#f6b84a', '#f26d8a', '#57a7ff']

function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  const paths: Record<IconName, ReactNode> = {
    grid: <><rect x="3" y="3" width="7" height="7" rx="2"/><rect x="14" y="3" width="7" height="7" rx="2"/><rect x="3" y="14" width="7" height="7" rx="2"/><rect x="14" y="14" width="7" height="7" rx="2"/></>,
    shield: <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z"/>,
    database: <><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/></>,
    brain: <><path d="M9.5 4A3.5 3.5 0 0 0 6 7.5v.2A3.5 3.5 0 0 0 4 11a3.5 3.5 0 0 0 3 3.5V18a3 3 0 0 0 5 2.2V4.8A3 3 0 0 0 9.5 4Z"/><path d="M14.5 4A3.5 3.5 0 0 1 18 7.5v.2A3.5 3.5 0 0 1 20 11a3.5 3.5 0 0 1-3 3.5V18a3 3 0 0 1-5 2.2V4.8A3 3 0 0 1 14.5 4Z"/></>,
    chat: <path d="M21 15a4 4 0 0 1-4 4H8l-5 3V7a4 4 0 0 1 4-4h10a4 4 0 0 1 4 4Z"/>,
    report: <><path d="M14 2H6a2 2 0 0 0-2 2v16h16V8Z"/><path d="M14 2v6h6M8 13h8M8 17h8"/></>,
    search: <><circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/></>,
    bell: <><path d="M18 8a6 6 0 0 0-12 0c0 7-3 7-3 9h18c0-2-3-2-3-9M10 21h4"/></>,
    menu: <path d="M4 7h16M4 12h16M4 17h16"/>,
    chevron: <path d="m9 18 6-6-6-6"/>,
    plus: <path d="M12 5v14M5 12h14"/>,
    upload: <><path d="M12 16V4M7 9l5-5 5 5"/><path d="M5 20h14"/></>,
    download: <><path d="M12 4v12M7 11l5 5 5-5"/><path d="M5 20h14"/></>,
    play: <path d="m9 7 8 5-8 5Z"/>,
    close: <path d="M6 6l12 12M18 6 6 18"/>,
    check: <path d="m5 12 4 4L19 6"/>,
    alert: <><path d="M12 3 2 21h20Z"/><path d="M12 9v5M12 18h.01"/></>,
    filter: <path d="M4 5h16l-6 7v5l-4 2v-7Z"/>,
    arrow: <path d="M5 12h14M14 7l5 5-5 5"/>,
    sparkles: <><path d="m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Z"/><path d="m19 14 1 2.5 2 1-2 1-1 2.5-1-2.5-2-1 2-1 1-2.5Z"/></>,
  }
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>
}

function EmptyState({ icon = 'database', title, description, action }: {
  icon?: IconName
  title: string
  description: string
  action?: ReactNode
}) {
  return <div className="empty-state">
    <div className="empty-icon"><Icon name={icon} size={24}/></div>
    <h3>{title}</h3>
    <p>{description}</p>
    {action}
  </div>
}

function Notice({ kind, children }: { kind: 'success' | 'error' | 'info'; children: ReactNode }) {
  return <div className={`notice notice-${kind}`} role={kind === 'error' ? 'alert' : 'status'}>
    <Icon name={kind === 'error' ? 'alert' : kind === 'success' ? 'check' : 'sparkles'}/>
    <div>{children}</div>
  </div>
}

function PageHeader({ title, description, action }: {
  title: string
  description?: string
  action?: ReactNode
}) {
  return <div className="page-heading">
    <div><span className="eyebrow">FraudShield workspace</span><h1>{title}</h1>{description && <p>{description}</p>}</div>
    {action}
  </div>
}

function Shell({ children }: { children: ReactNode }) {
  const navigate = useNavigate()
  const location = useLocation()
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const [notificationsOpen, setNotificationsOpen] = useState(false)
  const [searchOpen, setSearchOpen] = useState(false)
  const [search, setSearch] = useState('')
  const [clearing, setClearing] = useState(false)
  useEffect(() => {
    const endWorkspace = (event: PageTransitionEvent) => {
      endTemporaryWorkspaceOnPageHide(event)
    }
    window.addEventListener('pagehide', endWorkspace)
    return () => window.removeEventListener('pagehide', endWorkspace)
  }, [])
  const links: { to: string; label: string; icon: IconName }[] = [
    { to: '/', label: 'Overview', icon: 'grid' },
    { to: '/fraud', label: 'Fraud Detection', icon: 'shield' },
    { to: '/datasets', label: 'Dataset Analyzer', icon: 'database' },
    { to: '/automl', label: 'AutoML', icon: 'brain' },
    { to: '/assistant', label: 'AI Assistant', icon: 'chat' },
    { to: '/reports', label: 'Reports', icon: 'report' },
  ]
  const sectionName = links.find(link => link.to === location.pathname)?.label || 'Workspace'
  const filteredLinks = links.filter(link =>
    link.label.toLowerCase().includes(search.toLowerCase())
    || link.to.slice(1).toLowerCase().includes(search.toLowerCase()),
  )

  return <div className={`app-shell ${collapsed ? 'sidebar-collapsed' : ''}`}>
    {mobileOpen && <button className="mobile-backdrop" aria-label="Close navigation" onClick={() => setMobileOpen(false)}/>}
    <aside className={mobileOpen ? 'mobile-open' : ''}>
      <div className="sidebar-brand">
        <button className="brand-mark" onClick={() => navigate('/')} aria-label="FraudShield dashboard">FS</button>
        <div className="brand-copy"><strong>FraudShield</strong><span>Intelligence</span></div>
        <button
          className="collapse-button"
          onClick={() => setCollapsed(value => !value)}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          aria-expanded={!collapsed}
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        ><Icon name="menu"/></button>
      </div>
      <div className="sidebar-label">Workspace</div>
      <nav aria-label="Main navigation">
        {links.map(link => <Link
          className={location.pathname === link.to ? 'active' : ''}
          to={link.to}
          key={link.to}
          aria-label={link.label}
          aria-current={location.pathname === link.to ? 'page' : undefined}
          title={collapsed ? link.label : undefined}
          onClick={() => setMobileOpen(false)}
        >
          <span className="nav-icon"><Icon name={link.icon}/></span>
          <span className="nav-label">{link.label}</span>
          {location.pathname === link.to && <span className="active-dot"/>}
        </Link>)}
      </nav>
      <div className="sidebar-footer">
        <span className="workspace-footer-mark"><Icon name="shield" size={15}/></span>
        <span className="workspace-footer-copy"><strong>Temporary workspace</strong><small>Private to this browser</small></span>
      </div>
    </aside>
    <div className="workspace">
      <header className="topbar">
        <div className="topbar-left">
          <button className="icon-button mobile-menu" onClick={() => setMobileOpen(true)} aria-label="Open navigation"><Icon name="menu"/></button>
          <div className="breadcrumb"><span>FraudShield</span><Icon name="chevron" size={14}/><strong>{sectionName}</strong></div>
        </div>
        <div className="topbar-actions">
          <button
            className="icon-button mobile-search-toggle"
            onClick={() => setSearchOpen(value => !value)}
            aria-label={searchOpen ? 'Close search' : 'Open search'}
            aria-expanded={searchOpen}
          ><Icon name={searchOpen ? 'close' : 'search'} size={16}/></button>
          <label className={`global-search ${searchOpen ? 'mobile-search-open' : ''}`}>
            <Icon name="search" size={16}/>
            <input value={search} onChange={event => setSearch(event.target.value)} placeholder="Search pages" aria-label="Search pages"/>
            {search && <div className="search-results">
              {filteredLinks.map(link => <Link key={link.to} to={link.to} onClick={() => { setSearch(''); setSearchOpen(false) }}><Icon name={link.icon} size={16}/>{link.label}</Link>)}
              {filteredLinks.length === 0 && <span>No pages found</span>}
            </div>}
          </label>
          <div className="popover-wrap">
            <button className="icon-button notification-button" onClick={() => setNotificationsOpen(value => !value)} aria-label="Notifications" aria-expanded={notificationsOpen}><Icon name="bell"/></button>
            {notificationsOpen && <div className="popover notification-popover">
              <div className="popover-heading"><strong>Notifications</strong><button onClick={() => setNotificationsOpen(false)} aria-label="Close notifications"><Icon name="close" size={15}/></button></div>
              <EmptyState icon="bell" title="No notifications" description="There are no notifications in this temporary workspace."/>
            </div>}
          </div>
          <span className="workspace-mode-pill"><Icon name="shield" size={14}/>Temporary session</span>
          <button
            className="workspace-clear-button"
            disabled={clearing}
            onClick={async () => {
              if (!window.confirm('Clear all temporary datasets, models, predictions, and reports for this browser?')) return
              setClearing(true)
              try {
                await clearTemporaryWorkspace()
                window.location.assign('/')
              } catch {
                window.alert('The temporary workspace could not be cleared. Please retry.')
                setClearing(false)
              }
            }}
          >{clearing ? 'Clearing…' : 'Clear session'}</button>
        </div>
      </header>
      <main className="app-content">{children}</main>
    </div>
  </div>
}

function MetricCard({ label, value, detail, icon, tone = 'teal', to }: {
  label: string
  value: string | number
  detail: string
  icon: IconName
  tone?: 'teal' | 'violet' | 'amber' | 'rose'
  to: string
}) {
  return <Link to={to} className={`metric-card metric-link tone-${tone}`}>
    <div className="metric-icon"><Icon name={icon}/></div>
    <div><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>
  </Link>
}

function LegacyWorkspaceDashboard() {
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [data, setData] = useState<DashboardPayload | null>(null)
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null)
  const [charts, setCharts] = useState<DatasetCharts | null>(null)
  const [chartsLoading, setChartsLoading] = useState(false)
  const [chartsError, setChartsError] = useState('')
  const [selectionLoading, setSelectionLoading] = useState(false)
  const [numericColumn, setNumericColumn] = useState('')
  const [categoricalColumn, setCategoricalColumn] = useState('')

  const load = async (datasetId?: number) => {
    setLoading(true)
    setError('')
    try {
      let response: DashboardPayload
      if (datasetId) {
        try {
          response = await api(`/dashboard/overview?dataset_id=${datasetId}`)
        } catch (requestError) {
          if (!(requestError instanceof ApiError) || requestError.status !== 404) throw requestError
          localStorage.removeItem('fraudshield_selected_dataset_id')
          response = await api('/dashboard/overview')
        }
      } else {
        response = await api('/dashboard/overview')
      }
      setData(response)
      const selectedId = response.selected_dataset?.id ?? null
      setSelectedDatasetId(selectedId)
      if (selectedId) localStorage.setItem('fraudshield_selected_dataset_id', String(selectedId))
      else localStorage.removeItem('fraudshield_selected_dataset_id')
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Dashboard data could not be loaded.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    const storedId = Number(localStorage.getItem('fraudshield_selected_dataset_id'))
    void load(Number.isInteger(storedId) && storedId > 0 ? storedId : undefined)
  }, [])

  useEffect(() => {
    if (!selectedDatasetId) {
      setCharts(null)
      return
    }

    let active = true
    setChartsLoading(true)
    setChartsError('')
    api<{ charts?: DatasetCharts }>(`/datasets/${selectedDatasetId}/charts`)
      .then(response => { if (active) setCharts(response.charts || null) })
      .catch(requestError => {
        if (active) setChartsError(
          requestError instanceof Error ? requestError.message : 'Dataset visualizations could not be loaded.',
        )
      })
      .finally(() => { if (active) setChartsLoading(false) })

    return () => { active = false }
  }, [selectedDatasetId])

  const datasets = data?.datasets || []
  const models = data?.models || []
  const predictions = data?.predictions || []
  const reports = data?.reports || []
  const selectedDataset = data?.selected_dataset || null
  const analysis = data?.analysis || null
  const metrics = data?.metrics
  const recentPredictions = predictions.slice(0, 6)
  const trendData = Object.entries(predictions.reduce((counts: Record<string, number>, item) => {
    if (!item.created_at) return counts
    const day = new Date(item.created_at).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
    counts[day] = (counts[day] || 0) + 1
    return counts
  }, {})).map(([name, value]) => ({ name, value })).reverse()
  const targetChart = charts?.target_distribution || null
  const numericDistributions = charts?.numeric_distributions || []
  const categoricalDistributions = charts?.categorical_distributions || []
  const selectedNumeric = numericDistributions.find(item => item.column === numericColumn)
    || numericDistributions[0]
  const selectedCategorical = categoricalDistributions.find(item => item.column === categoricalColumn)
    || categoricalDistributions[0]
  const missingValues = (charts?.missing_values || []).filter(item => item.count > 0)
  const outliers = (analysis?.columns || [])
    .map(column => ({ column: column.name, count: column.statistics?.outlier_count || 0 }))
    .filter(item => item.count > 0)
    .sort((left, right) => right.count - left.count)
    .slice(0, 10)
  const fraudColumnNames = new Set(['fraud', 'is_fraud', 'fraudulent', 'fraud_label', 'is_fraudulent'])
  const positiveLabels = new Set(['1', 'true', 'yes', 'fraud', 'fraudulent'])
  const negativeLabels = new Set(['0', 'false', 'no', 'legitimate', 'legit', 'normal', 'not fraud', 'non-fraud'])
  const fraudCategories = targetChart?.categories || []
  const fraudSemantics = Boolean(
    selectedDataset
    && (selectedDataset.dataset_type === 'credit_card_fraud'
      || (targetChart && fraudColumnNames.has(targetChart.column.trim().toLowerCase()))),
  )
  const positiveCategory = fraudCategories.find(item => positiveLabels.has(item.label.trim().toLowerCase()))
  const negativeCategory = fraudCategories.find(item => negativeLabels.has(item.label.trim().toLowerCase()))
  const fraudTotal = fraudCategories.reduce((total, item) => total + item.count, 0)
  const fraudStats = fraudSemantics
    && fraudCategories.length === 2
    && positiveCategory
    && negativeCategory
    && fraudTotal > 0
    ? { cases: positiveCategory.count, rate: positiveCategory.count / fraudTotal * 100 }
    : null

  const completedModels = models.filter(model => model.status === 'completed')
  const selectedModel = completedModels[0]
  const comparison = selectedModel?.metrics?.comparison || []
  const comparisonData = comparison
    .filter(item => typeof item.validation_score === 'number' && Number.isFinite(item.validation_score))
    .map(item => ({ algorithm: item.algorithm, score: item.validation_score as number }))
  const testMetrics = selectedModel?.metrics?.test_metrics || {}
  const performanceKeys = selectedModel?.task_type === 'regression'
    ? [['mae', 'MAE'], ['rmse', 'RMSE'], ['r2_score', 'R²']]
    : [['precision', 'Precision'], ['recall', 'Recall'], ['f1_score', 'F1'], ['roc_auc', 'ROC-AUC'], ['pr_auc', 'PR-AUC']]
  const visiblePerformance = performanceKeys.filter(([key]) => {
    const value = testMetrics[key]
    return typeof value === 'number' && Number.isFinite(value)
  })
  const hasWorkspaceData = Boolean(
    metrics && (
      metrics.dataset_count
      || metrics.automl_model_count
      || metrics.prediction_count
      || metrics.report_count
    ),
  )

  const selectDataset = async (value: string) => {
    const datasetId = Number(value)
    if (!Number.isInteger(datasetId) || datasetId <= 0) return
    setSelectedDatasetId(datasetId)
    localStorage.setItem('fraudshield_selected_dataset_id', String(datasetId))
    setSelectionLoading(true)
    setError('')
    try {
      const response = await api<DashboardPayload>(`/dashboard/overview?dataset_id=${datasetId}`)
      setData(response)
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Selected dataset could not be loaded.')
    } finally {
      setSelectionLoading(false)
    }
  }

  return <>
    <PageHeader
      title="FraudShield AI"
      description="A data science and fraud analytics workspace, grounded in your saved data."
      action={<div className="inline-actions dashboard-quick-actions">
        <Link className="secondary-action" to={selectedDataset ? `/datasets?datasetId=${selectedDataset.id}` : '/datasets'}><Icon name="database"/>Dataset Analysis</Link>
        <Link className="secondary-action" to="/fraud"><Icon name="shield"/>Fraud Detection</Link>
        <Link className="primary-action" to={selectedDataset ? `/automl?datasetId=${selectedDataset.id}` : '/automl'}><Icon name="brain"/>AutoML</Link>
      </div>}
    />
    {error && <Notice kind="error">{error}<button className="notice-retry" onClick={() => void load(selectedDatasetId || undefined)}>Retry</button></Notice>}
    {loading ? <div role="status" aria-label="Loading dashboard"><div className="skeleton-stack"><div className="skeleton"/><div className="skeleton"/><div className="skeleton"/></div></div> : <>
      {metrics && !hasWorkspaceData && <section className="surface dashboard-welcome">
        <div><span className="eyebrow">Start with real data</span><h2>Your workspace is ready for its first dataset</h2><p>Upload a CSV to inspect its schema, analyze data quality, train a model, and create reports.</p></div>
        <Link className="primary-action" to="/datasets"><Icon name="upload"/>Upload a dataset<Icon name="arrow"/></Link>
      </section>}
      <section className="surface dashboard-context">
        <div className="dashboard-context-title"><span className="eyebrow">Selected dataset</span><strong>{selectedDataset?.original_filename || 'No dataset selected'}</strong>
          <small>{selectedDataset
            ? `${selectedDataset.row_count.toLocaleString()} rows · ${selectedDataset.column_count} columns · ${selectedDataset.status}`
            : 'Upload a CSV to begin exploring dataset intelligence.'}</small>
        </div>
        <label className="dashboard-dataset-picker">Dataset
          <select
            aria-label="Selected dataset"
            value={selectedDataset?.id || ''}
            onChange={event => void selectDataset(event.target.value)}
            disabled={!datasets.length || selectionLoading}
          >
            {!datasets.length && <option value="">No datasets available</option>}
            {datasets.map(dataset => <option key={dataset.id} value={dataset.id}>{dataset.original_filename}</option>)}
          </select>
        </label>
        {selectionLoading && <span className="loading-inline" role="status">Loading dataset…</span>}
      </section>
      <div className="metrics-grid">
        <MetricCard label="Dataset records" value={metrics?.total_dataset_rows.toLocaleString() ?? '—'} detail="Rows across non-deleted uploaded datasets" icon="database" to="/datasets"/>
        <MetricCard label="Fraud cases" value={fraudStats?.cases.toLocaleString() ?? '—'} detail={fraudStats ? `${fraudStats.rate.toFixed(2)}% of selected dataset rows` : 'No validated fraud labels in the selected dataset'} icon="shield" tone="rose" to={selectedDataset ? `/datasets?datasetId=${selectedDataset.id}` : '/datasets'}/>
        <MetricCard label="Datasets" value={metrics?.dataset_count ?? '—'} detail="Shared workspace records" icon="database" tone="violet" to="/datasets"/>
        <MetricCard label="Trained models" value={metrics?.trained_model_count ?? '—'} detail="Completed AutoML models" icon="brain" tone="amber" to="/automl"/>
      </div>
      {analysis?.summary && <section className="surface dashboard-data-summary">
        <div><span>Dataset quality</span><strong>{analysis.summary.quality_score.toFixed(1)}<small>/100</small></strong><small>Based on missing-cell and duplicate-row penalties.</small></div>
        <div><span>Missing values</span><strong>{analysis.summary.total_missing_values.toLocaleString()}</strong><small>Across {analysis.summary.row_count.toLocaleString()} rows</small></div>
        <div><span>Duplicate rows</span><strong>{analysis.summary.duplicate_rows.toLocaleString()}</strong><small>Exact duplicate records</small></div>
        <div><span>Feature types</span><strong>{analysis.summary.numeric_columns} numeric · {analysis.summary.categorical_columns} categorical</strong><small>{analysis.summary.column_count} columns analyzed</small></div>
        <details className="quality-explanation"><summary>How the quality score is calculated</summary><p>100 minus the percentage of missing cells and the percentage of duplicate rows, bounded at 0. This is a data-quality heuristic, not a model-performance score.</p></details>
      </section>}
      {chartsError && <Notice kind="error">{chartsError}</Notice>}
      <section className="dashboard-section">
        <div className="dashboard-section-heading"><div><span className="eyebrow">Dataset intelligence</span><h2>Explore the selected data</h2></div><Link to={selectedDataset ? `/datasets?datasetId=${selectedDataset.id}` : '/datasets'}>Open analyzer <Icon name="arrow" size={15}/></Link></div>
        {chartsLoading && <div className="loading-inline" role="status">Building visualizations from the selected dataset…</div>}
        {!selectedDataset && <EmptyState title="No dataset to visualize" description="Upload a CSV to see its actual feature distributions, target classes, correlations, and quality findings." action={<Link className="secondary-action" to="/datasets">Open Dataset Analyzer</Link>}/>}
        {selectedDataset && !chartsLoading && <div className="dashboard-intelligence-grid">
          <section className="surface chart-surface dashboard-chart-card">
            <div className="surface-heading"><div><span>{targetChart ? `Target column: ${targetChart.column}` : selectedDataset.task_type === 'regression' ? 'Regression target' : 'Selected dataset'}</span><h3>Target / class distribution</h3></div></div>
            {targetChart?.categories?.length ? <div className="dashboard-chart-height"><ResponsiveContainer><BarChart data={targetChart.categories}><CartesianGrid stroke="#213448" strokeDasharray="3 5"/><XAxis dataKey="label" stroke="#7f94a8" tickLine={false}/><YAxis allowDecimals={false} stroke="#7f94a8" tickLine={false}/><Tooltip contentStyle={{ background: '#111e2b', border: '1px solid #26394a' }}/><Bar dataKey="count" name="Rows" fill="#28c7ba" radius={[4, 4, 0, 0]}/></BarChart></ResponsiveContainer></div> : <EmptyState title={selectedDataset.task_type === 'regression' ? 'Regression target has no class distribution' : 'No target distribution available'} description="A class chart is shown only for a selected, valid categorical target with at most 50 classes. Regression targets are not shown as class distributions."/ >}
          </section>
          <section className="surface chart-surface dashboard-chart-card">
            <div className="surface-heading"><div><span>Actual CSV values · up to 10 numeric columns analyzed</span><h3>Numeric feature distribution</h3></div>
              {numericDistributions.length > 0 && <select aria-label="Numeric feature" value={selectedNumeric?.column || ''} onChange={event => setNumericColumn(event.target.value)}>{numericDistributions.map(item => <option key={item.column} value={item.column}>{item.column}</option>)}</select>}
            </div>
            {selectedNumeric?.bins.length ? <div className="dashboard-chart-height"><ResponsiveContainer><BarChart data={selectedNumeric.bins.map(bin => ({ range: `${bin.start.toPrecision(3)}–${bin.end.toPrecision(3)}`, count: bin.count }))}><CartesianGrid stroke="#213448" strokeDasharray="3 5"/><XAxis dataKey="range" stroke="#7f94a8" tickLine={false} interval="preserveStartEnd"/><YAxis allowDecimals={false} stroke="#7f94a8" tickLine={false}/><Tooltip contentStyle={{ background: '#111e2b', border: '1px solid #26394a' }}/><Bar dataKey="count" name="Rows" fill="#6d72f5" radius={[3, 3, 0, 0]}/></BarChart></ResponsiveContainer></div> : <EmptyState title="No numeric distribution available" description="Numeric histograms appear when the selected CSV contains usable numeric features."/>}
          </section>
          <section className="surface chart-surface dashboard-chart-card">
            <div className="surface-heading"><div><span>Top values returned by analysis</span><h3>Categorical distribution</h3></div>
              {categoricalDistributions.length > 0 && <select aria-label="Categorical feature" value={selectedCategorical?.column || ''} onChange={event => setCategoricalColumn(event.target.value)}>{categoricalDistributions.map(item => <option key={item.column} value={item.column}>{item.column}</option>)}</select>}
            </div>
            {selectedCategorical?.categories.length ? <div className="dashboard-chart-height"><ResponsiveContainer><BarChart data={selectedCategorical.categories}><CartesianGrid stroke="#213448" strokeDasharray="3 5"/><XAxis dataKey="label" stroke="#7f94a8" tickLine={false}/><YAxis allowDecimals={false} stroke="#7f94a8" tickLine={false}/><Tooltip contentStyle={{ background: '#111e2b', border: '1px solid #26394a' }}/><Bar dataKey="count" name="Rows" fill="#f6b84a" radius={[3, 3, 0, 0]}/></BarChart></ResponsiveContainer></div> : <EmptyState title="No categorical distribution available" description="Category counts are derived from the selected dataset's most frequent values."/>}
          </section>
          <section className="surface chart-surface dashboard-chart-card">
            <div className="surface-heading"><div><span>Missing-value counts from CSV analysis</span><h3>Missing values by column</h3></div></div>
            {missingValues.length ? <div className="dashboard-chart-height"><ResponsiveContainer><BarChart data={missingValues} layout="vertical" margin={{ left: 16 }}><CartesianGrid stroke="#213448" strokeDasharray="3 5"/><XAxis type="number" allowDecimals={false} stroke="#7f94a8"/><YAxis type="category" dataKey="column" width={90} stroke="#7f94a8" tick={{ fontSize: 10 }}/><Tooltip contentStyle={{ background: '#111e2b', border: '1px solid #26394a' }}/><Bar dataKey="count" name="Missing" fill="#f26d8a" radius={[0, 3, 3, 0]}/></BarChart></ResponsiveContainer></div> : <EmptyState title="No missing values detected" description="The selected dataset analysis reports zero missing cells."/>}
          </section>
          <section className="surface chart-surface dashboard-chart-card">
            <div className="surface-heading"><div><span>IQR-based counts from saved analysis</span><h3>Potential outliers</h3></div></div>
            {outliers.length ? <div className="dashboard-chart-height"><ResponsiveContainer><BarChart data={outliers} layout="vertical" margin={{ left: 16 }}><CartesianGrid stroke="#213448" strokeDasharray="3 5"/><XAxis type="number" allowDecimals={false} stroke="#7f94a8"/><YAxis type="category" dataKey="column" width={90} stroke="#7f94a8" tick={{ fontSize: 10 }}/><Tooltip contentStyle={{ background: '#111e2b', border: '1px solid #26394a' }}/><Bar dataKey="count" name="Outlier rows" fill="#f6b84a" radius={[0, 3, 3, 0]}/></BarChart></ResponsiveContainer></div> : <EmptyState title="No outliers identified" description="No numeric values were outside the analysis service's 1.5×IQR bounds."/>}
          </section>
          <section className="surface chart-surface dashboard-chart-card dashboard-correlation-card">
            <div className="surface-heading"><div><span>Numeric features · at most 10 columns</span><h3>Correlation heatmap</h3></div></div>
            {charts?.correlation_matrix?.columns && charts.correlation_matrix.columns.length > 1 ? <div className="correlation-table-wrap"><table className="correlation-table"><thead><tr><th></th>{charts.correlation_matrix.columns.map(column => <th key={column} scope="col">{column}</th>)}</tr></thead><tbody>{charts.correlation_matrix.values.map((row, rowIndex) => <tr key={charts.correlation_matrix?.columns[rowIndex]}><th scope="row">{charts.correlation_matrix?.columns[rowIndex]}</th>{row.map((value, columnIndex) => <td key={`${rowIndex}-${columnIndex}`} title={value === null ? 'Not available' : value.toFixed(3)} style={{ backgroundColor: value === null ? '#111e2b' : `rgba(40,199,186,${Math.max(.06, Math.abs(value) * .48)})` }}>{value === null ? '—' : value.toFixed(2)}</td>)}</tr>)}</tbody></table></div> : <EmptyState title="Correlation matrix unavailable" description="At least two numeric features with usable values are needed to calculate pairwise correlations."/>}
          </section>
        </div>}
      </section>
      <div className="dashboard-ml-grid">
        <section className="surface chart-surface">
          <div className="surface-heading"><div><span>{selectedModel ? `${selectedModel.task_type} · test split` : 'Saved AutoML evaluations'}</span><h2>Model performance</h2></div><Link to="/automl">Open AutoML <Icon name="arrow" size={15}/></Link></div>
          {selectedModel && visiblePerformance.length ? <div className="dashboard-performance">
            <div className="dashboard-model-name"><strong>{selectedModel.model_name}</strong><small>{selectedModel.algorithm} · {selectedModel.status} · {selectedModel.metrics?.testing_rows ?? '—'} test rows</small></div>
            <div className="dashboard-performance-metrics">{visiblePerformance.map(([key, label]) => <div key={key}><small>{label}</small><strong>{Number(testMetrics[key]).toFixed(3)}</strong></div>)}</div>
            <p className="dashboard-footnote">{selectedModel.task_type === 'classification' ? 'Classification metrics are reported from the saved test split; unavailable metrics are omitted.' : 'Regression metrics are reported from the saved test split and are not mixed with classification scores.'}</p>
          </div> : <EmptyState title="No evaluation metrics available" description="Completed AutoML models with saved test metrics will appear here." action={<Link className="secondary-action" to={selectedDataset ? `/automl?datasetId=${selectedDataset.id}` : '/automl'}>Train or evaluate a model</Link>}/>}
        </section>
        <section className="surface chart-surface">
          <div className="surface-heading"><div><span>{selectedModel ? `${selectedModel.task_type} validation scores` : 'Saved experiment comparisons'}</span><h2>Model comparison</h2></div></div>
          {comparisonData.length ? <div className="dashboard-chart-height"><ResponsiveContainer><BarChart data={comparisonData} layout="vertical" margin={{ left: 12, right: 12 }}><CartesianGrid stroke="#213448" strokeDasharray="3 5"/><XAxis type="number" stroke="#7f94a8"/><YAxis type="category" dataKey="algorithm" width={125} stroke="#7f94a8" tick={{ fontSize: 10 }}/><Tooltip contentStyle={{ background: '#111e2b', border: '1px solid #26394a' }}/><Bar dataKey="score" name="Validation score" fill="#28c7ba" radius={[0, 4, 4, 0]}/></BarChart></ResponsiveContainer></div> : <EmptyState title="No comparison data saved" description="Algorithm comparison scores are shown only when they were returned and saved by AutoML."/>}
        </section>
      </div>
      <div className="dashboard-grid">
        <section className="surface chart-surface">
          <div className="surface-heading"><div><span>Sample scope: latest {predictions.length} saved prediction records</span><h2>Prediction activity by day</h2></div><Link to="/fraud">Open history <Icon name="arrow" size={15}/></Link></div>
          {trendData.length ? <div className="chart-height"><ResponsiveContainer><LineChart data={trendData}><CartesianGrid stroke="#213448" strokeDasharray="3 5"/><XAxis dataKey="name" stroke="#7f94a8" tickLine={false}/><YAxis allowDecimals={false} stroke="#7f94a8" tickLine={false}/><Tooltip contentStyle={{ background: '#111e2b', border: '1px solid #26394a', borderRadius: 10 }}/><Line type="monotone" dataKey="value" name="Predictions" stroke="#28c7ba" strokeWidth={3} dot={{ fill: '#28c7ba', r: 4 }}/></LineChart></ResponsiveContainer></div> : <EmptyState title="No prediction activity yet" description="Recorded fraud-model predictions will appear here." action={<Link className="secondary-action" to="/fraud">Make a prediction</Link>}/>}
        </section>
        <section className="surface chart-surface dashboard-target-summary">
          <div className="surface-heading"><div><span>{fraudStats ? 'Verified fraud labels' : 'Selected dataset target'}</span><h2>{fraudStats ? 'Fraud label summary' : 'Target / class summary'}</h2></div></div>
          {targetChart ? <div className="dashboard-target-copy"><strong>{targetChart.column}</strong><p>{targetChart.categories.length} observed classes · {fraudTotal.toLocaleString()} labeled rows in the chart.</p>{fraudStats && <p>{fraudStats.cases.toLocaleString()} positive fraud labels ({fraudStats.rate.toFixed(2)}%).</p>}</div> : <EmptyState title="No target summary" description="This dataset has no valid categorical target distribution. Regression targets remain numeric features."/>}
        </section>
      </div>
      <div className="dashboard-lists">
        <section className="surface activity-surface">
          <div className="surface-heading"><div><span>Latest saved uploads</span><h2>Datasets</h2></div><Link to="/datasets">View datasets <Icon name="arrow" size={15}/></Link></div>
          {datasets.length ? <div className="compact-list">{datasets.slice(0, 4).map(dataset => <Link key={dataset.id} to={`/datasets?datasetId=${dataset.id}`}><span><strong>{dataset.original_filename}</strong><small>{dataset.row_count.toLocaleString()} rows · {dataset.column_count} columns · {dataset.status}</small></span><Icon name="chevron" size={15}/></Link>)}</div> : <EmptyState title="No datasets yet" description="Upload a CSV to begin the analysis workflow." action={<Link className="secondary-action" to="/datasets">Upload CSV</Link>}/>}
        </section>
        <section className="surface activity-surface">
          <div className="surface-heading"><div><span>Saved experiments</span><h2>AutoML models</h2></div><Link to="/automl">Open AutoML <Icon name="arrow" size={15}/></Link></div>
          {models.length ? <div className="compact-list">{models.slice(0, 4).map(model => <Link key={model.id} to={`/automl?modelId=${model.id}`}><span><strong>{model.model_name}</strong><small>{model.algorithm} · {model.task_type} · {model.status}</small></span><Icon name="chevron" size={15}/></Link>)}</div> : <EmptyState title="No saved models" description="Train a model after selecting an analyzed dataset." action={<Link className="secondary-action" to="/automl">Open AutoML</Link>}/>}
        </section>
        <section className="surface activity-surface">
          <div className="surface-heading"><div><span>Generated documents</span><h2>Reports</h2></div><Link to="/reports">View reports <Icon name="arrow" size={15}/></Link></div>
          {reports.length ? <div className="compact-list">{reports.slice(0, 4).map(report => <Link key={report.id} to={`/reports?reportId=${report.id}`}><span><strong>{report.title}</strong><small>{report.report_type.replace(/_/g, ' ')} · {report.status}</small></span><Icon name="chevron" size={15}/></Link>)}</div> : <EmptyState title="No reports generated" description="Create a report from a dataset, model, or saved prediction." action={<Link className="secondary-action" to="/reports">Open reports</Link>}/>}
        </section>
        <section className="surface activity-surface">
          <div className="surface-heading"><div><span>Latest saved results</span><h2>Predictions</h2></div><Link to="/fraud">View history <Icon name="arrow" size={15}/></Link></div>
          {recentPredictions.length ? <div className="compact-list">{recentPredictions.slice(0, 4).map(item => <Link key={item.id} to={`/assistant?predictionId=${item.id}`}><span><strong>Prediction #{item.id}</strong><small>{item.risk_category || item.prediction_type} · {item.created_at ? new Date(item.created_at).toLocaleString() : 'Date unavailable'}</small></span><Icon name="chevron" size={15}/></Link>)}</div> : <EmptyState title="No saved predictions" description="Run the fraud detection model to record a prediction." action={<Link className="secondary-action" to="/fraud">Open Fraud Detection</Link>}/>}
        </section>
      </div>
    </>}
  </>
}

function LegacyFraudPage() {
  const [tab, setTab] = useState<'single' | 'batch'>('single')
  const [values, setValues] = useState<Record<string, string>>(
    Object.fromEntries(FRAUD_FEATURES.map(feature => [feature, ''])),
  )
  const [batch, setBatch] = useState('')
  const [result, setResult] = useState<any>(null)
  const [history, setHistory] = useState<Prediction[]>([])
  const [loading, setLoading] = useState(false)
  const [historyLoading, setHistoryLoading] = useState(true)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const csvRef = useRef<HTMLInputElement>(null)
  const loadHistory = async () => {
    setHistoryLoading(true)
    try {
      const response = await api('/fraud/history?per_page=20')
      setHistory(response.data || [])
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Prediction history could not be loaded.')
    } finally {
      setHistoryLoading(false)
    }
  }
  useEffect(() => { void loadHistory() }, [])

  const submitSingle = async (event: FormEvent) => {
    event.preventDefault()
    setLoading(true)
    setError('')
    setSuccess('')
    try {
      const transaction = Object.fromEntries(
        Object.entries(values).map(([key, value]) => [key, Number(value)]),
      )
      const response = await api('/fraud/predict', { method: 'POST', body: JSON.stringify(transaction) })
      setResult({ ...response.data, historyId: response.history_id })
      setSuccess('Prediction completed and saved to your history.')
      await loadHistory()
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Prediction could not be completed.')
    } finally {
      setLoading(false)
    }
  }

  const submitBatch = async (event: FormEvent) => {
    event.preventDefault()
    setLoading(true)
    setError('')
    setSuccess('')
    try {
      const transactions = validateFraudTransactions(JSON.parse(batch))
      if (transactions.length > 500) throw new Error('A batch cannot exceed 500 transactions.')
      const response = await api('/fraud/predict/batch', {
        method: 'POST',
        body: JSON.stringify({ transactions }),
      })
      setResult({ batch: response.data, count: response.count, historyIds: response.history_ids })
      setSuccess(`${response.count} predictions completed and saved to your history.`)
      await loadHistory()
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Batch predictions could not be completed.')
    } finally {
      setLoading(false)
    }
  }

  const importCsv = async (file?: File) => {
    if (!file) return
    setError('')
    setSuccess('')
    try {
      const transactions = parseFraudCsv(await file.text())
      setBatch(JSON.stringify(transactions, null, 2))
      setSuccess(`${transactions.length} transactions imported from CSV. Review them before submitting.`)
    } catch (parseError) {
      setError(parseError instanceof Error ? parseError.message : 'CSV could not be imported.')
    } finally {
      if (csvRef.current) csvRef.current.value = ''
    }
  }

  const createPredictionReport = async (predictionId: number | string) => {
    setError('')
    setSuccess('')
    try {
      const response = await api('/reports/generate', {
        method: 'POST',
        body: JSON.stringify({ prediction_id: predictionId }),
      })
      setSuccess(`Report generated: ${response.report.title}.`)
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Prediction report could not be generated.')
    }
  }

  return <>
    <PageHeader title="Fraud detection" description="Use the FraudShield fraud model. AutoML models have a separate prediction form in AutoML Studio." action={<Link className="secondary-action" to="/datasets"><Icon name="database"/>Analyze a dataset</Link>}/>
    {error && <Notice kind="error">{error}</Notice>}
    {success && <Notice kind="success">{success}</Notice>}
    <div className="fraud-layout">
      <section className="surface transaction-form">
        <div className="surface-heading"><div><span>FraudShield supervised model</span><h2>Transaction details</h2></div><div className="segmented" role="group" aria-label="Prediction input type"><button className={tab === 'single' ? 'active' : ''} onClick={() => setTab('single')} aria-pressed={tab === 'single'}>Single</button><button className={tab === 'batch' ? 'active' : ''} onClick={() => setTab('batch')} aria-pressed={tab === 'batch'}>Batch</button></div></div>
        {tab === 'single' ? <form onSubmit={submitSingle}>
          <Notice kind="info">Provide the same feature representation used to train this model: <strong>Time</strong>, PCA-transformed <strong>V1–V28</strong>, and <strong>Amount</strong>. These values are not raw card details.</Notice>
          <div className="field-grid">
            {(['Time', 'Amount'] as const).map(feature => <label key={feature}>{feature}<input aria-label={feature} type="number" step="any" value={values[feature]} onChange={event => setValues({ ...values, [feature]: event.target.value })} required/></label>)}
          </div>
          <div className="feature-grid">{FRAUD_FEATURES.filter(feature => feature.startsWith('V')).map(feature => <label key={feature}>{feature}<input aria-label={feature} type="number" step="any" value={values[feature]} onChange={event => setValues({ ...values, [feature]: event.target.value })} required/></label>)}</div>
          <button className="primary-action full-action" disabled={loading}><Icon name={loading ? 'shield' : 'play'}/>{loading ? 'Analyzing transaction…' : 'Analyze transaction'}</button>
        </form> : <form onSubmit={submitBatch}>
          <Notice kind="info">Import a CSV or paste JSON. Headers and object keys must contain exactly Time, V1–V28, and Amount; every value must be finite numeric data. The file is parsed in your browser and sent to the existing JSON batch API.</Notice>
          <div className="batch-tools">
            <button type="button" className="secondary-action" onClick={() => setBatch(FRAUD_BATCH_EXAMPLE)}>Load complete JSON example</button>
            <button type="button" className="secondary-action" onClick={() => csvRef.current?.click()}><Icon name="upload"/>Import CSV</button>
            <input ref={csvRef} type="file" accept=".csv,text/csv" hidden onChange={event => void importCsv(event.target.files?.[0])}/>
          </div>
          <label className="textarea-label">Transactions JSON<textarea aria-label="Transactions JSON" value={batch} onChange={event => setBatch(event.target.value)} placeholder={FRAUD_BATCH_EXAMPLE} rows={18} required/></label>
          <button className="primary-action full-action" disabled={loading}>{loading ? 'Processing batch…' : 'Analyze batch'}</button>
        </form>}
      </section>
      <aside className="fraud-result-column">
        <section className="surface risk-result">
          <div className="surface-heading"><div><span>Actual model response</span><h2>Risk assessment</h2></div></div>
          {!result ? <EmptyState icon="shield" title="Awaiting analysis" description="A result will appear here after a model prediction."/> : result.batch ? <div className="batch-result">
            <strong>{result.count}</strong><span>transactions analyzed</span>
            <div className="batch-list">{result.batch.map((item: any, index: number) => <div key={index}><span>#{index + 1}</span><strong>{(Number(item.fraud_probability || 0) * 100).toFixed(1)}%</strong><small>{item.result}</small></div>)}</div>
            {result.historyIds?.[0] && <Link className="secondary-action" to={`/assistant?predictionId=${result.historyIds[0]}`}>Ask AI about first result</Link>}
          </div> : <>
            <div className="probability-ring" style={{ '--probability': `${(result.fraud_probability || 0) * 360}deg` } as React.CSSProperties}><div><strong>{(result.fraud_probability * 100).toFixed(1)}%</strong><span>Fraud probability</span></div></div>
            <div className={`risk-status ${result.prediction === 1 ? 'danger' : 'safe'}`}><Icon name={result.prediction === 1 ? 'alert' : 'check'}/><div><strong>{result.result}</strong><small>{result.risk_category || 'Model classification'}</small></div></div>
            {result.recommendation && <p className="model-explanation">{result.recommendation}</p>}
            {result.historyId && <div className="result-actions"><button className="secondary-action" onClick={() => void createPredictionReport(result.historyId)}><Icon name="report"/>Generate report</button><Link className="secondary-action" to={`/assistant?predictionId=${result.historyId}`}><Icon name="chat"/>Ask AI about this</Link></div>}
          </>}
        </section>
      </aside>
    </div>
    <section className="surface history-surface">
      <div className="surface-heading"><div><span>Saved predictions</span><h2>Recent activity</h2></div><button className="secondary-action" onClick={() => download('/fraud/history/export', 'fraudshield_prediction_history.csv')}><Icon name="download"/>Export CSV</button></div>
      {historyLoading ? <div className="loading-inline" role="status">Loading prediction history…</div> : history.length ? <div className="table-wrap"><table><thead><tr><th>ID</th><th>Type</th><th>Probability</th><th>Risk category</th><th>Created</th><th>Actions</th></tr></thead><tbody>{history.map(item => <tr key={item.id}><td>#{item.id}</td><td>{item.prediction_type}</td><td>{(item.fraud_probability * 100).toFixed(2)}%</td><td><span className={`risk-pill ${item.predicted_class === 1 ? 'high' : 'low'}`}>{item.risk_category || '—'}</span></td><td>{item.created_at ? new Date(item.created_at).toLocaleString() : '—'}</td><td className="table-actions"><Link to={`/assistant?predictionId=${item.id}`} aria-label={`Ask AI about prediction ${item.id}`}><Icon name="chat"/></Link><button onClick={() => void createPredictionReport(item.id)} aria-label={`Generate report for prediction ${item.id}`}><Icon name="report"/></button></td></tr>)}</tbody></table></div> : <EmptyState title="No prediction history" description="Saved fraud-model predictions will appear here."/>}
    </section>
  </>
}

function CorrelationTable({ matrix }: { matrix: { columns: string[]; values: Array<Array<number | null>> } }) {
  if (!matrix.columns.length) return <EmptyState title="No correlation data" description="At least one numeric column is needed."/>
  return <div className="table-wrap correlation-wrap"><table className="correlation-table">
    <thead><tr><th>Column</th>{matrix.columns.map(column => <th key={column}>{column}</th>)}</tr></thead>
    <tbody>{matrix.values.map((row, rowIndex) => <tr key={matrix.columns[rowIndex]}><th>{matrix.columns[rowIndex]}</th>{row.map((value, colIndex) => <td key={matrix.columns[colIndex]} title={value === null ? 'Not available' : `Correlation: ${value.toFixed(3)}`} style={{ backgroundColor: value === null ? undefined : `rgba(40, 199, 186, ${Math.abs(value) * 0.45})` }}>{value === null ? '—' : value.toFixed(2)}</td>)}</tr>)}</tbody>
  </table></div>
}

function DatasetPage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [selected, setSelected] = useState<Dataset | null>(null)
  const [preview, setPreview] = useState<any>(null)
  const [analysis, setAnalysis] = useState<DatasetAnalysis | null>(null)
  const [charts, setCharts] = useState<any>(null)
  const [loading, setLoading] = useState(false)
  const [historyLoading, setHistoryLoading] = useState(true)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [numericColumn, setNumericColumn] = useState('')
  const [categoricalColumn, setCategoricalColumn] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)
  const requestedId = searchParams.get('datasetId')

  const load = async () => {
    setHistoryLoading(true)
    try {
      const response = await api('/datasets/history?per_page=100')
      setDatasets(response.datasets || [])
      return response.datasets || []
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Dataset history could not be loaded.')
      return []
    } finally {
      setHistoryLoading(false)
    }
  }

  const inspect = async (dataset: Dataset) => {
    setSelected(dataset)
    setPreview(null)
    setAnalysis(null)
    setCharts(null)
    setError('')
    setSuccess('')
    setLoading(true)
    try {
      setSearchParams({ datasetId: String(dataset.id) }, { replace: true })
      const previewResponse = await api(`/datasets/${dataset.id}/preview`)
      setPreview(previewResponse)
      if (dataset.status === 'ready') {
        const analysisResponse = await api(`/datasets/${dataset.id}/analyze`, { method: 'POST' })
        setAnalysis(analysisResponse.analysis)
        const chartResponse = await api(`/datasets/${dataset.id}/charts`)
        setCharts(chartResponse.charts)
        setNumericColumn(chartResponse.charts.numeric_distributions?.[0]?.column || '')
        setCategoricalColumn(chartResponse.charts.categorical_distributions?.[0]?.column || '')
      }
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Dataset could not be opened.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { void load() }, [])
  useEffect(() => {
    if (!requestedId || !datasets.length) return
    const dataset = datasets.find(item => String(item.id) === requestedId)
    if (dataset && selected?.id !== dataset.id) void inspect(dataset)
  }, [requestedId, datasets])

  const upload = async (file?: File) => {
    if (!file) return
    setLoading(true)
    setError('')
    setSuccess('')
    try {
      const form = new FormData()
      form.append('file', file)
      const response = await api('/datasets/upload', { method: 'POST', body: form })
      const dataset = response.dataset as Dataset
      retainDatasetFile(getWorkspaceKey(), dataset.id, file)
      setSelected(dataset)
      setDatasets(previous => [dataset, ...previous.filter(item => item.id !== dataset.id)])
      setSearchParams({ datasetId: String(dataset.id) }, { replace: true })
      setSuccess(`${dataset.original_filename} was analyzed temporarily. Loading its preview…`)
      await inspect(dataset)
      setSuccess(`${dataset.original_filename} was analyzed in temporary memory. Its original file remains only in this browser session for AutoML.`)
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Dataset upload failed.')
    } finally {
      setLoading(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  const analyze = async () => {
    if (!selected) return
    setLoading(true)
    setError('')
    setSuccess('')
    try {
      const response = await api(`/datasets/${selected.id}/analyze`, { method: 'POST' })
      const chartResponse = await api(`/datasets/${selected.id}/charts`)
      setAnalysis(response.analysis)
      setCharts(chartResponse.charts)
      setNumericColumn(chartResponse.charts.numeric_distributions?.[0]?.column || '')
      setCategoricalColumn(chartResponse.charts.categorical_distributions?.[0]?.column || '')
      setDatasets(previous => previous.map(item => item.id === selected.id ? { ...item, status: 'ready' } : item))
      setSuccess('Dataset analysis completed using the uploaded data.')
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Dataset analysis failed.')
    } finally {
      setLoading(false)
    }
  }

  const generateReport = async () => {
    if (!selected) return
    setLoading(true)
    setError('')
    setSuccess('')
    try {
      const response = await api('/reports/generate', {
        method: 'POST',
        body: JSON.stringify({ dataset_id: selected.id }),
      })
      setSuccess(`Dataset report generated: ${response.report.title}.`)
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Dataset report generation failed.')
    } finally {
      setLoading(false)
    }
  }

  const histogram = charts?.numeric_distributions?.find((item: any) => item.column === numericColumn)
  const categoryChart = charts?.categorical_distributions?.find((item: any) => item.column === categoricalColumn)
  const targetChart = charts?.target_distribution
  const summary = analysis?.summary
  const cells = summary ? summary.row_count * summary.column_count : 0
  const missingPenalty = cells ? (summary!.total_missing_values / cells) * 100 : 0
  const duplicatePenalty = summary?.row_count ? (summary.duplicate_rows / summary.row_count) * 100 : 0

  return <>
    <PageHeader title="Dataset Analyzer" description="Upload, preview, analyze, and continue with the same dataset."/>
    {error && <Notice kind="error">{error}</Notice>}
    {success && <Notice kind="success">{success}</Notice>}
    <div className="dataset-layout">
      <section className="surface dataset-upload">
        <div className="surface-heading"><div><span>Source data</span><h2>Upload CSV</h2></div></div>
        <button className={`drop-zone ${dragging ? 'dragging' : ''}`} onClick={() => fileRef.current?.click()} onDragOver={event => { event.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)} onDrop={event => { event.preventDefault(); setDragging(false); void upload(event.dataTransfer.files[0]) }} disabled={loading}>
          <span className="drop-icon"><Icon name="upload" size={25}/></span><strong>{loading ? 'Uploading or analyzing…' : 'Drop a CSV file here'}</strong><span>or click to browse</span>
          {loading && <progress aria-label="Upload or analysis in progress"/>}
        </button>
        <input ref={fileRef} type="file" accept=".csv,text/csv" hidden onChange={event => void upload(event.target.files?.[0])}/>
      </section>
      <section className="surface dataset-list">
        <div className="surface-heading"><div><span>Current browser workspace</span><h2>Temporary datasets</h2></div></div>
        {historyLoading ? <div className="loading-inline" role="status">Loading datasets…</div> : datasets.length ? <div className="dataset-items">{datasets.map(dataset => <button key={dataset.id} className={selected?.id === dataset.id ? 'selected' : ''} onClick={() => void inspect(dataset)} aria-pressed={selected?.id === dataset.id}><span className="file-icon">CSV</span><span><strong>{dataset.original_filename}</strong><small>{dataset.row_count?.toLocaleString() || 0} rows · {dataset.status}</small></span><Icon name="chevron" size={15}/></button>)}</div> : <EmptyState title="No datasets" description="Upload a CSV to start the real analysis workflow."/>}
      </section>
      <section className="surface preview-surface">
        <div className="surface-heading">
          <div><span>Structured preview</span><h2>{selected?.original_filename || 'Dataset preview'}</h2></div>
          {selected && <div className="inline-actions">
            <button className="secondary-action" onClick={() => void inspect(selected)} disabled={loading}><Icon name="play"/>Refresh preview</button>
            {!analysis && <button className="primary-action" onClick={() => void analyze()} disabled={loading}><Icon name="play"/>Analyze dataset</button>}
          </div>}
        </div>
        {loading && selected && !preview ? <div className="loading-inline" role="status">Loading a secure preview…</div> : preview ? <>
          <p className="preview-caption">Showing {preview.preview_row_count} of {selected?.row_count.toLocaleString()} rows · {preview.columns.length} columns</p>
          <div className="table-wrap"><table><thead><tr>{preview.columns.map((column: string) => <th key={column}>{column}</th>)}</tr></thead><tbody>{preview.rows.map((row: Record<string, unknown>, index: number) => <tr key={index}>{preview.columns.map((column: string) => <td key={column}>{String(row[column] ?? '—')}</td>)}</tr>)}</tbody></table></div>
        </> : <EmptyState title="Select a dataset" description="Choose a dataset or upload a CSV to preview its real rows."/>}
      </section>
    </div>

    {analysis && summary && <div className="analysis-grid">
      <section className="surface quality-surface">
        <div className="quality-score"><div><strong>{summary.quality_score.toFixed(0)}</strong><span>/100</span></div><h2>Dataset quality</h2><p>Calculated from missing-cell and duplicate-row penalties.</p></div>
        <div className="quality-metrics"><span><small>Rows × columns</small><strong>{summary.row_count.toLocaleString()} × {summary.column_count}</strong></span><span><small>Numeric columns</small><strong>{summary.numeric_columns}</strong></span><span><small>Missing cells</small><strong>{summary.total_missing_values.toLocaleString()}</strong></span><span><small>Duplicate rows</small><strong>{summary.duplicate_rows.toLocaleString()}</strong></span></div>
        <details className="quality-explanation"><summary>How this score is calculated</summary><p>Score = max(0, 100 − missing cells ÷ total cells × 100 − duplicate rows ÷ rows × 100). Current penalties: {missingPenalty.toFixed(2)} points for missing cells and {duplicatePenalty.toFixed(2)} points for duplicates. This is a data-quality heuristic, not model accuracy.</p></details>
      </section>
      <section className="surface chart-surface dataset-chart">
        <div className="surface-heading"><div><span>Numeric distribution</span><h2>Histogram</h2></div><select aria-label="Numeric histogram column" value={numericColumn} onChange={event => setNumericColumn(event.target.value)}>{(charts?.numeric_distributions || []).map((item: any) => <option key={item.column} value={item.column}>{item.column}</option>)}</select></div>
        {histogram ? <div className="chart-height"><ResponsiveContainer><BarChart data={histogram.bins}><CartesianGrid stroke="#213448" strokeDasharray="3 5"/><XAxis dataKey="start" stroke="#7f94a8"/><YAxis allowDecimals={false} stroke="#7f94a8"/><Tooltip contentStyle={{ background: '#111e2b', border: '1px solid #26394a', borderRadius: 10 }}/><Bar dataKey="count" fill="#28c7ba" radius={[4, 4, 0, 0]}/></BarChart></ResponsiveContainer></div> : <EmptyState title="No numeric histogram" description="The analysis returned no numeric distribution data."/>}
      </section>
      <section className="surface chart-surface dataset-chart">
        <div className="surface-heading"><div><span>Categorical distribution</span><h2>Category counts</h2></div><select aria-label="Categorical chart column" value={categoricalColumn} onChange={event => setCategoricalColumn(event.target.value)}>{(charts?.categorical_distributions || []).map((item: any) => <option key={item.column} value={item.column}>{item.column}</option>)}</select></div>
        {categoryChart ? <div className="chart-height"><ResponsiveContainer><BarChart data={categoryChart.categories}><CartesianGrid stroke="#213448" strokeDasharray="3 5"/><XAxis dataKey="label" stroke="#7f94a8"/><YAxis allowDecimals={false} stroke="#7f94a8"/><Tooltip contentStyle={{ background: '#111e2b', border: '1px solid #26394a', borderRadius: 10 }}/><Bar dataKey="count" fill="#6d72f5" radius={[4, 4, 0, 0]}/></BarChart></ResponsiveContainer></div> : <EmptyState title="No categorical distribution" description="The analysis returned no categorical distribution data."/>}
      </section>
      <section className="surface chart-surface dataset-chart">
        <div className="surface-heading"><div><span>Recognized target or class column</span><h2>{targetChart?.column || 'Target distribution'}</h2></div></div>
        {targetChart ? <div className="chart-height"><ResponsiveContainer><BarChart data={targetChart.categories}><CartesianGrid stroke="#213448" strokeDasharray="3 5"/><XAxis dataKey="label" stroke="#7f94a8"/><YAxis allowDecimals={false} stroke="#7f94a8"/><Tooltip contentStyle={{ background: '#111e2b', border: '1px solid #26394a', borderRadius: 10 }}/><Bar dataKey="count" fill="#f6b84a" radius={[4, 4, 0, 0]}/></BarChart></ResponsiveContainer></div> : <EmptyState title="No valid target distribution" description="The backend did not identify a recognized target or class column with 2–50 usable categories."/>}
      </section>
      <section className="surface detail-surface">
        <div className="surface-heading"><div><span>Per-column results</span><h2>Types, missing values, and statistics</h2></div></div>
        <div className="table-wrap column-analysis-table"><table><thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Unique</th><th>Mean</th><th>Median</th><th>Std dev</th><th>Min</th><th>Max</th><th>Flags / top values</th></tr></thead><tbody>
          {analysis.columns.map(column => <tr key={column.name}><td>{column.name}</td><td>{column.inferred_type} <small>({column.data_type})</small></td><td>{column.missing_values.toLocaleString()} ({column.missing_percentage}%)</td><td>{column.unique_values.toLocaleString()}</td><td>{column.statistics?.mean ?? '—'}</td><td>{column.statistics?.median ?? '—'}</td><td>{column.statistics?.standard_deviation ?? '—'}</td><td>{column.statistics?.minimum ?? '—'}</td><td>{column.statistics?.maximum ?? '—'}</td><td>{column.is_constant ? 'Constant' : ''}{column.is_identifier ? ' Potential identifier' : ''}{column.top_values ? Object.entries(column.top_values).map(([label, count]) => `${label}: ${count}`).join('; ') : column.statistics ? `Outliers: ${column.statistics.outlier_count ?? 0}; invalid: ${column.statistics.invalid_value_count ?? 0}` : ''}</td></tr>)}
        </tbody></table></div>
      </section>
      <section className="surface detail-surface">
        <div className="surface-heading"><div><span>Numeric relationships</span><h2>Correlation matrix</h2></div></div>
        {charts?.correlation_matrix ? <CorrelationTable matrix={charts.correlation_matrix}/> : <EmptyState title="No correlation data" description="The backend returned no correlation matrix for this dataset."/>}
      </section>
      <section className="surface insights-surface">
        <div className="surface-heading"><div><span>Automated findings from this analysis</span><h2>Insights</h2></div></div>
        {analysis.insights.length ? <div className="insight-list">{analysis.insights.map((insight, index) => <div key={index}><span><Icon name="check" size={14}/></span><p>{insight}</p></div>)}</div> : <EmptyState title="No generated insights" description="The analysis returned no insights for this dataset."/>}
      </section>
      <section className="surface insights-surface">
        <div className="surface-heading"><div><span>Based on the returned data quality and schema</span><h2>Recommended next steps</h2></div></div>
        {analysis.recommendations?.length ? <div className="insight-list">{analysis.recommendations.map((recommendation, index) => <div key={index}><span><Icon name="arrow" size={14}/></span><p>{recommendation}</p></div>)}</div> : <EmptyState title="No recommendations" description="The backend did not return actionable recommendations."/>}
      </section>
      <section className="surface next-step-surface">
        <div><span className="eyebrow">Analysis complete</span><h2>Continue with this dataset</h2><p>The selected dataset is ready for model training. Choose its target column in AutoML.</p></div>
        <div className="inline-actions">
          <button className="secondary-action" onClick={() => void generateReport()} disabled={loading}><Icon name="report"/>Generate dataset report</button>
          <Link className="primary-action" to={`/automl?datasetId=${selected?.id}`}><Icon name="brain"/>Continue to AutoML</Link>
          <Link className="secondary-action" to={`/assistant?datasetId=${selected?.id}`}><Icon name="chat"/>Ask AI about dataset</Link>
        </div>
      </section>
    </div>}
  </>
}

function AutoMLPage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [models, setModels] = useState<AutoModel[]>([])
  const [datasetId, setDatasetId] = useState(searchParams.get('datasetId') || '')
  const [target, setTarget] = useState('')
  const [task, setTask] = useState<'classification' | 'regression'>('classification')
  const [schema, setSchema] = useState<{ columns: string[]; rows: Array<Record<string, unknown>> } | null>(null)
  const [selectedModel, setSelectedModel] = useState<AutoModel | null>(null)
  const [evaluation, setEvaluation] = useState<any>(null)
  const [predictionFields, setPredictionFields] = useState<Array<{ name: string; type: 'number' | 'boolean' | 'text' }>>([])
  const [predictionValues, setPredictionValues] = useState<Record<string, string>>({})
  const [predictionResult, setPredictionResult] = useState<any>(null)
  const [training, setTraining] = useState(false)
  const [loading, setLoading] = useState(false)
  const [evaluationLoading, setEvaluationLoading] = useState(false)
  const [predicting, setPredicting] = useState(false)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')

  const load = async () => {
    setLoading(true)
    setError('')
    try {
      const [datasetResponse, modelResponse] = await Promise.all([
        api('/datasets/history?per_page=100'),
        api('/automl/models'),
      ])
      setDatasets(datasetResponse.datasets || [])
      setModels(modelResponse.models || [])
      const requestedModel = searchParams.get('modelId')
      const model = (modelResponse.models || []).find((item: AutoModel) => String(item.id) === requestedModel)
      if (model) await loadEvaluation(model)
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'AutoML data could not be loaded.')
    } finally {
      setLoading(false)
    }
  }

  const loadEvaluation = async (model: AutoModel) => {
    setSelectedModel(model)
    setDatasetId(String(model.dataset_id))
    setTarget(model.target_column)
    setTask(model.task_type === 'regression' ? 'regression' : 'classification')
    setEvaluation(null)
    setEvaluationLoading(true)
    setPredictionResult(null)
    setPredictionFields([])
    setPredictionValues({})
    setError('')
    try {
      const [evaluationResponse, previewResponse] = await Promise.all([
        api(`/automl/models/${model.id}/evaluate`),
        api(`/datasets/${model.dataset_id}/preview`),
      ])
      setEvaluation(evaluationResponse.evaluation)
      const featureColumns = (previewResponse.columns as string[]).filter(column => column !== model.target_column)
      const rows = previewResponse.rows as Array<Record<string, unknown>>
      const fields = featureColumns.map(name => {
        const sample = rows.map(row => row[name]).find(value => value !== null && value !== undefined)
        const type = typeof sample === 'number' ? 'number' : typeof sample === 'boolean' ? 'boolean' : 'text'
        return { name, type } as const
      })
      setPredictionFields(fields)
      setPredictionValues(Object.fromEntries(fields.map(field => [field.name, ''])))
      setTarget(model.target_column)
      setSearchParams({
        datasetId: String(model.dataset_id),
        modelId: String(model.id),
      }, { replace: true })
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Model evaluation or schema could not be loaded.')
    } finally {
      setEvaluationLoading(false)
    }
  }

  useEffect(() => { void load() }, [])
  useEffect(() => {
    if (!datasetId) {
      setSchema(null)
      setTarget('')
      return
    }
    let active = true
    setSchema(null)
    setTarget('')
    api(`/datasets/${datasetId}/preview`)
      .then(response => { if (active) setSchema({ columns: response.columns, rows: response.rows }) })
      .catch(requestError => { if (active) setError(requestError instanceof Error ? requestError.message : 'Dataset columns could not be loaded.') })
    return () => { active = false }
  }, [datasetId])
  useEffect(() => {
    if (searchParams.get('datasetId') && searchParams.get('datasetId') !== datasetId) {
      setDatasetId(searchParams.get('datasetId') || '')
    }
  }, [searchParams])

  const train = async (event: FormEvent) => {
    event.preventDefault()
    setTraining(true)
    setError('')
    setSuccess('')
    setEvaluation(null)
    try {
      const sourceFile = getRetainedDatasetFile(getWorkspaceKey(), Number(datasetId))
      if (!sourceFile) {
        throw new Error('The source CSV is no longer available in this browser session. Upload it again before training.')
      }
      const form = new FormData()
      form.append('file', sourceFile)
      form.append('dataset_id', datasetId)
      form.append('target_column', target)
      form.append('task_type', task)
      const response = await api('/automl/train', { method: 'POST', body: form })
      const model = response.model as AutoModel
      setModels(previous => [model, ...previous.filter(existing => existing.id !== model.id)])
      setSelectedModel(model)
      setEvaluationLoading(true)
      const [evaluationResponse, previewResponse] = await Promise.all([
        api(`/automl/models/${model.id}/evaluate`),
        api(`/datasets/${model.dataset_id}/preview`),
      ])
      setEvaluation(evaluationResponse.evaluation)
      const fields = (previewResponse.columns as string[])
        .filter(column => column !== model.target_column)
        .map(name => {
          const sample = (previewResponse.rows as Array<Record<string, unknown>>)
            .map(row => row[name])
            .find(value => value !== null && value !== undefined)
          return { name, type: typeof sample === 'number' ? 'number' : typeof sample === 'boolean' ? 'boolean' : 'text' } as const
        })
      setPredictionFields(fields)
      setPredictionValues(Object.fromEntries(fields.map(field => [field.name, ''])))
      setSearchParams({
        datasetId: String(model.dataset_id),
        modelId: String(model.id),
      }, { replace: true })
      setSuccess('Training completed. Evaluation below uses the held-out test split.')
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'AutoML training or evaluation failed.')
    } finally {
      setTraining(false)
      setEvaluationLoading(false)
    }
  }

  const predict = async (event: FormEvent) => {
    event.preventDefault()
    if (!selectedModel) return
    setPredicting(true)
    setPredictionResult(null)
    setError('')
    setSuccess('')
    try {
      const features: Record<string, string | number | boolean> = {}
      for (const field of predictionFields) {
        const value = predictionValues[field.name]
        if (!value.trim()) throw new Error(`${field.name} is required.`)
        if (field.type === 'number') {
          const numericValue = Number(value)
          if (!Number.isFinite(numericValue)) throw new Error(`${field.name} must be a finite number.`)
          features[field.name] = numericValue
        } else if (field.type === 'boolean') {
          if (value !== 'true' && value !== 'false') throw new Error(`${field.name} must be true or false.`)
          features[field.name] = value === 'true'
        } else {
          features[field.name] = value
        }
      }
      const response = await api(`/automl/models/${selectedModel.id}/predict`, {
        method: 'POST',
        body: JSON.stringify({ features }),
      })
      setPredictionResult(response)
      setSuccess('AutoML model prediction completed. This result is separate from Fraud Detection history.')
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'AutoML prediction failed.')
    } finally {
      setPredicting(false)
    }
  }

  const generateReport = async (model: AutoModel) => {
    setError('')
    setSuccess('')
    try {
      const response = await api('/reports/generate', {
        method: 'POST',
        body: JSON.stringify({ automl_model_id: model.id, include_ai_explanation: false }),
      })
      setSuccess(`Evaluation report generated: ${response.report.title}.`)
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Model report could not be generated.')
    }
  }

  const metricEntries = evaluation?.test_metrics ? Object.entries(evaluation.test_metrics) : []

  return <>
    <PageHeader title="AutoML" description="Train and evaluate temporary models. Source CSVs and model artifacts are kept only in memory for this browser workspace."/>
    {error && <Notice kind="error">{error}</Notice>}
    {success && <Notice kind="success">{success}</Notice>}
    <div className="automl-layout">
      <section className="surface training-config">
        <div className="surface-heading"><div><span>Training configuration</span><h2>New experiment</h2></div></div>
        <form onSubmit={train}>
          <label>Dataset<select value={datasetId} onChange={event => { setDatasetId(event.target.value); setSearchParams(event.target.value ? { datasetId: event.target.value } : {}, { replace: true }) }} required><option value="">Select an analyzed dataset</option>{datasets.filter(dataset => dataset.status === 'ready').map(dataset => <option key={dataset.id} value={dataset.id}>{dataset.original_filename}</option>)}</select></label>
          {!datasets.some(dataset => dataset.status === 'ready') && <p className="field-help">Upload and analyze a dataset before training a model.</p>}
          <label>Target column<select value={target} onChange={event => setTarget(event.target.value)} required disabled={!schema}><option value="">{schema ? 'Select the prediction target' : 'Select a dataset first'}</option>{schema?.columns.map(column => <option key={column} value={column}>{column}</option>)}</select></label>
          {schema && <p className="field-help">Schema loaded from the selected dataset preview. Choose the column the model should predict.</p>}
          <label>Task type<div className="task-options"><button type="button" className={task === 'classification' ? 'active' : ''} onClick={() => setTask('classification')} aria-pressed={task === 'classification'}>Classification</button><button type="button" className={task === 'regression' ? 'active' : ''} onClick={() => setTask('regression')} aria-pressed={task === 'regression'}>Regression</button></div></label>
          <div className="training-options"><span><Icon name="check" size={14}/>Train / validation / test split</span><small>Training runs synchronously. The backend returns measured test metrics and validation comparison scores.</small></div>
          <button className="primary-action full-action" disabled={training || !datasetId || !target}><Icon name={training ? 'brain' : 'play'}/>{training ? 'Training candidate models…' : 'Start training'}</button>
          {training && <progress aria-label="AutoML training in progress"/>}
        </form>
      </section>
      <section className="surface model-history">
        <div className="surface-heading"><div><span>Current browser workspace</span><h2>Temporary models</h2></div></div>
        {loading ? <div className="loading-inline" role="status">Loading saved models…</div> : models.length ? <div className="model-list">{models.map(model => <button key={model.id} className={selectedModel?.id === model.id ? 'selected' : ''} onClick={() => void loadEvaluation(model)} aria-pressed={selectedModel?.id === model.id}><span className="model-icon"><Icon name="brain"/></span><span><strong>{model.model_name}</strong><small>{model.algorithm} · {model.status}</small></span><Icon name="chevron" size={15}/></button>)}</div> : <EmptyState title="No trained models" description="Select a dataset and target column to train your first model."/>}
      </section>
      <section className="surface evaluation-surface">
        <div className="surface-heading"><div><span>Held-out test evaluation</span><h2>{selectedModel?.model_name || 'Model performance'}</h2></div>{selectedModel && <div className="inline-actions"><button className="secondary-action" onClick={() => void generateReport(selectedModel)}><Icon name="report"/>Report</button><button className="secondary-action" onClick={() => download(`/automl/models/${selectedModel.id}/download`, `automl_model_${selectedModel.id}.joblib`)}><Icon name="download"/>Download</button></div>}</div>
        {selectedModel ? metricEntries.length ? <>
          <p className="preview-caption">Metrics use {evaluation.testing_rows ?? selectedModel.metrics?.testing_rows ?? 'the'} held-out test rows. Validation scores below compare training candidates only.</p>
          <div className="metric-row">{metricEntries.map(([name, value]) => <div key={name}><small>{name.replace(/_/g, ' ')}</small><strong>{typeof value === 'number' ? value.toFixed(4) : value === null ? 'Not available' : String(value)}</strong></div>)}</div>
          <div className="comparison-bars">{(evaluation.comparison || []).map((item: any) => <div key={item.algorithm}><span>{item.algorithm}</span><div><i style={{ width: `${Math.max(0, Math.min(100, (item.validation_score || 0) * 100))}%` }}/></div><strong>{typeof item.validation_score === 'number' ? item.validation_score.toFixed(4) : 'Error'}</strong></div>)}</div>
        </> : evaluationLoading ? <div className="loading-inline" role="status">Loading actual evaluation metrics…</div> : <EmptyState title="Evaluation unavailable" description="No held-out evaluation metrics were returned for this model."/> : <EmptyState title="Select a model" description="Choose a saved experiment to load its measured evaluation and prediction schema."/>}
      </section>
    </div>
    {selectedModel && <section className="surface model-prediction-surface">
      <div className="surface-heading"><div><span>Selected AutoML model · #{selectedModel.id}</span><h2>Predict with {selectedModel.model_name}</h2></div><span className="model-kind-pill">AutoML · {selectedModel.task_type}</span></div>
      <p className="preview-caption">Enter values for the model’s actual input columns. This prediction uses the selected AutoML artifact; it does not call the separate FraudShield fraud model.</p>
      {predictionFields.length ? <form className="automl-predict-form" onSubmit={predict}>
        {predictionFields.map(field => <label key={field.name}>{field.name}{field.type === 'boolean' ? <select aria-label={field.name} value={predictionValues[field.name] || ''} onChange={event => setPredictionValues({ ...predictionValues, [field.name]: event.target.value })} required><option value="">Choose true or false</option><option value="true">True</option><option value="false">False</option></select> : <input aria-label={field.name} type={field.type === 'number' ? 'number' : 'text'} step={field.type === 'number' ? 'any' : undefined} value={predictionValues[field.name] || ''} onChange={event => setPredictionValues({ ...predictionValues, [field.name]: event.target.value })} required/>}</label>)}
        <button className="primary-action" disabled={predicting}>{predicting ? 'Predicting…' : 'Run AutoML prediction'}</button>
      </form> : evaluationLoading ? <div className="loading-inline" role="status">Loading model feature columns…</div> : <EmptyState title="Prediction schema unavailable" description="No usable feature columns were returned for this model."/>}
      {predictionResult && <div className="automl-prediction-result" role="status"><strong>Prediction</strong><code>{JSON.stringify(predictionResult.prediction)}</code>{Array.isArray(predictionResult.probabilities) && <><strong>Returned probability vector</strong><code>{JSON.stringify(predictionResult.probabilities)}</code><small>Values are shown in the model’s class order; labels are not included by the prediction API.</small></>}</div>}
    </section>}
  </>
}

type ChatMessage = { role: 'user' | 'assistant'; content: string }
type ChatContext = { type: 'none' } | { type: 'dataset' | 'model'; id: number } | { type: 'prediction'; id: string }

function AssistantPage() {
  const [searchParams] = useSearchParams()
  const storageKey = 'fraudshield_chat_temporary_workspace'
  const [messages, setMessages] = useState<ChatMessage[]>(() => {
    try { return JSON.parse(sessionStorage.getItem(storageKey) || '[]') } catch { return [] }
  })
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [predictions, setPredictions] = useState<Prediction[]>([])
  const [models, setModels] = useState<AutoModel[]>([])
  const [context, setContext] = useState<ChatContext>(() => {
    const datasetId = Number(searchParams.get('datasetId'))
    const predictionId = searchParams.get('predictionId') || ''
    const modelId = Number(searchParams.get('modelId'))
    if (Number.isInteger(datasetId) && datasetId > 0) return { type: 'dataset', id: datasetId }
    if (/^[a-fA-F0-9]{32}$/.test(predictionId)) return { type: 'prediction', id: predictionId }
    if (Number.isInteger(modelId) && modelId > 0) return { type: 'model', id: modelId }
    return { type: 'none' }
  })
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [failedRequest, setFailedRequest] = useState<{ prompt: string; context: ChatContext } | null>(null)
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    Promise.all([
      api('/datasets/history?per_page=100'),
      api('/fraud/history?per_page=100'),
      api('/automl/models'),
    ])
      .then(([datasetResponse, predictionResponse, modelResponse]) => {
        setDatasets(datasetResponse.datasets || [])
        setPredictions(predictionResponse.data || [])
        setModels(modelResponse.models || [])
      })
      .catch(requestError => setError(requestError instanceof Error ? requestError.message : 'Data context could not be loaded.'))
  }, [])
  useEffect(() => {
    sessionStorage.setItem(storageKey, JSON.stringify(messages))
    endRef.current?.scrollIntoView?.({ behavior: 'smooth' })
  }, [messages, storageKey])

  const send = async (text = message, selectedContext = context, appendUser = true) => {
    const prompt = text.trim()
    if (!prompt || busy) return
    if (appendUser) setMessages(previous => [...previous, { role: 'user', content: prompt }])
    setMessage('')
    setBusy(true)
    setError('')
    setFailedRequest(null)
    try {
      const payload: Record<string, string | number> = { message: prompt }
      if (selectedContext.type === 'dataset') payload.dataset_id = selectedContext.id
      if (selectedContext.type === 'prediction') payload.prediction_id = selectedContext.id
      if (selectedContext.type === 'model') payload.model_id = selectedContext.id
      const response = await api('/chatbot/chat', { method: 'POST', body: JSON.stringify(payload) })
      setMessages(previous => [...previous, { role: 'assistant', content: response.data.answer }])
    } catch (requestError) {
      const messageText = requestError instanceof Error ? requestError.message : 'The assistant could not respond.'
      setError(messageText)
      setFailedRequest({ prompt, context: selectedContext })
    } finally {
      setBusy(false)
    }
  }

  const clearChat = () => {
    setMessages([])
    setError('')
    setFailedRequest(null)
    sessionStorage.removeItem(storageKey)
  }

  const renderText = (text: string) => text.split(/(```[\s\S]*?```)/g).map((part, index) => {
    if (part.startsWith('```')) {
      const code = part.replace(/^```[^\n]*\n?/, '').replace(/```$/, '')
      return <pre key={index}><code>{code}</code></pre>
    }
    return <p key={index}>{part.split(/(\*\*[^*]+\*\*)/g).map((chunk, chunkIndex) => chunk.startsWith('**') && chunk.endsWith('**') ? <strong key={chunkIndex}>{chunk.slice(2, -2)}</strong> : chunk)}</p>
  })

  return <>
    <PageHeader title="AI Assistant" description="Ask general questions or attach data from this temporary browser workspace. Conversation history stays in this tab." action={<button className="secondary-action" onClick={clearChat} disabled={!messages.length}><Icon name="close"/>Clear conversation</button>}/>
    {error && <Notice kind="error">{error}</Notice>}
    <section className="surface assistant-context">
      <label>Verified context
        <select value={context.type === 'none' ? 'none' : `${context.type}:${context.id}`} onChange={event => {
          const [type, id] = event.target.value.split(':')
          if (type === 'prediction' && /^[a-fA-F0-9]{32}$/.test(id)) setContext({ type, id })
          else if ((type === 'dataset' || type === 'model') && /^\d+$/.test(id)) setContext({ type, id: Number(id) })
          else setContext({ type: 'none' })
        }}>
          <option value="none">No data attached — general question only</option>
          <optgroup label="Analyzed datasets">{datasets.filter(dataset => dataset.status === 'ready').map(dataset => <option key={dataset.id} value={`dataset:${dataset.id}`}>{dataset.original_filename}</option>)}</optgroup>
          <optgroup label="Saved fraud predictions">{predictions.map(prediction => <option key={prediction.id} value={`prediction:${prediction.id}`}>Prediction #{prediction.id} · {(prediction.fraud_probability * 100).toFixed(1)}%</option>)}</optgroup>
          <optgroup label="Saved AutoML models">{models.map(model => <option key={model.id} value={`model:${model.id}`}>{model.model_name} · {model.algorithm}</option>)}</optgroup>
        </select>
      </label>
      <p>{context.type === 'none' ? 'No dataset, prediction, or model is sent as context. The assistant may answer general questions only.' : context.type === 'dataset' ? 'Verified dataset dimensions, quality, column findings, insights and recommendations will be sent.' : context.type === 'prediction' ? 'The selected prediction’s saved classification and risk values will be sent.' : 'The selected model’s actual status and test metrics will be sent.'}</p>
    </section>
    <div className="chat-layout">
      <aside className="surface suggested-panel"><div className="surface-heading"><div><span>Quick prompts</span><h2>Suggested questions</h2></div></div>
        {['Explain fraud risk categories', 'Summarise the selected dataset', 'Explain this prediction', 'Explain the selected model metrics', 'Suggest preprocessing for this dataset'].map(prompt => <button key={prompt} onClick={() => void send(prompt)} disabled={busy || (prompt.toLowerCase().includes('dataset') && context.type !== 'dataset') || (prompt.toLowerCase().includes('prediction') && context.type !== 'prediction') || (prompt.toLowerCase().includes('model metrics') && context.type !== 'model') || (prompt.toLowerCase().includes('preprocessing') && context.type !== 'dataset')}><Icon name="chat" size={15}/>{prompt}</button>)}
        {context.type === 'none' && <p className="field-help">Select a dataset, prediction, or model above to enable context-specific prompts.</p>}
      </aside>
      <section className="surface chat-panel">
        <div className="chat-messages">
          {!messages.length ? <EmptyState icon="chat" title="Start a conversation" description="Only the context selected above is attached to each request."/> : messages.map((item, index) => <div className={`chat-message ${item.role}`} key={`${index}-${item.role}`}><div className="chat-avatar">{item.role === 'assistant' ? 'AI' : 'You'}</div><div className="chat-bubble">{renderText(item.content)}</div></div>)}
          {busy && <div className="chat-message assistant" role="status"><div className="chat-avatar">AI</div><div className="typing"><i/><i/><i/></div></div>}
          <div ref={endRef}/>
        </div>
        {error && failedRequest && <div className="chat-error"><span>{error}</span><button onClick={() => void send(failedRequest.prompt, failedRequest.context, false)} disabled={busy}>Retry exact prompt</button></div>}
        <form className="chat-input" onSubmit={event => { event.preventDefault(); void send() }}><textarea value={message} onChange={event => setMessage(event.target.value)} placeholder="Ask a general question or ask about the selected context…" rows={2} maxLength={4000} aria-label="Message to AI assistant"/><button className="send-button" disabled={busy || !message.trim()} aria-label="Send message"><Icon name="arrow"/></button></form>
      </section>
    </div>
  </>
}

function ReportPreview({ report, onClose }: { report: Report; onClose: () => void }) {
  const [detail, setDetail] = useState<Report | null>(null)
  const [url, setUrl] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  useEffect(() => {
    let active = true
    let objectUrl = ''
    const load = async () => {
      try {
        const response = await api(`/reports/${report.id}`)
        if (active) setDetail(response.report)
        if (report.status === 'completed') {
          const blob = await downloadBlob(`/reports/${report.id}/download`)
          const createdUrl = URL.createObjectURL(blob)
          if (active) {
            objectUrl = createdUrl
            setUrl(createdUrl)
          } else {
            URL.revokeObjectURL(createdUrl)
          }
        }
      } catch (requestError) {
        if (active) setError(requestError instanceof Error ? requestError.message : 'Report details could not be loaded.')
      } finally {
        if (active) setLoading(false)
      }
    }
    void load()
    return () => {
      active = false
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [report.id, report.status])
  return <div className="modal-backdrop" role="presentation" onClick={event => { if (event.target === event.currentTarget) onClose() }}>
    <section className="surface report-modal" role="dialog" aria-modal="true" aria-labelledby="report-preview-title">
      <div className="surface-heading"><div><span>Report details</span><h2 id="report-preview-title">{report.title}</h2></div><button className="icon-button" onClick={onClose} aria-label="Close report preview"><Icon name="close"/></button></div>
      {error && <Notice kind="error">{error}</Notice>}
      {loading ? <div className="loading-inline" role="status">Loading report details…</div> : <>
        <dl className="report-detail-grid"><div><dt>Type</dt><dd>{detail?.report_type.replace(/_/g, ' ')}</dd></div><div><dt>Status</dt><dd>{detail?.status}</dd></div><div><dt>Generated</dt><dd>{detail?.created_at ? new Date(detail.created_at).toLocaleString() : '—'}</dd></div><div><dt>Source</dt><dd>{detail?.dataset_id ? `Dataset #${detail.dataset_id}` : detail?.automl_model_id ? `AutoML model #${detail.automl_model_id}` : detail?.prediction_id ? `Prediction #${detail.prediction_id}` : '—'}</dd></div><div><dt>Summary</dt><dd>{detail?.summary || 'No report summary is available.'}</dd></div></dl>
        {url ? <iframe className="report-pdf-preview" src={url} title={`PDF preview: ${report.title}`}/> : report.status !== 'completed' ? <Notice kind="info">This report is not ready for preview yet.</Notice> : null}
      </>}
      <div className="modal-actions"><button className="secondary-action" onClick={onClose}>Close</button>{report.status === 'completed' && <button className="primary-action" onClick={() => void download(`/reports/${report.id}/download`, `fraudshield_report_${report.id}.pdf`)}><Icon name="download"/>Download PDF</button>}</div>
    </section>
  </div>
}

function ReportsPage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const [reports, setReports] = useState<Report[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState('all')
  const [selectedReport, setSelectedReport] = useState<Report | null>(null)
  const load = async () => {
    setLoading(true)
    setError('')
    try {
      const response = await api('/reports')
      setReports(response.reports || [])
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Reports could not be loaded.')
    } finally {
      setLoading(false)
    }
  }
  useEffect(() => { void load() }, [])
  useEffect(() => {
    const id = Number(searchParams.get('reportId'))
    if (!id || !reports.length) return
    const report = reports.find(item => item.id === id)
    if (report) setSelectedReport(report)
  }, [reports, searchParams])
  const filtered = useMemo(() => reports.filter(report => filter === 'all' || report.report_type === filter), [reports, filter])
  const selectReport = (report: Report) => {
    setSelectedReport(report)
    setSearchParams({ reportId: String(report.id) }, { replace: true })
  }
  const closeReport = () => {
    setSelectedReport(null)
    setSearchParams({}, { replace: true })
  }

  return <>
    <PageHeader title="Reports" description="View, preview, and download reports generated from your saved data." action={<button className="secondary-action" onClick={() => void load()}><Icon name="arrow"/>Refresh</button>}/>
    {error && <Notice kind="error">{error}</Notice>}
    <section className="surface reports-surface">
      <div className="surface-heading"><div><span>Report archive</span><h2>Generated reports</h2></div><div className="report-filter"><Icon name="filter" size={15}/><select value={filter} onChange={event => setFilter(event.target.value)} aria-label="Filter reports"><option value="all">All reports</option><option value="dataset_analysis">Dataset analysis</option><option value="automl_evaluation">AutoML evaluation</option><option value="fraud_prediction">Fraud prediction</option></select></div></div>
      {loading ? <div className="loading-inline" role="status">Loading reports…</div> : filtered.length ? <div className="reports-table table-wrap"><table><thead><tr><th>Report</th><th>Type</th><th>Status</th><th>Created</th><th>Actions</th></tr></thead><tbody>{filtered.map(report => <tr key={report.id}><td><button className="text-action" onClick={() => selectReport(report)}>{report.title}</button></td><td>{report.report_type.replace(/_/g, ' ')}</td><td><span className={`risk-pill ${report.status === 'completed' ? 'low' : 'high'}`}>{report.status}</span></td><td>{report.created_at ? new Date(report.created_at).toLocaleString() : '—'}</td><td className="table-actions"><button onClick={() => selectReport(report)} aria-label={`Preview ${report.title}`}><Icon name="report"/></button><button disabled={report.status !== 'completed'} onClick={() => void download(`/reports/${report.id}/download`, `fraudshield_report_${report.id}.pdf`)} aria-label={`Download ${report.title}`}><Icon name="download"/></button></td></tr>)}</tbody></table></div> : <EmptyState icon="report" title="No reports found" description={filter === 'all' ? 'Generate a report from a dataset, AutoML model, or saved fraud prediction.' : 'No reports match this filter.'} action={<div className="inline-actions"><Link className="secondary-action" to="/datasets">Open datasets</Link><Link className="secondary-action" to="/automl">Open AutoML</Link><Link className="secondary-action" to="/fraud">Open fraud history</Link></div>}/>}
    </section>
    {selectedReport && <ReportPreview report={selectedReport} onClose={closeReport}/>}
  </>
}

function Dashboard() {
  return <OriginalDatasetOverview/>
}

function FraudPage() {
  return <FraudDetection/>
}

export {
  Dashboard, DatasetPage, FraudPage, ReportsPage, Shell,
  AssistantPage, AutoMLPage,
}
