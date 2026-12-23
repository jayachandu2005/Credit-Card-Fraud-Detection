import '@testing-library/jest-dom/vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'

const response = (body: Record<string, unknown>, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })

const overview = {
  metrics: {
    total_transactions: 4,
    genuine_transactions: 3,
    fraudulent_transactions: 1,
    fraud_percentage: 25,
    total_transaction_amount: 100,
  },
  class_distribution: [
    { name: 'Genuine', value: 3 },
    { name: 'Fraud', value: 1 },
  ],
  fraud_percentage: [
    { name: 'Fraud', value: 25 },
    { name: 'Genuine', value: 75 },
  ],
  amount_distribution: [{ range: '0–100', genuine: 3, fraud: 1, total: 4 }],
  time_trends: [{ period: '0–4 h', genuine: 3, fraud: 1, total: 4 }],
  amount_comparison: [
    { name: 'Genuine', mean: 20, median: 20 },
    { name: 'Fraud', mean: 40, median: 40 },
  ],
}

function installDefaultFetch() {
  return vi.spyOn(window, 'fetch').mockImplementation(async input => {
    const path = String(input)
    if (path.endsWith('/dashboard/overview')) return response({ success: true, data: overview })
    if (path.includes('/datasets/history')) return response({ success: true, datasets: [], pagination: { total_records: 0 } })
    if (path.includes('/automl/models')) return response({ success: true, models: [], count: 0 })
    if (path.includes('/fraud/history')) return response({ success: true, data: [], pagination: { total_records: 0 } })
    if (path.endsWith('/reports')) return response({ success: true, reports: [], count: 0 })
    return response({ success: true })
  })
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  vi.restoreAllMocks()
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
  sessionStorage.clear()
  localStorage.clear()
})

afterEach(() => {
  cleanup()
  document.body.innerHTML = ''
  vi.unstubAllGlobals()
})

describe('FraudShield anonymous workspace', () => {
  it('opens on original-dataset Overview with only the six product destinations', async () => {
    installDefaultFetch()
    render(<MemoryRouter initialEntries={['/']}><App/></MemoryRouter>)

    expect(await screen.findByRole('heading', { name: 'Overview' })).toBeInTheDocument()
    const statistics = within(screen.getByRole('region', { name: 'Original dataset key statistics' }))
    expect(statistics.getByText('4')).toBeInTheDocument()
    expect(statistics.getByText('3')).toBeInTheDocument()
    expect(statistics.getByText('25.000%')).toBeInTheDocument()
    expect(screen.getByRole('navigation', { name: 'Main navigation' })).toHaveTextContent(
      'OverviewFraud DetectionDataset AnalyzerAutoMLAI AssistantReports',
    )
    expect(screen.queryByText(/login|registration|profile/i)).not.toBeInTheDocument()
  })

  it('keeps all remaining sidebar pages reachable without authentication', async () => {
    installDefaultFetch()
    render(<MemoryRouter initialEntries={['/']}><App/></MemoryRouter>)
    const destinations = [
      ['Fraud Detection', 'Analyze a CSV batch'],
      ['Dataset Analyzer', 'Upload CSV'],
      ['AutoML', 'New experiment'],
      ['AI Assistant', 'Start a conversation'],
      ['Reports', 'No reports found'],
    ]

    for (const [linkName, expectedText] of destinations) {
      fireEvent.click(await screen.findByRole('link', { name: linkName }))
      expect(await screen.findByText(expectedText)).toBeInTheDocument()
    }
  })

  it('uploads a CSV and presents the model result and session summary', async () => {
    const fetch = installDefaultFetch()
    fetch.mockImplementation(async input => {
      const path = String(input)
      if (path.endsWith('/fraud/predict/csv')) return response({
        success: true,
        run_id: 'b'.repeat(32),
        summary: {
          total_transactions: 1,
          genuine_transactions: 1,
          fraudulent_transactions: 0,
          fraud_percentage: 0,
        },
        results: [{
          transaction_number: 'txn-17',
          prediction: 'Genuine',
          fraud_probability: 0.02,
          risk_classification: 'neither_flagged',
          anomaly_score: 0.1,
        }],
        message: 'Predictions completed.',
      })
      return response({ success: true, data: [], pagination: { total_records: 0 } })
    })
    const { container } = render(<MemoryRouter initialEntries={['/fraud']}><App/></MemoryRouter>)
    const file = new File(
      ['Time,V1,Amount\\n1,2.5,30\\n'],
      'transactions.csv',
      { type: 'text/csv' },
    )
    fireEvent.change(container.querySelector('input[type="file"]')!, {
      target: { files: [file] },
    })

    expect(await screen.findByText('txn-17')).toBeInTheDocument()
    expect(screen.getByText('Transactions analyzed')).toBeInTheDocument()
    const predictionCall = fetch.mock.calls.find(([input]) =>
      String(input).endsWith('/fraud/predict/csv'),
    )
    expect(predictionCall?.[1]?.body).toBeInstanceOf(FormData)
    expect((predictionCall?.[1]?.body as FormData).get('file')).toBe(file)
  })

  it('runs a real-data sample through the batch-results UI and requests its report', async () => {
    const fetch = installDefaultFetch()
    fetch.mockImplementation(async input => {
      const path = String(input)
      if (path.endsWith('/fraud/sample')) return response({
        success: true,
        run_id: 'a'.repeat(32),
        summary: {
          total_transactions: 1,
          genuine_transactions: 0,
          fraudulent_transactions: 1,
          fraud_percentage: 100,
        },
        results: [{
          transaction_number: 1,
          prediction: 'Fraud',
          fraud_probability: 0.99,
          risk_classification: 'high_risk',
          anomaly_score: -0.8,
        }],
        sample_actual_class: 1,
        message: 'A real transaction from the original dataset was evaluated.',
      })
      if (path.endsWith('/download')) {
        return new Response('transaction_number,prediction\\n1,Fraud\\n', {
          headers: { 'Content-Type': 'text/csv' },
        })
      }
      return response({ success: true, data: [], pagination: { total_records: 0 } })
    })
    render(<MemoryRouter initialEntries={['/fraud']}><App/></MemoryRouter>)

    fireEvent.click(await screen.findByRole('button', { name: 'Test fraud sample' }))

    expect(await screen.findByText('Original dataset label: Fraud')).toBeInTheDocument()
    expect(screen.getByRole('cell', { name: 'Fraud' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Download prediction report' }))

    await waitFor(() => expect(fetch.mock.calls.some(([input]) => String(input).endsWith('/fraud/runs/' + 'a'.repeat(32) + '/download'))).toBe(true))
  })
})
