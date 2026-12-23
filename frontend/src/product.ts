export const FRAUD_FEATURES = [
  'Time',
  ...Array.from({ length: 28 }, (_, index) => `V${index + 1}`),
  'Amount',
] as const

export type FraudTransaction = Record<(typeof FRAUD_FEATURES)[number], number>

export const FRAUD_BATCH_EXAMPLE = JSON.stringify(
  [Object.fromEntries(FRAUD_FEATURES.map(feature => [feature, 0]))],
  null,
  2,
)

export function validateFraudTransactions(value: unknown): FraudTransaction[] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new Error('Provide at least one transaction.')
  }

  return value.map((item, index) => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      throw new Error(`Transaction ${index + 1} must be a JSON object.`)
    }

    const record = item as Record<string, unknown>
    const missing = FRAUD_FEATURES.filter(feature => !(feature in record))
    const extra = Object.keys(record).filter(
      feature => !FRAUD_FEATURES.includes(feature as (typeof FRAUD_FEATURES)[number]),
    )

    if (missing.length || extra.length) {
      const details = [
        missing.length ? `missing: ${missing.join(', ')}` : '',
        extra.length ? `unexpected: ${extra.join(', ')}` : '',
      ].filter(Boolean).join('; ')
      throw new Error(`Transaction ${index + 1} has invalid features (${details}).`)
    }

    const transaction = {} as FraudTransaction
    for (const feature of FRAUD_FEATURES) {
      const featureValue = record[feature]
      if (typeof featureValue !== 'number' || !Number.isFinite(featureValue)) {
        throw new Error(`Transaction ${index + 1}: ${feature} must be a finite number.`)
      }
      transaction[feature] = featureValue
    }
    return transaction
  })
}

export function parseFraudCsv(contents: string): FraudTransaction[] {
  const rows: string[][] = []
  let row: string[] = []
  let cell = ''
  let quoted = false

  for (let index = 0; index < contents.length; index += 1) {
    const character = contents[index]
    if (quoted) {
      if (character === '"' && contents[index + 1] === '"') {
        cell += '"'
        index += 1
      } else if (character === '"') {
        quoted = false
      } else {
        cell += character
      }
    } else if (character === '"' && cell.length === 0) {
      quoted = true
    } else if (character === ',') {
      row.push(cell)
      cell = ''
    } else if (character === '\n' || character === '\r') {
      if (character === '\r' && contents[index + 1] === '\n') index += 1
      row.push(cell)
      if (row.some(value => value.trim() !== '')) rows.push(row)
      row = []
      cell = ''
    } else {
      cell += character
    }
  }

  if (quoted) throw new Error('CSV contains an unterminated quoted field.')
  if (cell.length || row.length) {
    row.push(cell)
    if (row.some(value => value.trim() !== '')) rows.push(row)
  }
  if (rows.length < 2) throw new Error('CSV must include a header and at least one transaction.')

  const headers = rows[0].map(header => header.trim())
  if (headers.some(header => !header)) throw new Error('CSV contains an empty column name.')
  if (new Set(headers).size !== headers.length) throw new Error('CSV contains duplicate column names.')
  const missing = FRAUD_FEATURES.filter(feature => !headers.includes(feature))
  const extra = headers.filter(
    feature => !FRAUD_FEATURES.includes(feature as (typeof FRAUD_FEATURES)[number]),
  )
  if (missing.length || extra.length) {
    const details = [
      missing.length ? `missing: ${missing.join(', ')}` : '',
      extra.length ? `unexpected: ${extra.join(', ')}` : '',
    ].filter(Boolean).join('; ')
    throw new Error(`CSV has invalid columns (${details}).`)
  }

  const transactions = rows.slice(1).map((cells, rowIndex) => {
    if (cells.length !== headers.length) {
      throw new Error(`CSV row ${rowIndex + 2} has an inconsistent number of columns.`)
    }
    return Object.fromEntries(headers.map((header, index) => {
      const rawValue = cells[index].trim()
      if (!rawValue) {
        throw new Error(`CSV row ${rowIndex + 2}: ${header} is required.`)
      }
      const value = Number(rawValue)
      if (!Number.isFinite(value)) {
        throw new Error(`CSV row ${rowIndex + 2}: ${header} must be a finite number.`)
      }
      return [header, value]
    }))
  })

  return validateFraudTransactions(transactions)
}
