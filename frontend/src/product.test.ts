import { describe, expect, it } from 'vitest'
import {
  FRAUD_BATCH_EXAMPLE,
  FRAUD_FEATURES,
  parseFraudCsv,
  validateFraudTransactions,
} from './product'

describe('fraud batch input validation', () => {
  it('provides a JSON example containing every supported feature', () => {
    const [example] = JSON.parse(FRAUD_BATCH_EXAMPLE)
    expect(Object.keys(example)).toEqual(FRAUD_FEATURES)
    expect(validateFraudTransactions([example])).toHaveLength(1)
  })

  it('rejects transactions with missing, extra, or non-finite fields', () => {
    expect(() => validateFraudTransactions([{ Time: 0 }])).toThrow(/missing:/)
    expect(() => validateFraudTransactions([
      { ...JSON.parse(FRAUD_BATCH_EXAMPLE)[0], unexpected: 1 },
    ])).toThrow(/unexpected:/)
    expect(() => validateFraudTransactions([
      { ...JSON.parse(FRAUD_BATCH_EXAMPLE)[0], Amount: Number.NaN },
    ])).toThrow(/finite number/)
  })

  it('parses quoted CSV rows and rejects incompatible schemas', () => {
    const headers = [...FRAUD_FEATURES]
    const row = FRAUD_FEATURES.map((_, index) => String(index))
    const csv = `${headers.join(',')}\r\n${row.join(',')}\r\n`
    expect(parseFraudCsv(csv)[0].Time).toBe(0)
    expect(parseFraudCsv(csv)[0].Amount).toBe(FRAUD_FEATURES.length - 1)
    expect(() => parseFraudCsv('Time,Amount\n1,2')).toThrow(/invalid columns/)
    expect(() => parseFraudCsv(`${headers.join(',')}\n${row.slice(0, -1).join(',')}`))
      .toThrow(/inconsistent/)
  })
})
