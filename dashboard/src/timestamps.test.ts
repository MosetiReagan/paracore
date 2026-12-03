import { describe, expect, it } from 'vitest';
import { compareTimestamps } from './timestamps';

describe('API timestamp ordering', () => {
  it.each([
    ['omitted fraction', '2026-12-03T16:01:00Z', '2026-12-03T16:01:00.000001Z', -1],
    ['variable fraction', '2026-12-03T16:01:00.1Z', '2026-12-03T16:01:00.100001Z', -1],
    ['microseconds', '2026-12-03T16:01:00.123456Z', '2026-12-03T16:01:00.123457Z', -1],
    ['nanoseconds', '2026-12-03T16:01:00.123456780Z', '2026-12-03T16:01:00.123456781Z', -1],
    ['long fractional precision', '2026-12-03T16:01:00.000000000001Z', '2026-12-03T16:01:00.000000000002Z', -1],
    ['second boundary', '2026-12-03T16:01:00.999999Z', '2026-12-03T16:01:01Z', -1],
    ['negative epoch', '1969-12-31T23:59:59.999998Z', '1969-12-31T23:59:59.999999Z', -1],
    ['zero fractional spelling', '2026-12-03T16:01:00Z', '2026-12-03T16:01:00.000000Z', 0],
    ['fractional trailing zeros', '2026-12-03T16:01:00.1Z', '2026-12-03T16:01:00.100000000Z', 0],
    ['positive UTC spelling', '2026-12-03T16:01:00.000001Z', '2026-12-03T16:01:00.000001+00:00', 0],
    ['negative UTC spelling', '2026-12-03T16:01:00.000001Z', '2026-12-03T16:01:00.000001-00:00', 0],
    ['positive offset', '2026-12-03T16:01:00.000001Z', '2026-12-03T17:01:00.000001+01:00', 0],
    ['negative offset', '2026-12-03T16:01:00.000001Z', '2026-12-03T08:01:00.000001-08:00', 0],
    ['offset date boundary', '2026-12-03T16:01:00.000001Z', '2026-12-04T00:01:00.000001+08:00', 0],
    ['lowercase separators', '2026-12-03T16:01:00.000001Z', '2026-12-03t16:01:00.000001z', 0],
  ])('compares %s without changing the represented instant', (_name, left, right, expected) => {
    expect(compareTimestamps(String(left), String(right))).toBe(expected);
    expect(compareTimestamps(String(right), String(left))).toBe(expected === 0 ? 0 : -Number(expected));
  });

  it('matches an independent integer-microsecond ordering across native fractional spellings', () => {
    const ticks = [0n, 1n, 9n, 10n, 99n, 999n, 1000n, 100_000n, 100_001n, 123_456n, 999_999n];
    const timestamp = (tick: bigint) => {
      const fraction = tick.toString().padStart(6, '0').replace(/0+$/, '');
      return `2026-12-03T16:01:00${fraction ? `.${fraction}` : ''}Z`;
    };
    for (const a of ticks) for (const b of ticks) {
      expect(compareTimestamps(timestamp(a), timestamp(b))).toBe(a === b ? 0 : a < b ? -1 : 1);
    }
  });

  it('ranks unparseable values below valid observations without throwing', () => {
    const valid = '2026-12-03T16:01:00.000001Z';
    expect(compareTimestamps('invalid', valid)).toBe(-1);
    expect(compareTimestamps(valid, 'invalid')).toBe(1);
    expect(compareTimestamps('invalid', 'also-invalid')).toBe(0);
  });
});
