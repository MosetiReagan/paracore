type Instant = { epochSecond: number; fraction: string };

const rfc3339 = /^(\d{4}-\d{2}-\d{2})[Tt](\d{2}:\d{2}:\d{2})(?:\.(\d+))?([Zz]|[+-]\d{2}:\d{2})$/;

function instant(value: string): Instant | undefined {
  const match = rfc3339.exec(value);
  if (!match) return;
  // Parse only the whole second: Date normalizes offsets but truncates fractions.
  const milliseconds = Date.parse(`${match[1]}T${match[2]}${match[4].toUpperCase()}`);
  if (!Number.isFinite(milliseconds)) return;
  return { epochSecond: milliseconds / 1000, fraction: (match[3] ?? '').replace(/0+$/, '') };
}

/** Compare API instants without rounding PostgreSQL microseconds to milliseconds. */
export function compareTimestamps(left: string, right: string): number {
  const a = instant(left);
  const b = instant(right);
  // An unparseable timestamp cannot supersede a valid observation.
  if (!a || !b) return a ? 1 : b ? -1 : 0;
  if (a.epochSecond !== b.epochSecond) return Math.sign(a.epochSecond - b.epochSecond);
  if (a.fraction === b.fraction) return 0;
  // Trimmed decimal fractions have exact digit order, including sub-ms precision.
  return a.fraction < b.fraction ? -1 : 1;
}
