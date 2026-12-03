import type { Job, Json, JsonObject } from './api';
import { Entry, JsonValue, Notice, Values } from './ui';

function object(value: Json | undefined): JsonObject | undefined {
  if (value !== null && typeof value === 'object' && !Array.isArray(value)) return value;
}

export function evaluationComparison(job: Job) {
  if (job.operation !== 'evaluate') return;
  const comparison = object(object(job.result)?.comparison);
  if (comparison && typeof comparison.passed === 'boolean') return comparison;
}

const preciseNumber = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 10 });
function metric(value: Json | undefined) {
  return typeof value === 'number' && Number.isFinite(value) ? preciseNumber.format(value) : 'Unavailable';
}

export function EvaluationComparison({ job }: { job: Job }) {
  const comparison = evaluationComparison(job);
  if (!comparison) return null;
  const result = object(job.result)!;
  const baseline = object(comparison.baseline);
  return <div className="evaluation-comparison" aria-label="Model regression comparison">
    <Notice error={!comparison.passed}>
      {comparison.passed ? 'Regression check passed.' : 'Regression check failed.'}
    </Notice>
    <p className="muted">Both models were evaluated on the same validation data and configuration.</p>
    <Values>
      <Entry name="Baseline model"><code>{String(job.spec.baseline ?? 'Unavailable')}</code></Entry>
      <Entry name="Loss change">{metric(comparison.loss_delta)}</Entry>
      <Entry name="Maximum allowed loss increase">{metric(comparison.max_loss_increase)}</Entry>
    </Values>
    <div className="table-scroll"><table>
      <thead><tr><th scope="col">Metric</th><th scope="col">Baseline</th><th scope="col">Candidate</th></tr></thead>
      <tbody>{[
        ['loss', 'Validation loss'], ['perplexity', 'Perplexity'],
        ['tokens', 'Evaluated tokens'], ['batches', 'Evaluated batches'],
      ].map(([key, label]) => <tr key={key}>
        <th scope="row">{label}</th><td>{metric(baseline?.[key])}</td><td>{metric(result[key])}</td>
      </tr>)}</tbody>
    </table></div>
    <details className="diagnostics"><summary>Evaluation provenance</summary>
      <JsonValue value={{ candidate: result.provenance ?? null, baseline: baseline?.provenance ?? null }} />
    </details>
  </div>;
}
