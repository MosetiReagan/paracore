import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowUpRight, Layers } from 'lucide-react';
import { date, errorMessage, isActive, number, operationNames } from './api';
import type { Api, Job, JobEvent, Json } from './api';
import { usePolling } from './poll';
import { EvaluationComparison, evaluationComparison } from './evaluation';
import { Empty, Entry, JsonValue, Notice, Panel, Status, Values } from './ui';
import { compareTimestamps } from './timestamps';

export function RunTable({ jobs, onSelect, selected, empty = 'No jobs have been submitted for this project.' }: {
  jobs: Job[];
  onSelect: (job: Job) => void;
  selected?: string;
  empty?: string;
}) {
  if (!jobs.length) return <Empty><Layers size={21} />{empty}</Empty>;
  return <div className="table-scroll"><table>
    <thead><tr><th scope="col">Operation</th><th scope="col">Status</th><th scope="col">Updated</th><th scope="col">CPU threads</th></tr></thead>
    <tbody>{jobs.map((job) => <tr key={job.id} className={selected === job.id ? 'selected-row' : ''}>
      <td><button type="button" className="text-button job-link" onClick={() => onSelect(job)}>
        <span>{operationNames[job.operation]}</span><ArrowUpRight size={14} aria-hidden="true" />
        {typeof job.spec.output === 'string' && <small><code>{job.spec.output}</code></small>}
      </button></td>
      <td><Status value={job.state} />{evaluationComparison(job)?.passed === false &&
        <small className="regression-failed">Regression check failed</small>}</td>
      <td><time dateTime={job.updated_at}>{date(job.updated_at)}</time></td>
      <td>{job.threads}</td>
    </tr>)}</tbody>
  </table></div>;
}

function useJobEvents(api: Api, id: string, state: Job['state']) {
  const cursor = useRef(0);
  const [events, setEvents] = useState<JobEvent[]>([]);
  const load = useCallback(async (signal: AbortSignal) => {
    const batch = await api.events(id, cursor.current, signal);
    if (!signal.aborted && batch.length) {
      cursor.current = batch[batch.length - 1].id;
      setEvents((current) => [...current, ...batch].slice(-2000));
    }
    return batch.length;
  }, [api, id]);

  // A completed run can have multiple pages of history. Keep reading until a page is short.
  const [hasMore, setHasMore] = useState(true);
  const read = useCallback(async (signal: AbortSignal) => {
    const count = await load(signal);
    if (!signal.aborted) setHasMore(count === 200);
    return count;
  }, [load]);
  const active = state === 'queued' || state === 'running';
  const poll = usePolling(read, hasMore ? 200 : active ? 1200 : undefined, state);
  return { events, error: poll.error };
}

type Point = { step: number; value: number };
function pointsIn(events: JobEvent[], metric: string): Point[] {
  const unique = new Map<number, number>();
  for (const { data } of events) {
    const step = data.step;
    const value = data[metric];
    if (typeof step === 'number' && typeof value === 'number' && Number.isFinite(value)) unique.set(step, value);
  }
  return [...unique].map(([step, value]) => ({ step, value })).sort((a, b) => a.step - b.step);
}

function MetricChart({ events }: { events: JobEvent[] }) {
  const [metric, setMetric] = useState('loss');
  const points = pointsIn(events, metric);
  const canvas = useRef<HTMLCanvasElement>(null);
  const plot = useCallback((width: number) => {
    const element = canvas.current;
    if (!element || !points.length) return;
    const height = 176;
    const scale = window.devicePixelRatio || 1;
    element.width = width * scale;
    element.height = height * scale;
    const context = element.getContext('2d');
    if (!context) return;
    context.scale(scale, scale);
    const left = 52;
    const right = width - 18;
    if (right <= left) return;
    const top = 12;
    const bottom = height - 28;
    const values = points.map(({ value }) => value);
    let minimum = Math.min(...values);
    let maximum = Math.max(...values);
    if (maximum === minimum) {
      const margin = maximum === 0 ? 1 : Math.abs(maximum) * 0.05;
      minimum -= margin;
      maximum += margin;
    }
    const firstStep = points[0].step;
    const lastStep = points[points.length - 1].step;
    context.font = '10px "IBM Plex Mono", monospace';
    context.textAlign = 'right';
    context.fillStyle = '#465167';
    context.strokeStyle = '#dfe3ed';
    for (let row = 0; row < 4; row++) {
      const y = top + (bottom - top) * row / 3;
      context.beginPath();
      context.moveTo(left, y);
      context.lineTo(right, y);
      context.stroke();
      context.fillText(number.format(maximum - (maximum - minimum) * row / 3), left - 7, y + 4, left - 7);
    }
    context.textAlign = 'left';
    context.fillText(`Step ${firstStep}`, left, height - 7);
    if (firstStep !== lastStep) {
      context.textAlign = 'right';
      context.fillText(`Step ${lastStep}`, right, height - 7);
    }
    context.strokeStyle = '#5144cf';
    context.fillStyle = '#5144cf';
    context.lineWidth = 2;
    context.lineJoin = 'round';
    context.beginPath();
    points.forEach(({ step, value }, index) => {
      const x = lastStep === firstStep ? (left + right) / 2 : left + (right - left) * (step - firstStep) / (lastStep - firstStep);
      const y = bottom - (bottom - top) * (value - minimum) / (maximum - minimum);
      if (points.length === 1) context.arc(x, y, 3, 0, 2 * Math.PI);
      else if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    if (points.length === 1) context.fill();
    else context.stroke();
  }, [points]);
  useEffect(() => {
    const element = canvas.current;
    if (!element) return;
    const resized = new ResizeObserver(([entry]) => plot(entry.contentRect.width));
    resized.observe(element);
    return () => resized.disconnect();
  }, [plot]);
  const label = metric === 'loss' ? 'Training loss' : 'Tokens per second';
  return <figure className="metric-chart">
    <div className="chart-header">
      <figcaption>{label}</figcaption>
      <label className="sr-only" htmlFor="metric">Chart metric</label>
      <select id="metric" value={metric} onChange={(event) => setMetric(event.target.value)}>
        <option value="loss">Loss</option>
        <option value="tokens_per_second">Throughput</option>
      </select>
    </div>
    {points.length ? <>
      <canvas ref={canvas} aria-label={`${label} from step ${points[0].step} through step ${points[points.length - 1].step}`} role="img" />
      <p className="muted chart-summary">Latest recorded point · step {points[points.length - 1].step} · {number.format(points[points.length - 1].value)}</p>
    </> : <Empty>No {metric === 'loss' ? 'loss' : 'throughput'} points have been reported for this run.</Empty>}
  </figure>;
}

function eventSummary(data: JobEvent['data']) {
  const stage = data.event ?? data.stage ?? data.phase;
  const parts = typeof stage === 'string' ? [stage.replaceAll('_', ' ')] : [];
  if (typeof data.step === 'number') parts.push(`step ${data.step}`);
  if (typeof data.loss === 'number') parts.push(`loss ${number.format(data.loss)}`);
  if (typeof data.tokens_per_second === 'number') parts.push(`${number.format(data.tokens_per_second)} tokens/sec`);
  return parts.join(' · ') || 'Progress update';
}

function renderMetricValue(value: Json) {
  if (typeof value === 'number') return number.format(value);
  if (typeof value === 'string') return value;
  return JSON.stringify(value);
}

export function JobDetails({ api, initial, onChange, onUpdate, resumable }: {
  api: Api;
  initial: Job;
  onChange: () => void;
  onUpdate?: (job: Job) => void;
  resumable: boolean;
}) {
  const fetchJob = useCallback((signal: AbortSignal) => api.job(initial.id, signal), [api, initial.id]);
  const record = usePolling(fetchJob, 1400);
  const [actionRecord, setActionRecord] = useState<Job>();
  const job = [initial, record.value, actionRecord].filter((item): item is Job => !!item)
    .reduce((latest, item) => compareTimestamps(item.updated_at, latest.updated_at) >= 0 ? item : latest);
  useEffect(() => { onUpdate?.(job); }, [job, onUpdate]);
  const feed = useJobEvents(api, job.id, job.state);
  const [action, setAction] = useState<'cancel' | 'resume' | ''>('');
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const actionInFlight = useRef(false);
  async function update(kind: 'cancel' | 'resume') {
    if (actionInFlight.current) return;
    actionInFlight.current = true;
    setAction(kind);
    setMessage('');
    setError('');
    try {
      const updated = await api[kind](job.id);
      setActionRecord(updated);
      setMessage(kind === 'cancel'
        ? (isActive(updated) ? 'Cancellation requested.' : `Job is ${updated.state}.`)
        : (updated.state === 'queued' ? 'Run queued for recovery.' : `Job is ${updated.state}.`));
      record.refresh();
      onChange();
    } catch (error) {
      setError(errorMessage(error));
      record.refresh();
      onChange();
    } finally {
      actionInFlight.current = false;
      setAction('');
    }
  }
  const metrics = Object.entries(job.progress ?? {}).filter(([, value]) =>
    typeof value === 'number' || typeof value === 'string' || typeof value === 'boolean');
  return <Panel title={operationNames[job.operation]} actions={<Status value={job.state} />}>
    <Values>
      <Entry name="Job ID"><code>{job.id}</code></Entry>
      <Entry name="Started"><time dateTime={job.created_at}>{date(job.created_at)}</time></Entry>
      <Entry name="CPU threads">{job.threads}</Entry>
      <Entry name="Last update"><time dateTime={job.updated_at}>{date(job.updated_at)}</time></Entry>
    </Values>
    <div className="job-actions">
      {isActive(job) && <button className="button" disabled={!!action || message === 'Cancellation requested.'} type="button" onClick={() => void update('cancel')}>Cancel job</button>}
      {resumable && !isActive(job) && <button className="button primary" disabled={!!action} type="button" onClick={() => void update('resume')}>Resume from checkpoint</button>}
    </div>
    <Notice error>{error || record.error || feed.error || job.error}</Notice>
    <Notice>{message}</Notice>
    {job.operation === 'evaluate' && <EvaluationComparison job={job} />}
    {job.operation === 'train' && <MetricChart events={feed.events} />}
    {metrics.length > 0 && <details className="diagnostics" open><summary>Latest progress</summary>
      <Values>{metrics.map(([key, value]) => <Entry name={key.replaceAll('_', ' ')} key={key}>{renderMetricValue(value)}</Entry>)}</Values>
    </details>}
    {job.result != null && <details className="diagnostics" open><summary>Result</summary><JsonValue value={job.result} /></details>}
    {feed.events.length > 0 && <details className="diagnostics"><summary>Recent job events</summary>
      <ol className="events">{feed.events.slice(-30).reverse().map((event) => <li key={event.id}>
        <time dateTime={event.created_at}>{date(event.created_at)}</time><span>{eventSummary(event.data)}</span>
      </li>)}</ol>
    </details>}
    <details className="diagnostics"><summary>Submitted configuration</summary><JsonValue value={job.spec} /></details>
  </Panel>;
}
