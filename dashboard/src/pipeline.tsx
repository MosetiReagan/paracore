import { useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { bytes, date, number } from './api';
import type { Api, PipelineSnapshot, PipelineWorker } from './api';
import { usePolling } from './poll';
import { Empty, Entry, Notice, Panel } from './ui';

const pollMs = 5000;

function ageLabel(seconds: number) {
  if (seconds < 60) return Math.floor(seconds) + 's ago';
  if (seconds < 3600) return Math.floor(seconds / 60) + 'm ago';
  if (seconds < 86400) return Math.floor(seconds / 3600) + 'h ago';
  return Math.floor(seconds / 86400) + 'd ago';
}

function SnapshotTime({ snapshot, offline }: { snapshot: PipelineSnapshot; offline: boolean }) {
  // Keep time advancing even when polls fail or an in-flight request stalls.
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), pollMs);
    return () => clearInterval(timer);
  }, []);
  const timestamp = new Date(snapshot.updated_at * 1000).toISOString();
  const age = Math.max(0, now / 1000 - snapshot.updated_at);
  const stale = snapshot.state === 'running' && age > 120;
  const uncertain = snapshot.state === 'running' && (offline || stale);
  const historical = snapshot.state === 'completed' || snapshot.state === 'failed';
  const stateClass = snapshot.state === 'completed' ? 'succeeded' : snapshot.state;
  return <div className="pipeline-state">
    <span role="status" className={'status status-' + (uncertain ? 'interrupted' : stateClass)}>
      {stale ? 'Stale · last reported running' : uncertain ? 'Last reported running' : snapshot.state}
    </span>
    <span>{historical ? 'Historical snapshot' : 'CLI snapshot'} <time dateTime={timestamp} title={date(timestamp)}>{ageLabel(age)}</time></span>
    <span>Step {number.format(snapshot.step)} of {number.format(snapshot.steps)}</span>
    {snapshot.loss !== null && <span>Loss {number.format(snapshot.loss)}</span>}
  </div>;
}

function Worker({ worker }: { worker: PipelineWorker }) {
  const { start, end, cpu_percent: cpu, rss_bytes: memory } = worker;
  return <li>
    <h3>Rank {worker.rank} · {worker.host} <span className="status">{worker.transport === 'ssh' ? 'SSH' : 'Local'}</span></h3>
    <dl className="values">
      <Entry name={end === start + 1 ? 'Layer' : 'Layers'}>{end === start + 1 ? start + 1 : (start + 1) + '–' + end}</Entry>
      <Entry name="Parameters">{number.format(worker.parameters)}</Entry>
      <Entry name="Assigned threads">{worker.threads} of {worker.effective_threads}</Entry>
      <Entry name="CPU usage">{cpu === null ? 'Unavailable' : number.format(cpu) + '%'}</Entry>
      <Entry name="Resident memory">{bytes(memory)}</Entry>
      <Entry name="Memory estimate">{bytes(worker.estimated_bytes)}</Entry>
      <Entry name="Host RAM at plan time">{bytes(worker.memory_available_bytes)} available of {bytes(worker.memory_total_bytes)}</Entry>
    </dl>
  </li>;
}

function PipelineResources({ snapshot, offline }: { snapshot: PipelineSnapshot; offline: boolean }) {
  const { workers } = snapshot;
  // Multiple stages can share one host. Count its capacity just once.
  const hosts = new Map(workers.map(worker => [worker.host, worker]));
  const machines = [...hosts.values()];
  const ram = machines.reduce((sum, host) => sum + host.memory_total_bytes, 0);
  const available = machines.reduce((sum, host) => sum + host.memory_available_bytes, 0);
  const threads = machines.reduce((sum, host) => sum + host.effective_threads, 0);
  const assigned = workers.reduce((sum, worker) => sum + worker.threads, 0);
  return <div className="stack">
    <SnapshotTime snapshot={snapshot} offline={offline} />
    <dl className="pipeline-totals">
      <Entry name="Hosts">{hosts.size}</Entry>
      <Entry name="CPU threads">{assigned} of {threads} assigned</Entry>
      <Entry name="Combined RAM">{bytes(ram)}</Entry>
      <Entry name="Available at plan time">{bytes(available)}</Entry>
    </dl>
    <ul className="pipeline-workers" aria-label="Pipeline workers">
      {workers.map(worker => <Worker key={worker.rank} worker={worker} />)}
    </ul>
    <p className="muted">Each worker stores its own layers and optimizer state. Layers start at 1. CPU usage of 100% represents one logical CPU.</p>
  </div>;
}

export function PipelinePanel({ api }: { api: Api }) {
  const { value, error, refresh } = usePolling(api.pipeline, pollMs);
  return <Panel title="Pipeline resources" actions={
    <button type="button" className="button compact" onClick={refresh} aria-label="Refresh pipeline resources">
      <RefreshCw size={14} aria-hidden="true" /> Refresh
    </button>
  }>
    {error && <Notice error>Could not refresh pipeline resources. {error}{value && ' Showing the last available snapshot.'}</Notice>}
    {!error && value === undefined && <Empty><span role="status">Loading pipeline resources…</span></Empty>}
    {!error && value === null && <Empty>
      <span>No pipeline snapshot is available. Set <code>status_file</code> in the inventory to match <code>serve --pipeline-status-file</code>, then plan or run the pipeline.</span>
    </Empty>}
    {value && <PipelineResources snapshot={value} offline={Boolean(error)} />}
  </Panel>;
}
