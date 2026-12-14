export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
export type JsonObject = { [key: string]: Json };

export interface Project {
  id: string;
  name: string;
  created_at: string;
}

export interface Artifact {
  path: string;
  kind: 'file' | 'directory';
  bytes: number | null;
}

export interface Deployment {
  id: string;
  project_id: string;
  name: string;
  model: string;
  dataset: string | null;
  enabled: boolean;
  created_at: string;
}

export interface Generation {
  prompt: string;
  max_new_tokens: number;
  seed: number;
  temperature: number;
  threads: number;
}

export interface Hardware {
  architecture: string;
  model_name?: string | null;
  logical_cpus: number;
  physical_cores?: number | null;
  affinity_threads?: number;
  effective_threads: number;
  cpu_quota?: number | null;
  instruction_sets?: string[];
  memory_total_bytes: number;
  memory_available_bytes: number;
  host_memory_available_bytes?: number;
  swap_total_bytes?: number;
  swap_free_bytes?: number;
  cgroup_memory_limit_bytes?: number | null;
  cgroup_memory_available_bytes?: number | null;
  numa_nodes?: { id: number; cpus: number[]; memory_total_bytes?: number | null }[];
  load_average?: number[] | null;
}

export interface PipelineWorker {
  rank: number;
  host: string;
  transport: 'local' | 'ssh';
  threads: number;
  effective_threads: number;
  memory_total_bytes: number;
  memory_available_bytes: number;
  estimated_bytes: number;
  start: number;
  end: number;
  parameters: number;
  rss_bytes: number | null;
  cpu_percent: number | null;
}

export interface PipelineSnapshot {
  version: 1;
  updated_at: number;
  state: 'planned' | 'running' | 'completed' | 'failed';
  step: number;
  steps: number;
  loss: number | null;
  workers: PipelineWorker[];
}

// Reject incomplete snapshots before they replace the last readable sample.
function validSnapshot(snapshot: PipelineSnapshot) {
  return snapshot.version === 1 && ['planned', 'running', 'completed', 'failed'].includes(snapshot.state)
    && Number.isFinite(snapshot.updated_at) && Number.isFinite(new Date(snapshot.updated_at * 1000).getTime())
    && Number.isInteger(snapshot.step) && Number.isInteger(snapshot.steps)
    && (snapshot.loss === null || Number.isFinite(snapshot.loss))
    && Array.isArray(snapshot.workers) && snapshot.workers.length > 0
    && snapshot.workers.every((worker) => worker && typeof worker.host === 'string'
      && (worker.transport === 'ssh' || worker.transport === 'local')
      && [worker.rank, worker.start, worker.end, worker.parameters, worker.threads, worker.effective_threads,
        worker.memory_total_bytes, worker.memory_available_bytes, worker.estimated_bytes]
        .every((value) => Number.isInteger(value) && value >= 0)
      && worker.start < worker.end
      && (worker.cpu_percent === null || Number.isFinite(worker.cpu_percent))
      && (worker.rss_bytes === null || Number.isFinite(worker.rss_bytes)));
}

export interface Settings {
  max_jobs: number;
  max_threads_per_job: number;
  max_upload_bytes: number;
  remote_access: boolean;
  database: string;
  max_queued_jobs?: number;
  memory_budget_bytes?: number;
  worker_memory_reservation_bytes?: number;
  upload_timeout_seconds?: number;
}

export type Operation =
  | 'prepare_dataset'
  | 'verify_dataset'
  | 'create_model'
  | 'train'
  | 'merge_adapter'
  | 'evaluate'
  | 'export_model'
  | 'infer';

export type JobState = 'queued' | 'running' | 'succeeded' | 'failed' | 'canceled' | 'interrupted';

export interface Job {
  id: string;
  project_id: string;
  operation: Operation;
  threads: number;
  spec: JsonObject;
  state: JobState;
  progress: JsonObject | null;
  result: Json;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface JobEvent {
  id: number;
  data: JsonObject;
  created_at: string;
}

export interface JobRequest {
  operation: Operation;
  threads: number;
  spec: JsonObject;
}

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

const base = '/api/v1';
const encode = encodeURIComponent;

export class Api {
  private token: string;
  private uploadKeys = new WeakMap<File, string>();

  constructor(token: string) {
    this.token = token;
  }

  private async request(path: string, init: RequestInit = {}, signal?: AbortSignal): Promise<Response> {
    const headers = new Headers(init.headers);
    headers.set('Authorization', `Bearer ${this.token}`);
    if (!headers.has('Accept')) headers.set('Accept', 'application/json');
    const response = await fetch(base + path, { ...init, signal, headers, redirect: 'error' });
    if (!response.ok) {
      const body: unknown = await response.json().catch(() => null);
      const message =
        typeof body === 'object' && body !== null && 'error' in body && typeof body.error === 'string'
          ? body.error
          : `Request failed with HTTP ${response.status}.`;
      throw new ApiError(response.status, message);
    }
    return response;
  }

  private async send<T>(path: string, init: RequestInit = {}, signal?: AbortSignal): Promise<T> {
    const response = await this.request(path, init, signal);
    return (await response.json()) as T;
  }

  private post<T>(path: string, body?: object) {
    return this.send<T>(path, {
      method: 'POST',
      ...(body && { body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } }),
    });
  }

  projects = (signal?: AbortSignal) => this.send<Project[]>('/projects', {}, signal);
  createProject = (name: string) => this.post<Project>('/projects', { name });
  hardware = (signal?: AbortSignal) => this.send<Hardware>('/hardware', {}, signal);
  pipeline = async (signal?: AbortSignal) => {
    const snapshot = await this.send<PipelineSnapshot | null>('/pipeline', { cache: 'no-store' }, signal);
    if (snapshot !== null && !validSnapshot(snapshot)) throw new Error('Invalid pipeline snapshot.');
    return snapshot;
  };
  settings = (signal?: AbortSignal) => this.send<Settings>('/settings', {}, signal);
  artifacts = (project: string, signal?: AbortSignal) =>
    this.send<Artifact[]>(`/projects/${encode(project)}/artifacts`, {}, signal);
  upload = (project: string, file: File) => {
    let key = this.uploadKeys.get(file);
    if (!key) {
      key = crypto.randomUUID();
      this.uploadKeys.set(file, key);
    }
    return this.send<Artifact>(`/projects/${encode(project)}/sources/${encode(file.name)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/octet-stream', 'Idempotency-Key': key },
      body: file,
    });
  };
  jobs = (project: string, signal?: AbortSignal) =>
    this.send<Job[]>(`/projects/${encode(project)}/jobs`, {}, signal);
  submit = (project: string, job: JobRequest) =>
    this.post<Job>(`/projects/${encode(project)}/jobs`, job);
  job = (job: string, signal?: AbortSignal) => this.send<Job>(`/jobs/${encode(job)}`, {}, signal);
  events = (job: string, after = 0, signal?: AbortSignal) =>
    this.send<JobEvent[]>(`/jobs/${encode(job)}/events?after=${after}`, {}, signal);
  deployments = (project: string, signal?: AbortSignal) =>
    this.send<Deployment[]>(`/projects/${encode(project)}/deployments`, {}, signal);
  createDeployment = (project: string, spec: { name: string; model: string; dataset?: string }) =>
    this.post<Deployment>(`/projects/${encode(project)}/deployments`, spec);
  setDeployment = (id: string, enabled: boolean) =>
    this.send<Deployment>(`/deployments/${encode(id)}`, {
      method: 'PATCH',
      body: JSON.stringify({ enabled }),
      headers: { 'Content-Type': 'application/json' },
    });
  generate = (id: string, spec: Generation) => this.post<Job>(`/deployments/${encode(id)}/generate`, spec);
  async downloadArtifact(project: string, path: string, limit: number) {
    const response = await this.request(`/projects/${encode(project)}/artifacts/${path.split('/').map(encode).join('/')}`, {
      headers: { Accept: 'application/octet-stream' },
    });
    if (!response.body) throw new Error('The server returned an empty response.');
    const reader = response.body.getReader();
    const chunks: Uint8Array<ArrayBuffer>[] = [];
    let size = 0;
    try {
      for (;;) {
        const item = await reader.read();
        if (item.done) break;
        size += item.value.byteLength;
        if (size > limit) throw new Error('The file exceeds the browser download limit.');
        chunks.push(new Uint8Array(item.value));
      }
    } finally {
      await reader.cancel();
    }
    return new Blob(chunks, { type: 'application/octet-stream' });
  }
  cancel = (job: string) => this.post<Job>(`/jobs/${encode(job)}/cancel`);
  resume = (job: string) => this.post<Job>(`/jobs/${encode(job)}/resume`);
}

export const operationNames: Record<Operation, string> = {
  prepare_dataset: 'Prepare dataset',
  verify_dataset: 'Verify dataset',
  create_model: 'Create model',
  train: 'Train model',
  merge_adapter: 'Merge adapter',
  evaluate: 'Evaluate model',
  export_model: 'Export model',
  infer: 'Generate text',
};

export const isActive = (job: Job) => job.state === 'queued' || job.state === 'running';

export function errorMessage(error: unknown) {
  if (error instanceof ApiError && error.status === 401) {
    return 'The server rejected this access token.';
  }
  if (error instanceof TypeError) {
    return 'Could not reach the Paracore API.';
  }
  return error instanceof Error ? error.message : 'The request failed.';
}

export const number = new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 });

export function bytes(value: number | null | undefined) {
  if (value == null) return 'Unavailable';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  const step = value > 0 ? Math.min(units.length - 1, Math.floor(Math.log(value) / Math.log(1024))) : 0;
  return `${number.format(value / 1024 ** step)} ${units[step]}`;
}

export function date(value: string) {
  return new Date(value).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
}
