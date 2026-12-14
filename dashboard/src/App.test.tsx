import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { App } from './App';
import type { Artifact, Deployment, Job, Project } from './api';

const timestamp = '2026-12-03T16:00:00.000Z';
const initialProject: Project = { id: 'project-1', name: 'Research corpus', created_at: timestamp };
const token = 'test-only-session-token';
const routeBase = '/api/v1';
const projectRoute = `/projects/${initialProject.id}`;

function server({ projects = [initialProject], artifacts = [], jobs = [], deployments = [], prepare, respond }: {
  projects?: Project[];
  artifacts?: Artifact[];
  jobs?: Job[];
  deployments?: Deployment[];
  prepare?: (job: Job) => void;
  respond?: (url: string, init?: RequestInit) => Response | undefined;
} = {}) {
  const fetch = vi.fn(async (request: string, init?: RequestInit): Promise<Response> => {
    const url = request.replace(routeBase, '');
    const method = init?.method ?? 'GET';
    if (new Headers(init?.headers).get('Authorization') !== `Bearer ${token}`) {
      return Response.json({ error: 'Unauthorized' }, { status: 401 });
    }
    const response = respond?.(url, init);
    if (response) return response;
    if (url === '/projects' && method === 'POST') {
      const { name } = JSON.parse(String(init?.body));
      const entry = { ...initialProject, name };
      projects.push(entry);
      return Response.json(entry);
    }
    if (url === '/projects') return Response.json(projects);
    if (url === '/hardware') return Response.json({
      architecture: 'x86_64', logical_cpus: 8, effective_threads: 4,
      memory_total_bytes: 8589934592, memory_available_bytes: 4294967296,
    });
    if (url === '/settings') return Response.json({
      max_jobs: 1, max_threads_per_job: 3, max_upload_bytes: 1048576, remote_access: false, database: 'postgresql',
    });
    if (url === `${projectRoute}/artifacts`) return Response.json(artifacts);
    if (url.startsWith(`${projectRoute}/sources/`) && method === 'PUT') {
      const entry: Artifact = { path: `sources/${url.split('/').at(-1)}`, kind: 'file', bytes: (init?.body as File).size };
      artifacts.push(entry);
      return Response.json(entry);
    }
    if (url === `${projectRoute}/deployments`) {
      if (method === 'POST') {
        const entry: Deployment = {
          id: 'deployment-1', project_id: initialProject.id, dataset: null, enabled: true, created_at: timestamp,
          ...JSON.parse(String(init?.body)),
        };
        deployments.push(entry);
        return Response.json(entry);
      }
      return Response.json(deployments);
    }
    if (url === '/deployments/deployment-1' && method === 'PATCH') {
      deployments[0] = { ...deployments[0], ...JSON.parse(String(init?.body)) };
      return Response.json(deployments[0]);
    }
    if (url === '/deployments/deployment-1/generate' && method === 'POST') {
      const { threads, ...spec } = JSON.parse(String(init?.body));
      const job: Job = {
        id: 'job-deploy', project_id: initialProject.id, operation: 'infer', threads,
        spec: { ...spec, model: deployments[0].model }, state: 'queued', progress: null, error: null,
        result: null, created_at: timestamp, updated_at: timestamp,
      };
      jobs.push(job);
      return Response.json(job);
    }
    if (url === `${projectRoute}/jobs` && method === 'POST') {
      const entry: Job = {
        id: 'job-1', project_id: initialProject.id, state: 'queued', progress: null, result: null, error: null,
        created_at: timestamp, updated_at: timestamp, ...JSON.parse(String(init?.body)),
      };
      jobs.push(entry);
      prepare?.(entry);
      return Response.json(entry);
    }
    if (url === `${projectRoute}/jobs`) return Response.json(jobs);
    if (url.startsWith('/jobs/')) {
      if (url.endsWith('/resume')) {
        jobs[0] = { ...jobs[0], state: 'queued', updated_at: '2026-12-03T16:01:00.000Z' };
        return Response.json(jobs[0]);
      }
      if (url.includes('/events')) return Response.json([]);
      return Response.json(jobs[0]);
    }
    throw new Error(`Unexpected request: ${method} ${url}`);
  });
  vi.stubGlobal('fetch', fetch);
  return fetch;
}

async function connect() {
  const user = userEvent.setup();
  render(<App />);
  fireEvent.change(screen.getByLabelText('API access token'), { target: { value: token } });
  await user.click(screen.getByRole('button', { name: 'Connect to API' }));
  return user;
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('Remediation workflows', () => {
  it('requests authenticated pipeline snapshots only on Hardware and handles an unconfigured pipeline', async () => {
    const fetch = server({ projects: [], respond: (url) => url === '/pipeline' ? Response.json(null) : undefined });
    const user = await connect();
    const hardware = await screen.findByRole('button', { name: 'Hardware' });
    expect(fetch.mock.calls.some(([url]) => url.endsWith('/pipeline'))).toBe(false);
    await user.click(hardware);
    await screen.findByText(/No pipeline snapshot is available/);
    expect(screen.getByText('serve --pipeline-status-file')).toBeTruthy();
    expect(screen.getByText('Effective available RAM')).toBeTruthy();
    const [, init] = fetch.mock.calls.find(([url]) => url === routeBase + '/pipeline')!;
    expect(init?.cache).toBe('no-store');
    expect(new Headers(init?.headers).get('Authorization')).toBe('Bearer ' + token);
  });

  const stopped: Job = {
    id: 'job-recover', project_id: initialProject.id, operation: 'train', threads: 2,
    spec: { output: 'runs/training' }, state: 'interrupted', progress: null, result: null, error: null,
    created_at: timestamp, updated_at: timestamp,
  };
  const checkpoint: Artifact = { path: 'runs/training/checkpoints/step-1', kind: 'directory', bytes: null };

  it('submits a pinned baseline comparison and shows a failed quality check on a completed evaluation', async () => {
    const fetch = server({ prepare: (job) => {
      job.state = 'succeeded';
      job.result = {
        loss: 2.25, perplexity: 9.4877, tokens: 48, batches: 3,
        provenance: { model: { sha256: 'candidate-digest' }, dataset_fingerprint: 'dataset-digest' },
        comparison: {
          baseline: { loss: 2, perplexity: 7.389, tokens: 48, batches: 3,
            provenance: { model: { sha256: 'baseline-digest' }, dataset_fingerprint: 'dataset-digest' } },
          loss_delta: 0.25, max_loss_increase: 0.00001, passed: false,
        },
      };
    } });
    const user = await connect();
    await screen.findByRole('heading', { name: 'Overview' });
    await user.click(screen.getByRole('button', { name: 'Evaluation' }));
    fireEvent.change(screen.getByLabelText('Model', { exact: true }), { target: { value: 'models/candidate' } });
    fireEvent.change(screen.getByLabelText('Dataset', { exact: true }), { target: { value: 'datasets/stable' } });
    fireEvent.change(screen.getByLabelText('Baseline model (optional)'), { target: { value: 'models/baseline' } });
    fireEvent.change(screen.getByLabelText('Maximum loss increase'), { target: { value: '0.00001' } });
    await user.click(screen.getByRole('button', { name: 'Evaluate model' }));
    const panel = (await screen.findByRole('heading', { name: 'Evaluate model' })).closest('section')!;
    await within(panel).findByText('Regression check failed.');
    expect(within(panel).getByText('succeeded')).toBeTruthy();
    const decision = within(panel).getByLabelText('Model regression comparison');
    expect(within(decision).getByText('0.00001')).toBeTruthy();
    expect(within(decision).getByText('models/baseline')).toBeTruthy();
    expect(within(decision).getByText(/candidate-digest/)).toBeTruthy();
    const [, init] = fetch.mock.calls.find(([url, init]) => url.endsWith('/jobs') && init?.method === 'POST')!;
    expect(JSON.parse(String(init?.body))).toMatchObject({ operation: 'evaluate', spec: {
      model: 'models/candidate', dataset: 'datasets/stable', baseline: 'models/baseline', max_loss_increase: 0.00001,
    } });
    await user.click(screen.getByRole('button', { name: 'Evaluation' }));
    await screen.findByText('Regression check failed.');
  });

  it('keeps a rejected resume stopped and displays its capacity explanation', async () => {
    server({ jobs: [{ ...stopped }], artifacts: [checkpoint], respond: (url) => url.endsWith('/resume')
      ? Response.json({ error: 'Job requires 2 threads; configured maximum is 1.' }, { status: 400 }) : undefined });
    const user = await connect();
    await screen.findByRole('heading', { name: 'Overview' });
    await user.click(screen.getByRole('button', { name: 'Checkpoints' }));
    await user.click(await screen.findByRole('button', { name: 'runs/training' }));
    await user.click(await screen.findByRole('button', { name: 'Resume from checkpoint' }));
    await screen.findByText('Job requires 2 threads; configured maximum is 1.');
    const panel = screen.getByRole('heading', { name: 'Train model' }).closest('section')!;
    expect(within(panel).getByText('interrupted')).toBeTruthy();
    expect(within(panel).queryByText('Run queued for recovery.')).toBeNull();
    expect(within(panel).getByRole('button', { name: 'Resume from checkpoint' })).toBeTruthy();
  });

  it('offers both GGUF runtime files with the supported CPU launch command', async () => {
    server({ artifacts: [
      { path: 'exports/cpu/model.gguf', kind: 'file', bytes: 89792 },
      { path: 'exports/cpu/model.runtime.json', kind: 'file', bytes: 500 },
    ] });
    const user = await connect();
    await screen.findByRole('heading', { name: 'Overview' });
    await user.click(screen.getByRole('button', { name: 'Export & deploy' }));
    await screen.findByRole('button', { name: 'Download exports/cpu/model.gguf' });
    expect(screen.getByRole('button', { name: 'Download exports/cpu/model.runtime.json' })).toBeTruthy();
    expect(screen.getByText('python -m local_ai_worker.gguf_runtime --model model.gguf --server /path/to/llama-server')).toBeTruthy();
  });

  it('reflects an already-running duplicate resume response without claiming it is queued', async () => {
    server({ jobs: [{ ...stopped }], artifacts: [checkpoint], respond: (url) => url.endsWith('/resume')
      ? Response.json({ ...stopped, state: 'running', updated_at: '2026-12-03T16:01:00.000Z' }) : undefined });
    const user = await connect();
    await screen.findByRole('heading', { name: 'Overview' });
    await user.click(screen.getByRole('button', { name: 'Checkpoints' }));
    await user.click(await screen.findByRole('button', { name: 'runs/training' }));
    await user.click(await screen.findByRole('button', { name: 'Resume from checkpoint' }));
    await screen.findByText('Job is running.');
    const panel = screen.getByRole('heading', { name: 'Train model' }).closest('section')!;
    expect(within(panel).getByText('running')).toBeTruthy();
    expect(within(panel).queryByText('Run queued for recovery.')).toBeNull();
    expect(within(panel).queryByRole('button', { name: 'Resume from checkpoint' })).toBeNull();
    expect(within(panel).getByRole('button', { name: 'Cancel job' })).toBeTruthy();
    const history = screen.getByRole('heading', { name: 'Experiment history' }).closest('section')!;
    await within(history).findByText('running');
    expect(within(history).queryByText('interrupted')).toBeNull();
  });

  it('keeps experiment history consistent with a newer selected-job response when the project list lags', async () => {
    const finished: Job = { ...stopped, state: 'succeeded', updated_at: '2026-12-03T16:01:00.000Z' };
    const fetch = server({ jobs: [{ ...stopped, state: 'running' }], respond: (url) => url === '/jobs/job-recover'
      ? Response.json(finished) : undefined });
    const user = await connect();
    await screen.findByRole('heading', { name: 'Overview' });
    await user.click(within(screen.getByRole('navigation', { name: 'Workbench' })).getByRole('button', { name: 'Experiments' }));
    const details = screen.getByRole('heading', { name: 'Train model' }).closest('section')!;
    await within(details).findByText('succeeded');
    const history = screen.getByRole('heading', { name: 'Experiment history' }).closest('section')!;
    await within(history).findByText('succeeded');
    expect(within(history).queryByText('running')).toBeNull();
    await waitFor(() => expect(fetch.mock.calls.filter(([url]) => url === `${routeBase}${projectRoute}/jobs`).length).toBeGreaterThan(1), { timeout: 4000 });
    expect(within(history).getByText('succeeded')).toBeTruthy();
    expect(within(history).queryByText('running')).toBeNull();
  });

  it.each([
    ['omitted fractional seconds', '2026-12-03T16:01:00Z', '2026-12-03T16:01:00.000001Z'],
    ['variable fractional precision', '2026-12-03T16:01:00.1Z', '2026-12-03T16:01:00.100001Z'],
  ])('preserves the newer microsecond job state with %s', async (_description, older, newer) => {
    const finished: Job = { ...stopped, state: 'succeeded', updated_at: newer };
    const fetch = server({ jobs: [{ ...stopped, state: 'running', updated_at: older }], respond: (url) => url === '/jobs/job-recover'
      ? Response.json(finished) : undefined });
    const user = await connect();
    await screen.findByRole('heading', { name: 'Overview' });
    await user.click(within(screen.getByRole('navigation', { name: 'Workbench' })).getByRole('button', { name: 'Experiments' }));
    const details = screen.getByRole('heading', { name: 'Train model' }).closest('section')!;
    await within(details).findByText('succeeded');
    const history = screen.getByRole('heading', { name: 'Experiment history' }).closest('section')!;
    await within(history).findByText('succeeded');
    expect(within(history).queryByText('running')).toBeNull();
    await waitFor(() => expect(fetch.mock.calls.filter(([url]) => url === `${routeBase}${projectRoute}/jobs`).length).toBeGreaterThan(1), { timeout: 4000 });
    expect(within(history).getByText('succeeded')).toBeTruthy();
    expect(within(history).queryByText('running')).toBeNull();
  });

  it('orders project jobs chronologically across fractional timestamp spellings', async () => {
    server({ jobs: [
      { ...stopped, id: 'older-job', spec: { output: 'runs/older' }, updated_at: '2026-12-03T16:01:00Z' },
      { ...stopped, id: 'newer-job', spec: { output: 'runs/newer' }, updated_at: '2026-12-03T16:01:00.000001Z' },
    ] });
    await connect();
    const recent = (await screen.findByRole('heading', { name: 'Recent jobs' })).closest('section')!;
    const jobs = await within(recent).findAllByRole('button', { name: /Train model/ });
    expect(jobs[0].textContent).toContain('runs/newer');
    expect(jobs[1].textContent).toContain('runs/older');
  });
});

describe('Pretrained CPU fine-tuning', () => {
  function directory(path: string, ...files: string[]): Artifact[] {
    return [
      { path, kind: 'directory', bytes: null },
      ...files.map((name): Artifact => ({ path: path + '/' + name, kind: 'file', bytes: 64 })),
    ];
  }

  const artifacts = [
    ...directory('sources', 'corpus.txt'),
    ...directory('models/native', 'config.json', 'tokenizer.json', 'model.safetensors', 'artifact.json'),
    ...directory('models/qwen', 'config.json', 'tokenizer.json', 'model.safetensors'),
    ...directory('models/sharded', 'config.json', 'tokenizer.json', 'model.safetensors.index.json'),
    ...directory('runs/lora/adapter', 'adapter.safetensors', 'adapter.json'),
    ...directory('runs/qlora/adapter', 'adapter.safetensors', 'qlora.json'),
  ];

  function suggestions(input: HTMLInputElement) {
    return Array.from(input.list!.options, (option) => option.value);
  }

  it('uses the checkpoint tokenizer exclusively when preparing a QLoRA dataset', async () => {
    const jobs: Job[] = [];
    server({ artifacts, jobs });
    const user = await connect();
    await user.click(await screen.findByRole('button', { name: 'Datasets' }));
    await user.click(await screen.findByRole('checkbox', { name: 'sources/corpus.txt' }));
    fireEvent.change(screen.getByLabelText('Reuse tokenizer (optional)'), { target: { value: 'native/tokenizer.json' } });
    await user.click(screen.getByRole('checkbox', { name: /pretrained Qwen tokenizer/ }));
    expect(screen.queryByLabelText('Reuse tokenizer (optional)')).toBeNull();
    expect(screen.queryByLabelText('Vocabulary target')).toBeNull();
    const model = screen.getByLabelText<HTMLInputElement>('Pretrained model directory');
    expect(suggestions(model)).toEqual(['models/qwen', 'models/sharded']);
    expect(model.required).toBe(true);
    fireEvent.change(model, { target: { value: 'models/qwen' } });
    await user.click(screen.getByRole('button', { name: 'Prepare dataset' }));
    await screen.findByRole('heading', { name: 'Experiments' });
    expect(jobs[0]).toMatchObject({ operation: 'prepare_dataset', spec: {
      sources: ['sources/corpus.txt'], pretrained: 'models/qwen', block_size: 32,
    } });
    expect(jobs[0].spec).not.toHaveProperty('vocab_size');
    expect(jobs[0].spec).not.toHaveProperty('tokenizer');
  });

  it('resets the base selection and uses low-memory defaults in QLoRA mode', async () => {
    const jobs: Job[] = [];
    server({ artifacts, jobs });
    const user = await connect();
    await user.click(await screen.findByRole('button', { name: 'Configure training' }));
    const mode = screen.getByLabelText('Training mode');
    await user.selectOptions(mode, 'lora');
    fireEvent.change(screen.getByLabelText('Base model'), { target: { value: 'models/native' } });
    await user.selectOptions(mode, 'qlora');
    const model = screen.getByLabelText<HTMLInputElement>('Pretrained model directory');
    expect(model.value).toBe('');
    expect(suggestions(model)).toEqual(['models/qwen', 'models/sharded']);
    fireEvent.change(model, { target: { value: 'models/sharded' } });
    fireEvent.change(screen.getByLabelText('Training dataset'), { target: { value: 'datasets/qwen' } });
    fireEvent.change(screen.getByLabelText('LoRA rank'), { target: { value: '8' } });
    await user.click(screen.getByRole('button', { name: 'Train model' }));
    await screen.findByRole('heading', { name: 'Experiments' });
    expect(jobs[0]).toMatchObject({ operation: 'train', spec: {
      dataset: 'datasets/qwen', model: 'models/sharded', mode: 'qlora', lora_rank: 8, lora_alpha: 8,
      output: 'runs/qlora', batch_size: 1, activation_checkpointing: true,
    } });
  });

  it('separates QLoRA adapters from mergeable adapters', async () => {
    server({ artifacts });
    const user = await connect();
    await user.click(await screen.findByRole('button', { name: 'Models' }));
    await screen.findByRole('heading', { name: 'QLoRA adapters' });
    expect(suggestions(screen.getByLabelText('Adapter'))).toEqual(['runs/lora/adapter']);
    expect(suggestions(screen.getByLabelText('Base model'))).toEqual(['models/native']);
  });

  it.each(['evaluate', 'infer'])('applies a QLoRA adapter in a direct %s job', async (operation) => {
    const jobs: Job[] = [];
    server({ artifacts, jobs });
    const user = await connect();
    const evaluate = operation === 'evaluate';
    await user.click(await screen.findByRole('button', { name: evaluate ? 'Evaluation' : 'Export & deploy' }));
    const panel = within(screen.getByRole('heading', { name: evaluate ? 'Evaluate on the validation split' : 'Local inference' }).closest('section')!);
    const adapter = panel.getByLabelText<HTMLInputElement>('QLoRA adapter (optional)');
    expect(suggestions(adapter)).toEqual(['runs/qlora/adapter']);
    const model = panel.getByLabelText<HTMLInputElement>('Model');
    expect(suggestions(model)).toContain('models/qwen');
    fireEvent.change(model, { target: { value: 'models/qwen' } });
    fireEvent.change(adapter, { target: { value: 'runs/qlora/adapter' } });
    if (evaluate) {
      fireEvent.change(panel.getByLabelText('Dataset'), { target: { value: 'datasets/qwen' } });
      fireEvent.change(panel.getByLabelText('Baseline model (optional)'), { target: { value: 'models/qwen' } });
    } else {
      expect(suggestions(screen.getByLabelText('Deployment model'))).not.toContain('models/qwen');
      fireEvent.change(panel.getByLabelText('Prompt'), { target: { value: 'Once upon a time' } });
    }
    await user.click(panel.getByRole('button', { name: evaluate ? 'Evaluate model' : 'Generate text' }));
    await screen.findByRole('heading', { name: 'Experiments' });
    expect(jobs[0]).toMatchObject({ operation, spec: {
      model: 'models/qwen', adapter: 'runs/qlora/adapter',
      ...(evaluate ? { dataset: 'datasets/qwen', baseline: 'models/qwen' } : { prompt: 'Once upon a time' }),
    } });
  });
});

describe('Workbench API integration', () => {
  it('rejects an invalid bearer token and keeps the session token out of browser storage', async () => {
    const fetch = server();
    const user = userEvent.setup();
    render(<App />);
    fireEvent.change(screen.getByLabelText('API access token'), { target: { value: 'invalid' } });
    await user.click(screen.getByRole('button', { name: 'Connect to API' }));
    await screen.findByRole('alert');
    expect(screen.getByRole('alert').textContent).toContain('rejected this access token');
    fireEvent.change(screen.getByLabelText('API access token'), { target: { value: token } });
    await user.click(screen.getByRole('button', { name: 'Connect to API' }));
    await screen.findByRole('heading', { name: 'Overview' });
    await screen.findByText('8 logical · x86_64');
    expect(fetch.mock.calls[0][0]).toBe('/api/v1/projects');
    expect(localStorage.length).toBe(0);
    expect(sessionStorage.length).toBe(0);
    await user.click(screen.getByRole('button', { name: 'Disconnect API session' }));
    expect(screen.getByRole('heading', { name: 'Connect to Paracore' })).toBeTruthy();
  });

  it('creates a project, uploads a source as bytes, and prepares a dataset in that project', async () => {
    const fetch = server({ projects: [] });
    const user = await connect();
    await screen.findByRole('heading', { name: 'Projects' });
    fireEvent.change(screen.getByLabelText('Project name'), { target: { value: 'Research corpus' } });
    await user.click(screen.getByRole('button', { name: 'Create project' }));
    await screen.findByRole('heading', { name: 'Overview' });
    await user.click(screen.getByRole('button', { name: 'Datasets' }));
    const file = new File(['example'], 'sample.txt', { type: 'text/plain' });
    // jsdom's FormData reads internal FileList state, which user-event cannot set.
    const NativeFormData = FormData;
    vi.stubGlobal('FormData', class extends NativeFormData {
      constructor(form?: HTMLFormElement) {
        super(form);
        const selected = form?.querySelector<HTMLInputElement>('input[type="file"]')?.files?.[0];
        if (selected) this.set('file', selected);
      }
    });
    const uploadInput = screen.getByLabelText<HTMLInputElement>('Source file', { exact: false });
    await user.upload(uploadInput, file);
    fireEvent.submit(uploadInput.form!);
    const choice = await screen.findByRole('checkbox', { name: 'sources/sample.txt' });
    await user.click(choice);
    await user.click(screen.getByRole('button', { name: 'Prepare dataset' }));
    await screen.findByRole('heading', { name: 'Experiments' });
    const [, upload] = fetch.mock.calls.find(([url]) => url.endsWith('/sample.txt'))!;
    expect(upload?.body).toBe(file);
    const [, init] = fetch.mock.calls.find(([url, init]) => url.endsWith('/jobs') && init?.method === 'POST')!;
    expect(JSON.parse(String(init?.body))).toMatchObject({
      operation: 'prepare_dataset', threads: 1,
      spec: { sources: ['sources/sample.txt'], output: 'datasets/prepared', vocab_size: 512, block_size: 64 },
    });
  });

  it('submits a LoRA job and navigates to experiment monitoring', async () => {
    const fetch = server();
    const user = await connect();
    await screen.findByRole('heading', { name: 'Overview' });
    await user.click(screen.getByRole('button', { name: 'Configure training' }));
    await user.selectOptions(screen.getByLabelText('Training mode'), 'lora');
    fireEvent.change(screen.getByLabelText('Training dataset'), { target: { value: 'datasets/training' } });
    fireEvent.change(screen.getByLabelText('Base model'), { target: { value: 'models/base' } });
    await user.click(screen.getByRole('button', { name: 'Train model' }));
    await screen.findByRole('heading', { name: 'Experiments' });
    await screen.findByRole('button', { name: 'Cancel job' });
    const [, init] = fetch.mock.calls.find(([url, init]) => url.endsWith('/jobs') && init?.method === 'POST')!;
    expect(JSON.parse(String(init?.body))).toMatchObject({
      operation: 'train',
      spec: { dataset: 'datasets/training', model: 'models/base', mode: 'lora', lora_rank: 4, output: 'runs/lora' },
    });
  });

  it('resumes a stopped training job with an available checkpoint', async () => {
    const job: Job = {
      id: 'job-recover', project_id: initialProject.id, operation: 'train', threads: 1,
      spec: { output: 'runs/training' }, state: 'interrupted', progress: null, result: null, error: null,
      created_at: timestamp, updated_at: timestamp,
    };
    const fetch = server({ jobs: [job], artifacts: [{ path: 'runs/training/checkpoints/step-1', kind: 'directory', bytes: null }] });
    const user = await connect();
    await screen.findByRole('heading', { name: 'Overview' });
    await user.click(screen.getByRole('button', { name: 'Checkpoints' }));
    await screen.findByText('runs/training/checkpoints/step-1');
    await user.click(screen.getByRole('button', { name: 'runs/training' }));
    const resume = await screen.findByRole('button', { name: 'Resume from checkpoint' });
    await user.click(resume);
    await waitFor(() => expect(fetch.mock.calls.some(([url, init]) => url.endsWith('/job-recover/resume') && init?.method === 'POST')).toBe(true));
    const panel = screen.getByRole('heading', { name: 'Train model' }).closest('section')!;
    await within(panel).findByText('Run queued for recovery.');
    await within(panel).findByRole('button', { name: 'Cancel job' });
  });

  it('registers a deployment, toggles its availability, and submits inference to an enabled target', async () => {
    const fetch = server();
    const user = await connect();
    await screen.findByRole('heading', { name: 'Overview' });
    await user.click(screen.getByRole('button', { name: 'Export & deploy' }));
    fireEvent.change(screen.getByLabelText('Deployment name'), { target: { value: 'Article assistant' } });
    fireEvent.change(screen.getByLabelText('Deployment model'), { target: { value: 'runs/articles/model' } });
    await user.click(screen.getByRole('button', { name: 'Register deployment' }));
    await user.click(await screen.findByRole('button', { name: 'Disable Article assistant' }));
    await user.click(await screen.findByRole('button', { name: 'Enable Article assistant' }));
    await screen.findByRole('button', { name: 'Disable Article assistant' });
    await user.selectOptions(screen.getByLabelText('Inference target'), 'deployment-1');
    fireEvent.change(screen.getByLabelText('Prompt'), { target: { value: 'Write a heading' } });
    await user.click(screen.getByRole('button', { name: 'Generate text' }));
    await screen.findByRole('heading', { name: 'Experiments' });
    const requests = fetch.mock.calls.filter(([url]) => url.includes('/deployments/deployment-1'));
    expect(requests.map(([url, init]) => [url, init?.method, JSON.parse(String(init?.body))])).toEqual([
      ['/api/v1/deployments/deployment-1', 'PATCH', { enabled: false }],
      ['/api/v1/deployments/deployment-1', 'PATCH', { enabled: true }],
      ['/api/v1/deployments/deployment-1/generate', 'POST', {
        prompt: 'Write a heading', threads: 1, max_new_tokens: 32, seed: 42, temperature: 0,
      }],
    ]);
  });
});
