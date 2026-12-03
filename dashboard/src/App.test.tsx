import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { App } from './App';
import type { Artifact, Job, Project } from './api';

const timestamp = '2026-12-03T16:00:00.000Z';
const initialProject: Project = { id: 'project-1', name: 'Research corpus', created_at: timestamp };
const token = 'test-only-session-token';
const routeBase = '/api/v1';
const projectRoute = `/projects/${initialProject.id}`;

function server({ projects = [initialProject], artifacts = [], jobs = [], prepare = undefined }: {
  projects?: Project[];
  artifacts?: Artifact[];
  jobs?: Job[];
  prepare?: (job: Job) => void;
} = {}) {
  const fetch = vi.fn(async (request: string, init?: RequestInit): Promise<Response> => {
    const url = request.replace(routeBase, '');
    const method = init?.method ?? 'GET';
    if (new Headers(init?.headers).get('Authorization') !== `Bearer ${token}`) {
      return Response.json({ error: 'Unauthorized' }, { status: 401 });
    }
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
    expect(screen.getByRole('heading', { name: 'Connect to Local AI' })).toBeTruthy();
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
});
