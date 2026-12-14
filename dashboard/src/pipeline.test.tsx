import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Api } from './api';
import type { PipelineSnapshot, PipelineWorker } from './api';
import { PipelinePanel } from './pipeline';

const gib = 1024 ** 3;
const local: PipelineWorker = {
  rank: 0, host: 'desk', transport: 'local', threads: 2, effective_threads: 4,
  memory_total_bytes: 8 * gib, memory_available_bytes: 5 * gib, estimated_bytes: gib,
  start: 0, end: 2, parameters: 200, rss_bytes: gib / 2, cpu_percent: 152.5,
};

function snapshot(): PipelineSnapshot {
  return {
    version: 1, state: 'running', updated_at: Date.now() / 1000, step: 2, steps: 10, loss: 0.25,
    workers: [local, { ...local, rank: 1, start: 2, end: 3, rss_bytes: null, cpu_percent: null }, {
      ...local, rank: 2, start: 3, end: 6, host: 'studio', transport: 'ssh', threads: 3, effective_threads: 8,
      memory_total_bytes: 16 * gib, memory_available_bytes: 10 * gib, cpu_percent: 0, rss_bytes: 0,
    }],
  };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe('Pipeline resources', () => {
  it('counts each machine once and shows each rank’s placement, estimates and measured usage', async () => {
    vi.stubGlobal('fetch', async () => Response.json(snapshot()));
    render(<PipelinePanel api={new Api('test-token')} />);
    expect(screen.getByRole('status').textContent).toMatch(/Loading/);
    const workers = await screen.findByRole('list', { name: 'Pipeline workers' });
    expect(screen.getByText('Hosts').nextElementSibling?.textContent).toBe('2');
    expect(screen.getByText('7 of 12 assigned')).toBeTruthy();
    expect(screen.getByText('24 GiB')).toBeTruthy();
    expect(screen.getByText('15 GiB')).toBeTruthy();
    expect(screen.getByText('Step 2 of 10')).toBeTruthy();
    expect(screen.getByText('Loss 0.25')).toBeTruthy();
    const [first, second, third] = within(workers).getAllByRole('listitem').map((item) => within(item));
    expect(first.getByRole('heading', { name: 'Rank 0 · desk Local' })).toBeTruthy();
    expect(first.getByText('1–2')).toBeTruthy();
    expect(first.getByText('200')).toBeTruthy();
    expect(first.getByText('152.5%')).toBeTruthy();
    expect(first.getByText('512 MiB')).toBeTruthy();
    expect(first.getByText('1 GiB')).toBeTruthy();
    expect(second.getByText('Layer').nextElementSibling?.textContent).toBe('3');
    expect(second.getAllByText('Unavailable')).toHaveLength(2);
    expect(third.getByRole('heading', { name: 'Rank 2 · studio SSH' })).toBeTruthy();
    expect(third.getByText('4–6')).toBeTruthy();
    expect(third.getByText('0%')).toBeTruthy();
    expect(third.getByText('0 B')).toBeTruthy();
    expect(third.getByText('10 GiB available of 16 GiB')).toBeTruthy();
  });

  it('keeps the last snapshot across refresh failures and recovers when a new plan arrives', async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(Response.json(snapshot()))
      .mockResolvedValueOnce(Response.json({ error: 'Status unavailable.' }, { status: 503 }))
      .mockResolvedValueOnce(Response.json({ ...snapshot(), updated_at: 1e24 }))
      .mockResolvedValueOnce(Response.json({ ...snapshot(), state: 'planned', step: 0, loss: null }));
    vi.stubGlobal('fetch', fetch);
    render(<PipelinePanel api={new Api('test-token')} />);
    await screen.findByText('running');
    const refresh = screen.getByRole('button', { name: 'Refresh pipeline resources' });
    fireEvent.click(refresh);
    expect((await screen.findByRole('alert')).textContent).toMatch(/Status unavailable.*last available snapshot/);
    expect(screen.getByText('Last reported running')).toBeTruthy();
    expect(screen.getByText('Step 2 of 10')).toBeTruthy();
    fireEvent.click(refresh);
    await screen.findByText(/Invalid pipeline snapshot/);
    expect(screen.getByText('Step 2 of 10')).toBeTruthy();
    fireEvent.click(refresh);
    await screen.findByText('planned');
    expect(screen.getByText('Step 0 of 10')).toBeTruthy();
    expect(screen.queryByText(/Loss/)).toBeNull();
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('ages a running snapshot past two minutes even while a poll is stalled and aborts on unmount', async () => {
    vi.useFakeTimers();
    const api = new Api('test-token');
    const sample = snapshot();
    const poll = vi.spyOn(api, 'pipeline').mockResolvedValueOnce({ ...sample, updated_at: sample.updated_at - 115 })
      .mockImplementation(() => new Promise(() => {}));
    const { unmount } = render(<PipelinePanel api={api} />);
    await act(async () => {});
    await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
    expect(screen.getByText('running')).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
    expect(screen.getByText('Stale · last reported running')).toBeTruthy();
    expect(poll).toHaveBeenCalledTimes(2);
    unmount();
    expect(poll.mock.calls[1][0]?.aborted).toBe(true);
  });

  it.each(['completed', 'failed'])('identifies old %s snapshots as historical', async (state) => {
    vi.stubGlobal('fetch', async () => Response.json({ ...snapshot(), state, updated_at: 1 }));
    render(<PipelinePanel api={new Api('test-token')} />);
    await screen.findByText(/Historical snapshot/);
    expect(screen.getByRole('status').textContent).toBe(state);
  });
});
