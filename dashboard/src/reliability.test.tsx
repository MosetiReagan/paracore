import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Api, ApiError } from './api';
import { RequestForm } from './ui';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('Request reliability', () => {
  it('submits once for overlapping submit events and clears stale confirmation when inputs change', async () => {
    let complete: (() => void) | undefined;
    const submit = vi.fn(() => new Promise<void>((resolve) => { complete = resolve; }));
    render(<RequestForm label="Upload" pendingLabel="Uploading source…" success="Source uploaded." submit={submit}>
      <label>Source name<input name="name" defaultValue="source.txt" /></label>
    </RequestForm>);
    const input = screen.getByLabelText<HTMLInputElement>('Source name');
    fireEvent.submit(input.form!);
    fireEvent.submit(input.form!);
    expect(submit).toHaveBeenCalledTimes(1);
    expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Uploading source…' }).disabled).toBe(true);
    expect(screen.queryByText('Source uploaded.')).toBeNull();
    await act(async () => complete!());
    await screen.findByText('Source uploaded.');
    fireEvent.change(input, { target: { value: 'next.txt' } });
    expect(screen.queryByText('Source uploaded.')).toBeNull();
  });

  it('uses one idempotency key when retrying an uncertain upload and a new key for a new selection', async () => {
    const seen: string[] = [];
    const fetch = vi.fn(async (_url: string, init?: RequestInit) => {
      seen.push(new Headers(init?.headers).get('Idempotency-Key')!);
      if (seen.length === 1) return Response.json({ error: 'Database temporarily unavailable.' }, { status: 503 });
      return Response.json({ path: 'sources/data.txt', kind: 'file', bytes: 4 });
    });
    vi.stubGlobal('fetch', fetch);
    const api = new Api('unit-test-token');
    const selected = new File(['data'], 'data.txt');
    await expect(api.upload('project', selected)).rejects.toBeInstanceOf(ApiError);
    await api.upload('project', selected);
    await api.upload('project', new File(['data'], 'data.txt'));
    expect(seen[0]).toMatch(/^[0-9a-f-]{36}$/);
    expect(seen[1]).toBe(seen[0]);
    expect(seen[2]).not.toBe(seen[0]);
    expect(fetch.mock.calls[1][1]?.body).toBe(selected);
  });

  it('shows backpressure reasons and allows retry without a false success message', async () => {
    const submit = vi.fn(async () => { throw new ApiError(429, 'Queue is full; retry after a queued job completes.'); });
    render(<RequestForm label="Train" success="Training accepted." submit={submit}>
      <input aria-label="Run path" name="output" defaultValue="runs/test" />
    </RequestForm>);
    fireEvent.submit(screen.getByLabelText<HTMLInputElement>('Run path').form!);
    await screen.findByText('Queue is full; retry after a queued job completes.');
    expect(screen.queryByText('Training accepted.')).toBeNull();
    await waitFor(() => expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Train' }).disabled).toBe(false));
  });
});
