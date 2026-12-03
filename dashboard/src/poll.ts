import { useEffect, useState } from 'react';
import { errorMessage } from './api';

export function usePolling<T>(load: (signal: AbortSignal) => Promise<T>, interval?: number, refreshWhen?: unknown) {
  const [value, setValue] = useState<T>();
  const [error, setError] = useState('');
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = async () => {
      try {
        const next = await load(controller.signal);
        if (!controller.signal.aborted) {
          setValue(next);
          setError('');
        }
      } catch (error) {
        if (!controller.signal.aborted) setError(errorMessage(error));
      } finally {
        if (!controller.signal.aborted && interval !== undefined) timer = setTimeout(poll, interval);
      }
    };
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [interval, load, revision, refreshWhen]);

  return { value, error, refresh: () => setRevision((value) => value + 1) };
}
