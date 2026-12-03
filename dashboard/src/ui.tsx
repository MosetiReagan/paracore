import { useRef, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import { AlertCircle, Check, File, Folder, LoaderCircle } from 'lucide-react';
import { bytes, errorMessage } from './api';
import type { Artifact, JobState, Json } from './api';

export function Notice({ children, error = false }: { children?: ReactNode; error?: boolean }) {
  if (!children) return null;
  const Icon = error ? AlertCircle : Check;
  return <p className={`notice ${error ? 'error' : ''}`} role={error ? 'alert' : 'status'}><Icon size={16} />{children}</p>;
}

export function Panel({ title, children, actions }: { title: string; children: ReactNode; actions?: ReactNode }) {
  return <section className="panel">
    <div className="panel-header"><h2>{title}</h2>{actions}</div>
    <div className="panel-content">{children}</div>
  </section>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>;
}

export function Status({ value }: { value: JobState }) {
  return <span className={`status status-${value}`}>{value}</span>;
}

export function Values({ children }: { children: ReactNode }) {
  return <dl className="values">{children}</dl>;
}

export function Entry({ name, children }: { name: string; children: ReactNode }) {
  return <div><dt>{name}</dt><dd>{children ?? 'Unavailable'}</dd></div>;
}

export function JsonValue({ value }: { value: Json }) {
  return <pre className="json">{JSON.stringify(value, null, 2)}</pre>;
}

export function ArtifactList({ artifacts, empty, action }: {
  artifacts: Artifact[];
  empty: string;
  action?: (artifact: Artifact) => ReactNode;
}) {
  if (!artifacts.length) return <Empty>{empty}</Empty>;
  return <div className="table-scroll"><table>
    <thead><tr><th scope="col">Path</th><th scope="col">Type</th><th scope="col">Size</th>{action && <th scope="col">Download</th>}</tr></thead>
    <tbody>{artifacts.map((artifact) => {
      const Icon = artifact.kind === 'file' ? File : Folder;
      return <tr key={artifact.path}>
        <td><span className="path"><Icon size={15} /><code>{artifact.path}</code></span></td>
        <td>{artifact.kind}</td>
        <td>{artifact.bytes == null ? '—' : bytes(artifact.bytes)}</td>
        {action && <td>{action(artifact)}</td>}
      </tr>;
    })}</tbody>
  </table></div>;
}

export function RequestForm({
  children,
  label,
  submit,
  success,
  pendingLabel,
  disabled = false,
}: {
  children: ReactNode;
  label: string;
  submit: (data: FormData) => Promise<void>;
  success?: string;
  pendingLabel?: string;
  disabled?: boolean;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [done, setDone] = useState(false);
  const inFlight = useRef(false);
  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (inFlight.current || disabled) return;
    inFlight.current = true;
    setBusy(true);
    setError('');
    setDone(false);
    try {
      await submit(new FormData(event.currentTarget));
      setDone(true);
    } catch (error) {
      setError(errorMessage(error));
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  };
  return <form onSubmit={handleSubmit} aria-busy={busy} onChange={() => {
    setDone(false);
    setError('');
  }}>
    <fieldset disabled={busy || disabled} className="form-fields">{children}</fieldset>
    <div className="form-actions">
      <button type="submit" className="button primary" disabled={busy || disabled}>
        {busy && <LoaderCircle className="spin" size={15} />}{busy && pendingLabel ? pendingLabel : label}
      </button>
    </div>
    <Notice error>{error}</Notice>
    <Notice>{done && success}</Notice>
  </form>;
}
