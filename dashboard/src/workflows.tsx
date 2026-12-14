import { useCallback, useId, useState } from 'react';
import type { ReactNode } from 'react';
import { bytes, date, errorMessage, isActive, number, operationNames } from './api';
import type { Api, Artifact, Deployment as DeploymentRecord, Generation, Job, JsonObject, Operation, Project, Settings } from './api';
import { ArtifactList, Empty, Entry, JsonValue, Notice, Panel, RequestForm, Status, Values } from './ui';
import { usePolling } from './poll';
import { EvaluationComparison } from './evaluation';

export interface WorkflowProps {
  api: Api;
  project: Project;
  artifacts: Artifact[];
  jobs: Job[];
  maxThreads: number;
  settings?: Settings;
  onSubmitJob: (job: Job) => void;
  onOpenJob: (job: Job) => void;
  onArtifacts: () => void;
}

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return <label className="field"><span>{label}</span>{children}{hint && <small>{hint}</small>}</label>;
}

function Text({ name, label, initial, optional = false, hint }: {
  name: string;
  label: string;
  initial?: string;
  optional?: boolean;
  hint?: string;
}) {
  return <Field label={label} hint={hint}>
    <input name={name} defaultValue={initial} required={!optional} autoComplete="off" />
  </Field>;
}

function Numeric({ name, label, initial, min = 1, max, step = 1, optional = false }: {
  name: string;
  label: string;
  initial?: number;
  min?: number;
  max?: number;
  step?: number | 'any';
  optional?: boolean;
}) {
  return <Field label={label}>
    <input name={name} type="number" defaultValue={initial} min={min} max={max} step={step} required={!optional} />
  </Field>;
}

function ArtifactField({ name, label, choices, optional = false }: {
  name: string;
  label: string;
  choices: Artifact[];
  optional?: boolean;
}) {
  const list = useId();
  return <Field label={label}>
    <input name={name} required={!optional} list={list} placeholder="Project-relative path" autoComplete="off" />
    <datalist id={list}>{choices.map(({ path }) => <option key={path} value={path} />)}</datalist>
  </Field>;
}

const path = (data: FormData, name: string) => String(data.get(name) ?? '').trim();
const numeric = (data: FormData, name: string) => Number(data.get(name));
const has = (data: FormData, name: string) => path(data, name).length > 0;

function OperationForm({ props, operation, describe, children, submitLabel, initialThreads = 1 }: {
  props: WorkflowProps;
  operation: Operation;
  describe: (form: FormData) => JsonObject;
  children: ReactNode;
  submitLabel?: string;
  initialThreads?: number;
}) {
  return <RequestForm label={submitLabel ?? operationNames[operation]} submit={async (data) => {
    const job = await props.api.submit(props.project.id, {
      operation,
      threads: numeric(data, 'threads'),
      spec: describe(data),
    });
    props.onSubmitJob(job);
  }}>
    <div className="field-grid">
      {children}
      <Numeric name="threads" label="CPU threads" initial={Math.min(initialThreads, props.maxThreads)} max={props.maxThreads} />
    </div>
  </RequestForm>;
}

const inFolder = (artifacts: Artifact[], folder: string) => artifacts.filter((item) => item.path.startsWith(`${folder}/`));

function directories(artifacts: Artifact[], markers: string[]) {
  const files = new Set(artifacts.filter((item) => item.kind === 'file').map((item) => item.path));
  return artifacts.filter((item) => item.kind === 'directory' && markers.some((marker) => files.has(`${item.path}/${marker}`)));
}

const datasetOptions = (items: Artifact[]) => directories(items, ['train.parquet', 'validation.parquet']);
function modelOptions(items: Artifact[], includeQuantized = false) {
  return directories(items, includeQuantized ? ['artifact.json', 'quantization.json'] : ['artifact.json']);
}
function pretrainedModelOptions(items: Artifact[]) {
  const files = new Set(items.filter((item) => item.kind === 'file').map((item) => item.path));
  return items.filter(({ kind, path }) => kind === 'directory'
    && !files.has(path + '/artifact.json') && !files.has(path + '/quantization.json')
    && files.has(path + '/config.json') && files.has(path + '/tokenizer.json')
    && (files.has(path + '/model.safetensors') || files.has(path + '/model.safetensors.index.json')));
}
function inferenceOptions(items: Artifact[]) {
  return [...modelOptions(items, true), ...pretrainedModelOptions(items)];
}
const qloraOptions = (items: Artifact[]) => directories(items, ['qlora.json']);

function object(value: Job['result'] | undefined): JsonObject | undefined {
  if (value !== null && typeof value === 'object' && !Array.isArray(value)) return value;
}

export function Datasets(props: WorkflowProps) {
  const { api, project, artifacts, settings, onArtifacts } = props;
  const sources = inFolder(artifacts, 'sources').filter((item) => item.kind === 'file');
  const datasets = datasetOptions(artifacts);
  const tokenizers = artifacts.filter((item) => item.kind === 'file' && item.path.endsWith('/tokenizer.json'));
  const [pretrained, setPretrained] = useState(false);
  return <div className="stack">
    <div className="cols">
      <Panel title="Upload source">
        <RequestForm label="Upload file" pendingLabel="Uploading source…" success="Source uploaded." submit={async (data) => {
          const file = data.get('file');
          if (!(file instanceof File) || !file.size) throw new Error('Choose a nonempty source file.');
          if (settings && file.size > settings.max_upload_bytes) {
            throw new Error(`The file exceeds the upload limit of ${bytes(settings.max_upload_bytes)}.`);
          }
          try {
            await api.upload(project.id, file);
          } finally {
            onArtifacts();
          }
        }}>
          <Field label="Source file" hint={settings ? `JSONL, CSV, TXT, or Parquet. Up to ${bytes(settings.max_upload_bytes)}.` : 'JSONL, CSV, TXT, or Parquet.'}>
            <input name="file" type="file" required accept=".jsonl,.csv,.txt,.parquet" />
          </Field>
          <p className="muted">If the upload is interrupted, retry with the same selected file to confirm it.</p>
        </RequestForm>
      </Panel>
      <Panel title="Verify dataset">
        <OperationForm props={props} operation="verify_dataset" describe={(data) => ({ dataset: path(data, 'dataset') })}>
          <ArtifactField label="Dataset" name="dataset" choices={datasets} />
        </OperationForm>
      </Panel>
    </div>
    <Panel title="Prepare dataset">
      <OperationForm props={props} operation="prepare_dataset" describe={(data) => {
        const selected = data.getAll('sources').map(String);
        if (!selected.length) throw new Error('Select at least one uploaded source.');
        if (pretrained && !has(data, 'pretrained')) throw new Error('Enter the pretrained model directory.');
        return {
          sources: selected,
          output: path(data, 'output'),
          ...(pretrained ? { pretrained: path(data, 'pretrained') } : { vocab_size: numeric(data, 'vocab_size') }),
          block_size: numeric(data, 'block_size'),
          validation_fraction: numeric(data, 'validation_fraction'),
          seed: numeric(data, 'seed'),
          text_column: path(data, 'text_column'),
          min_chars: numeric(data, 'min_chars'),
          ...(has(data, 'tokenizer') ? { tokenizer: path(data, 'tokenizer') } : {}),
        };
      }}>
        <div className="wide">
          <fieldset className="source-list"><legend>Uploaded sources</legend>
            {sources.length ? sources.map((source) => <label className="check" key={source.path}>
              <input type="checkbox" name="sources" value={source.path} /><code>{source.path}</code>
            </label>) : <p className="muted">Upload a source file to add it here.</p>}
          </fieldset>
        </div>
        <Text name="output" label="Output path" initial="datasets/prepared" />
        <Text name="text_column" label="Text column" initial="text" />
        <label className="check wide">
          <input type="checkbox" checked={pretrained} onChange={(event) => setPretrained(event.target.checked)} />
          Use a pretrained Qwen tokenizer for QLoRA
        </label>
        {pretrained ? <>
          <p className="muted wide">Choose a dense Qwen2, Qwen2.5, Qwen3 or Qwen3.5 checkpoint directory containing config.json, tokenizer.json and Safetensors weights. Qwen3.5 supports text only.</p>
          <ArtifactField name="pretrained" label="Pretrained model directory" choices={pretrainedModelOptions(artifacts)} />
        </> : <>
          <Numeric name="vocab_size" label="Vocabulary target" initial={512} min={16} max={100000} />
          <ArtifactField name="tokenizer" label="Reuse tokenizer (optional)" choices={tokenizers} optional />
        </>}
        <Numeric key={pretrained ? 'qwen' : 'native'} name="block_size" label="Context tokens" initial={pretrained ? 32 : 64} min={2} max={4096} />
        <Numeric name="validation_fraction" label="Validation fraction" initial={0.1} step="any" min={0} max={0.9999999999} />
        <Numeric name="min_chars" label="Minimum characters" initial={1} />
        <Numeric name="seed" label="Random seed" initial={42} min={0} />
      </OperationForm>
    </Panel>
    <Panel title="Prepared datasets"><ArtifactList artifacts={datasets} empty="Prepared dataset directories will appear here." /></Panel>
  </div>;
}

function ModelConfig({ defaults, showVocab }: { defaults?: JsonObject; showVocab: boolean }) {
  return <>
    {showVocab && <Numeric name="vocab_size" label="Vocabulary size" initial={Number(defaults?.vocab_size ?? 512)} min={4} />}
    {showVocab && <Numeric name="block_size" label="Context tokens" initial={Number(defaults?.block_size ?? 64)} min={2} />}
    <Numeric name="d_model" label="Embedding width" initial={64} min={4} max={32768} />
    <Numeric name="n_heads" label="Attention heads" initial={4} max={1024} />
    <Numeric name="n_layers" label="Transformer layers" initial={2} max={1024} />
    <Numeric name="d_ff" label="Feed-forward width" initial={128} min={4} max={131072} />
    <Numeric name="dropout" label="Dropout" initial={0} step="any" min={0} max={0.95} />
  </>;
}

function modelConfig(data: FormData): JsonObject {
  const d_model = numeric(data, 'd_model');
  const n_heads = numeric(data, 'n_heads');
  if (d_model % n_heads !== 0) throw new Error('Embedding width must be divisible by the number of attention heads.');
  return {
    ...(has(data, 'vocab_size') ? { vocab_size: numeric(data, 'vocab_size'), block_size: numeric(data, 'block_size') } : {}),
    d_model,
    n_heads,
    n_layers: numeric(data, 'n_layers'),
    d_ff: numeric(data, 'd_ff'),
    dropout: numeric(data, 'dropout'),
  };
}

function datasetConfigs(jobs: Job[]) {
  const choices = new Map<string, JsonObject>();
  for (const job of jobs) {
    if (job.operation !== 'prepare_dataset' && job.operation !== 'verify_dataset') continue;
    const dataset = job.spec.dataset ?? job.spec.output;
    const manifest = object(object(job.result)?.manifest);
    if (typeof dataset === 'string' && manifest && !manifest.pretrained && !choices.has(dataset)) choices.set(dataset, manifest);
  }
  return choices;
}

export function Models(props: WorkflowProps) {
  const models = inferenceOptions(props.artifacts);
  const adapters = directories(props.artifacts, ['adapter.json']);
  const qlora = qloraOptions(props.artifacts);
  const [preset, setPreset] = useState('');
  const presets = datasetConfigs(props.jobs);
  return <div className="stack">
    <div className="cols">
      <Panel title="Model factory">
        <OperationForm props={props} operation="create_model" describe={(data) => ({
          output: path(data, 'output'), seed: numeric(data, 'seed'), config: modelConfig(data),
        })}>
          <Text name="output" label="Output path" initial="models/base" />
          <Numeric name="seed" label="Random seed" initial={42} min={0} />
          {!!presets.size && <Field label="Initialize dimensions from dataset">
            <select value={preset} onChange={(event) => setPreset(event.target.value)}>
              <option value="">Set dimensions manually</option>
              {[...presets.keys()].map((path) => <option key={path} value={path}>{path}</option>)}
            </select>
          </Field>}
          <ModelConfig key={preset} defaults={presets.get(preset)} showVocab />
        </OperationForm>
      </Panel>
      <Panel title="Merge LoRA adapter">
        <OperationForm props={props} operation="merge_adapter" describe={(data) => ({
          model: path(data, 'model'), adapter: path(data, 'adapter'), output: path(data, 'output'),
        })}>
          <ArtifactField label="Base model" name="model" choices={modelOptions(props.artifacts)} />
          <ArtifactField label="Adapter" name="adapter" choices={adapters} />
          <Text name="output" label="Output path" initial="models/merged" />
        </OperationForm>
      </Panel>
    </div>
    <Panel title="Model registry"><ArtifactList artifacts={models} empty="Created and trained models will appear here." /></Panel>
    <Panel title="LoRA adapters"><ArtifactList artifacts={adapters} empty="LoRA training output will appear here." /></Panel>
    {qlora.length > 0 && <Panel title="QLoRA adapters">
      <p className="muted">Choose the original Qwen model and its adapter together for evaluation or local inference. QLoRA adapters stay separate from the base model.</p>
      <ArtifactList artifacts={qlora} empty="" />
    </Panel>}
  </div>;
}

export function Training(props: WorkflowProps) {
  const [mode, setMode] = useState('scratch');
  const [scratchConfig, setScratchConfig] = useState(false);
  const qlora = mode === 'qlora';
  const trainsAdapter = qlora || mode === 'lora';
  const defaultOutput = trainsAdapter ? 'runs/' + mode : 'runs/training';
  const baseModels = qlora ? pretrainedModelOptions(props.artifacts) : modelOptions(props.artifacts);
  return <Panel title="Training configuration">
    <OperationForm props={props} operation="train" initialThreads={2} describe={(data) => ({
      dataset: path(data, 'dataset'),
      output: path(data, 'output'),
      ...(mode === 'scratch' && scratchConfig ? { config: modelConfig(data) } : {}),
      ...(mode !== 'scratch' ? { model: path(data, 'model') } : {}),
      mode,
      steps: numeric(data, 'steps'),
      batch_size: numeric(data, 'batch_size'),
      grad_accum: numeric(data, 'grad_accum'),
      learning_rate: numeric(data, 'learning_rate'),
      warmup_steps: numeric(data, 'warmup_steps'),
      weight_decay: numeric(data, 'weight_decay'),
      seed: numeric(data, 'seed'),
      checkpoint_every: numeric(data, 'checkpoint_every'),
      keep_checkpoints: numeric(data, 'keep_checkpoints'),
      activation_checkpointing: data.has('activation_checkpointing'),
      ...(trainsAdapter ? { lora_rank: numeric(data, 'lora_rank'), lora_alpha: numeric(data, 'lora_alpha') } : {}),
    })}>
      <Field label="Training mode">
        <select name="mode" value={mode} onChange={(event) => setMode(event.target.value)}>
          <option value="scratch">From scratch</option>
          <option value="continued">Continued pretraining</option>
          <option value="full">Full fine-tuning</option>
          <option value="lora">LoRA fine-tuning</option>
          <option value="qlora">QLoRA fine-tuning (4-bit pretrained model)</option>
        </select>
      </Field>
      <ArtifactField label="Training dataset" name="dataset" choices={datasetOptions(props.artifacts)} />
      {mode !== 'scratch' && <ArtifactField key={qlora ? 'qwen' : 'native'} label={qlora ? 'Pretrained model directory' : 'Base model'} name="model" choices={baseModels} />}
      <Text key={defaultOutput} name="output" label="Run output path" initial={defaultOutput} />
      <Numeric name="steps" label="Optimizer steps" initial={100} />
      <Numeric key={qlora ? 'small' : 'standard'} name="batch_size" label="Microbatch size" initial={qlora ? 1 : 2} />
      <Numeric name="grad_accum" label="Accumulation steps" initial={1} />
      <Numeric name="learning_rate" label="Learning rate" initial={0.001} min={0.00000001} step="any" />
      <Numeric name="warmup_steps" label="Warmup steps" initial={0} min={0} />
      <Numeric name="weight_decay" label="Weight decay" initial={0.01} min={0} step="any" />
      <Numeric name="seed" label="Random seed" initial={42} min={0} />
      <Numeric name="checkpoint_every" label="Checkpoint interval" initial={10} />
      <Numeric name="keep_checkpoints" label="Checkpoints to keep" initial={3} />
      {trainsAdapter && <>
        <Numeric name="lora_rank" label="LoRA rank" initial={4} />
        <Numeric name="lora_alpha" label="LoRA alpha" initial={8} step="any" />
      </>}
      <label className="check wide" key={qlora ? 'checkpoint' : 'default'}><input type="checkbox" name="activation_checkpointing" defaultChecked={qlora} />Use activation checkpointing</label>
      {qlora && <p className="muted wide">Use the same Qwen directory you chose in Datasets. Paracore freezes the 4-bit weights and trains an adapter on this host. Keep both for evaluation and local inference.</p>}
      {mode === 'scratch' && <label className="check wide"><input type="checkbox" checked={scratchConfig} onChange={(event) => setScratchConfig(event.target.checked)} />Customize architecture</label>}
      {mode === 'scratch' && scratchConfig && <ModelConfig showVocab={false} />}
    </OperationForm>
  </Panel>;
}

function Reports({ jobs, operation, onOpenJob }: Pick<WorkflowProps, 'jobs' | 'onOpenJob'> & { operation: Operation }) {
  const completed = jobs.filter((job) => job.operation === operation && job.result != null);
  return completed.length ? <div className="report-list">{completed.map((job) => <article className="report" key={job.id}>
    <header>
      <button className="text-button" onClick={() => onOpenJob(job)}>{typeof job.spec.model === 'string' ? job.spec.model : operationNames[operation]}</button>
      <time dateTime={job.updated_at}>{date(job.updated_at)}</time>
    </header>
    {typeof job.spec.adapter === 'string' && <p className="muted">QLoRA adapter <code>{job.spec.adapter}</code></p>}
    <ResultMetrics job={job} />
  </article>)}</div> : <Empty>{jobs.some((job) => job.operation === operation && isActive(job)) ? 'An operation is in progress.' : 'Completed results will appear here.'}</Empty>;
}

function ResultMetrics({ job }: { job: Job }) {
  const result = object(job.result);
  if (!result) return <JsonValue value={job.result} />;
  const metrics = job.operation === 'evaluate'
    ? { loss: 'Validation loss', perplexity: 'Perplexity', tokens: 'Evaluated tokens', tokens_per_second: 'Tokens per second', peak_rss_bytes: 'Peak memory' }
    : { tokens: 'Generated tokens', tokens_per_second: 'Tokens per second', peak_rss_bytes: 'Peak memory' };
  return <>
    {typeof result.text === 'string' && <p className="generated-text">{result.text || 'The generated sequence did not contain displayable text.'}</p>}
    <Values>{Object.entries(metrics).map(([key, label]) => {
      const value = result[key];
      return typeof value === 'number' ? <Entry name={label} key={key}>
        {key === 'peak_rss_bytes' ? bytes(value) : number.format(value)}
      </Entry> : null;
    })}</Values>
    {job.operation === 'evaluate' && <EvaluationComparison job={job} />}
    <details className="diagnostics"><summary>Raw result</summary><JsonValue value={job.result} /></details>
  </>;
}

export function Evaluation(props: WorkflowProps) {
  const models = inferenceOptions(props.artifacts);
  return <div className="stack">
    <Panel title="Evaluate on the validation split">
      <OperationForm props={props} operation="evaluate" describe={(data) => ({
        model: path(data, 'model'), dataset: path(data, 'dataset'), batch_size: numeric(data, 'batch_size'),
        ...(has(data, 'adapter') ? { adapter: path(data, 'adapter') } : {}),
        ...(has(data, 'max_batches') ? { max_batches: numeric(data, 'max_batches') } : {}),
        ...(has(data, 'baseline') ? {
          baseline: path(data, 'baseline'), max_loss_increase: numeric(data, 'max_loss_increase'),
        } : {}),
      })}>
        <ArtifactField label="Model" name="model" choices={models} />
        <ArtifactField label="QLoRA adapter (optional)" name="adapter" choices={qloraOptions(props.artifacts)} optional />
        <ArtifactField label="Dataset" name="dataset" choices={datasetOptions(props.artifacts)} />
        <Numeric name="batch_size" label="Batch size" initial={2} />
        <Numeric name="max_batches" label="Maximum batches (optional)" optional />
        <ArtifactField label="Baseline model (optional)" name="baseline" choices={models} optional />
        <Numeric name="max_loss_increase" label="Maximum loss increase" initial={0} min={0} step="any" />
        <p className="muted wide">Choose a baseline to check the allowed increase in mean validation loss. To measure the adapter’s effect, use the same Qwen directory for the model and baseline. Only the candidate uses the adapter.</p>
      </OperationForm>
    </Panel>
    <Panel title="Evaluation results"><Reports operation="evaluate" jobs={props.jobs} onOpenJob={props.onOpenJob} /></Panel>
  </div>;
}

function DeploymentTargets({ props, targets, refresh, models, datasets }: {
  props: WorkflowProps;
  targets: DeploymentRecord[];
  refresh: () => void;
  models: Artifact[];
  datasets: Artifact[];
}) {
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  async function toggle(target: DeploymentRecord) {
    setBusy(target.id);
    setError('');
    try {
      await props.api.setDeployment(target.id, !target.enabled);
      refresh();
    } catch (error) {
      setError(errorMessage(error));
    } finally {
      setBusy('');
    }
  }

  return <div className="cols">
    <Panel title="Register a local deployment">
      <RequestForm label="Register deployment" success="Deployment registered." submit={async (data) => {
        const name = path(data, 'name');
        if (!name) throw new Error('Enter a deployment name.');
        await props.api.createDeployment(props.project.id, {
          name,
          model: path(data, 'model'),
          ...(has(data, 'dataset') ? { dataset: path(data, 'dataset') } : {}),
        });
        refresh();
      }}>
        <div className="field-grid">
          <Text name="name" label="Deployment name" />
          <ArtifactField label="Deployment model" name="model" choices={models} />
          <ArtifactField label="Deployment tokenizer dataset (optional)" name="dataset" choices={datasets} optional />
        </div>
      </RequestForm>
    </Panel>
    <Panel title="Local deployments">
      {targets.length ? <ul className="summary-list">{targets.map((target) => <li key={target.id}>
        <div>
          <strong>{target.name}</strong>
          <p className="muted"><code>{target.model}</code></p>
          <span className="project-active">{target.enabled ? 'Enabled' : 'Disabled'}</span>
        </div>
        <button type="button" className="button compact" disabled={!!busy} aria-label={`${target.enabled ? 'Disable' : 'Enable'} ${target.name}`} onClick={() => void toggle(target)}>
          {target.enabled ? 'Disable' : 'Enable'}
        </button>
      </li>)}</ul> : <Empty>Registered targets will appear here.</Empty>}
      <Notice error>{error}</Notice>
    </Panel>
  </div>;
}

const browserDownloadLimit = 32 * 1024 * 1024;

function ExportFiles({ props }: { props: WorkflowProps }) {
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const paths = new Set(props.jobs.flatMap((job) => {
    if (job.operation !== 'export_model') return [];
    const path = object(job.result)?.artifact;
    return typeof path === 'string' ? [path] : [];
  }));
  const files = props.artifacts.filter((item) => item.kind === 'file' &&
    (item.path.startsWith('exports/') || [...paths].some((path) => item.path.startsWith(`${path}/`))));
  async function download(artifact: Artifact) {
    setBusy(artifact.path);
    setError('');
    try {
      const blob = await props.api.downloadArtifact(props.project.id, artifact.path, browserDownloadLimit);
      const href = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = href;
      anchor.download = artifact.path.split('/').at(-1) ?? 'artifact';
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(href), 1000);
    } catch (error) {
      setError(errorMessage(error));
    } finally {
      setBusy('');
    }
  }

  return <Panel title="Exported files">
    {files.some(({ path }) => path.endsWith('/model.gguf')) && <p className="muted">
      For GGUF CPU inference, download both <code>model.gguf</code> and <code>model.runtime.json</code> into the same directory.
      Start the supported CPU runner with <code>python -m local_ai_worker.gguf_runtime --model model.gguf --server /path/to/llama-server</code>.
    </p>}
    <ArtifactList artifacts={files} empty="Exported model artifacts will appear here." action={(artifact) =>
      artifact.bytes !== null && artifact.bytes <= browserDownloadLimit
        ? <button type="button" className="button compact" disabled={!!busy} aria-label={`Download ${artifact.path}`} onClick={() => void download(artifact)}>
          {busy === artifact.path ? 'Downloading' : 'Download'}
        </button>
        : <span className="muted">Use the API</span>
    } />
    {!!files.length && <p className="muted download-hint">Browser downloads support files up to 32 MiB. Larger files are available from the authenticated artifact API or the project workspace.</p>}
    <Notice error>{error}</Notice>
  </Panel>;
}

export function Deployment(props: WorkflowProps) {
  const [format, setFormat] = useState('safetensors');
  const [targetId, setTargetId] = useState('');
  const { api, project, onSubmitJob } = props;
  const load = useCallback((signal: AbortSignal) => api.deployments(project.id, signal), [api, project.id]);
  const deployments = usePolling(load, 4500);
  const targets = deployments.value ?? [];
  const models = modelOptions(props.artifacts);
  const inferenceModels = inferenceOptions(props.artifacts);
  const datasets = datasetOptions(props.artifacts);
  return <div className="stack">
    <Notice error>{deployments.error}</Notice>
    <DeploymentTargets props={props} targets={targets} refresh={deployments.refresh} models={modelOptions(props.artifacts, true)} datasets={datasets} />
    <div className="cols">
      <Panel title="Export artifacts">
        <OperationForm props={props} operation="export_model" describe={(data) => ({
          model: path(data, 'model'), output: path(data, 'output'), format,
          ...(has(data, 'dataset') ? { dataset: path(data, 'dataset') } : {}),
        })}>
          <ArtifactField label="Model" name="model" choices={models} />
          <Field label="Output format" hint={format === 'gguf' ? 'GGUF requires a full byte tokenizer. Prepare the training dataset with a vocabulary target of at least 260.' : undefined}>
            <select value={format} onChange={(event) => setFormat(event.target.value)}>
              <option value="safetensors">Safetensors</option>
              <option value="int8">INT8</option>
              <option value="gguf">GGUF</option>
            </select>
          </Field>
          <Text name="output" label="Export path" initial="exports/model" />
          <ArtifactField label="Tokenizer dataset (optional)" name="dataset" choices={datasets} optional />
        </OperationForm>
      </Panel>
      <Panel title="Local inference">
        <RequestForm label="Generate text" submit={async (data) => {
          const generation: Generation = {
            prompt: String(data.get('prompt') ?? ''),
            max_new_tokens: numeric(data, 'max_new_tokens'),
            seed: numeric(data, 'seed'),
            temperature: numeric(data, 'temperature'),
            threads: numeric(data, 'threads'),
          };
          if (targetId) {
            if (!targets.some((target) => target.id === targetId && target.enabled)) {
              throw new Error('Enable the selected deployment or choose another target.');
            }
            onSubmitJob(await api.generate(targetId, generation));
            return;
          }
          const { threads, ...spec } = generation;
          onSubmitJob(await api.submit(project.id, {
            operation: 'infer', threads,
            spec: {
              ...spec,
              model: path(data, 'model'),
              ...(has(data, 'dataset') ? { dataset: path(data, 'dataset') } : {}),
              ...(has(data, 'adapter') ? { adapter: path(data, 'adapter') } : {}),
            },
          }));
        }}>
          <div className="field-grid">
            {!!targets.length && <div className="wide"><Field label="Inference target">
              <select value={targetId} onChange={(event) => setTargetId(event.target.value)}>
                <option value="">Choose a model directly</option>
                {targets.map((target) => <option value={target.id} disabled={!target.enabled} key={target.id}>
                  {target.name}{target.enabled ? '' : ' (disabled)'}
                </option>)}
              </select>
            </Field></div>}
            {!targetId && <>
              <ArtifactField label="Model" name="model" choices={inferenceModels} />
              <ArtifactField label="Tokenizer dataset (optional)" name="dataset" choices={datasets} optional />
              <ArtifactField label="QLoRA adapter (optional)" name="adapter" choices={qloraOptions(props.artifacts)} optional />
            </>}
            <div className="wide"><Field label="Prompt"><textarea name="prompt" required rows={4} maxLength={16384} /></Field></div>
            <Numeric name="max_new_tokens" label="New tokens" initial={32} max={2048} />
            <Numeric name="temperature" label="Sampling temperature" initial={0} min={0} max={10} step="any" />
            <Numeric name="seed" label="Random seed" initial={42} min={0} />
            <Numeric name="threads" label="CPU threads" initial={1} max={props.maxThreads} />
          </div>
        </RequestForm>
      </Panel>
    </div>
    <Panel title="Generated text"><Reports operation="infer" jobs={props.jobs} onOpenJob={props.onOpenJob} /></Panel>
    <ExportFiles props={props} />
  </div>;
}

export function Checkpoints({ artifacts, jobs, onOpenJob }: WorkflowProps) {
  const checkpoints = artifacts.filter(({ path, kind }) => kind === 'directory' && /\/checkpoints\/[^/]+$/.test(path));
  const recoverable = jobs.filter((job) => {
    const output = job.spec.output;
    return job.operation === 'train' && ['canceled', 'interrupted', 'failed'].includes(job.state) &&
      typeof output === 'string' && checkpoints.some(({ path }) => path.startsWith(`${output}/checkpoints/`));
  });
  return <div className="stack">
    <Panel title="Saved checkpoints"><ArtifactList artifacts={checkpoints} empty="Training checkpoints will appear here." /></Panel>
    <Panel title="Recoverable training runs">
      {recoverable.length ? <ul className="summary-list">{recoverable.map((job) => <li key={job.id}>
        <button className="text-button" onClick={() => onOpenJob(job)}>{String(job.spec.output)}</button>
        <Status value={job.state} />
      </li>)}</ul> : <Empty>Recoverable runs will appear here when a training job stops with a saved checkpoint.</Empty>}
    </Panel>
  </div>;
}
