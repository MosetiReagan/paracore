import { useCallback, useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import {
  Activity, ArrowUpRight, Box, ChartNoAxesCombined, ChevronDown, Cpu, Database,
  FolderKanban, HardDrive, LayoutDashboard, LogOut, Menu, Play, Save, Settings2, UploadCloud, X,
} from 'lucide-react';
import { Api, bytes, date, isActive, number } from './api';
import type { Hardware, Job, Project, Settings } from './api';
import { usePolling } from './poll';
import { PipelinePanel } from './pipeline';
import { JobDetails, RunTable } from './runs';
import { Checkpoints, Datasets, Deployment, Evaluation, Models, Training } from './workflows';
import { Empty, Entry, Notice, Panel, RequestForm, Values } from './ui';
import { compareTimestamps } from './timestamps';

const sections = [
  { view: 'overview', title: 'Overview', icon: LayoutDashboard },
  { view: 'projects', title: 'Projects', icon: FolderKanban },
  { view: 'datasets', title: 'Datasets', icon: Database },
  { view: 'models', title: 'Models', icon: Box },
  { view: 'training', title: 'Training', icon: Play },
  { view: 'runs', title: 'Experiments', icon: Activity },
  { view: 'checkpoints', title: 'Checkpoints', icon: Save },
  { view: 'evaluation', title: 'Evaluation', icon: ChartNoAxesCombined },
  { view: 'deployment', title: 'Export & deploy', icon: UploadCloud },
  { view: 'hardware', title: 'Hardware', icon: Cpu },
  { view: 'settings', title: 'Settings', icon: Settings2 },
] as const;

type View = typeof sections[number]['view'];

function Brand() {
  return <div className="brand">
    <div className="brand-icon"><Cpu size={21} strokeWidth={1.6} /></div>
    <div><strong>Paracore</strong><span>Workbench</span></div>
  </div>;
}

function Login({ onConnect }: { onConnect: (api: Api, projects: Project[]) => void }) {
  return <main className="auth">
    <div className="auth-card">
      <Brand />
      <h1>Connect to Paracore</h1>
      <p>Enter the API access token configured on this host.</p>
      <RequestForm label="Connect to API" submit={async (data) => {
        const token = String(data.get('token') ?? '').trim();
        if (!token) throw new Error('Enter an access token.');
        const api = new Api(token);
        const projects = await api.projects();
        onConnect(api, projects);
      }}>
        <label className="field"><span>API access token</span><input type="password" name="token" required autoComplete="off" spellCheck={false} /></label>
      </RequestForm>
    </div>
  </main>;
}

function InfoCard({ icon, label, value, detail }: {
  icon: ReactNode;
  label: string;
  value: ReactNode;
  detail?: ReactNode;
}) {
  return <article className="info-card">
    <div className="info-label"><span className="info-icon">{icon}</span>{label}</div>
    <p className="info-value">{value ?? '—'}</p>
    {detail && <p className="info-detail">{detail}</p>}
  </article>;
}

function HostCards({ hardware, active }: { hardware?: Hardware; active?: number }) {
  return <div className="info-grid">
    <InfoCard icon={<Cpu size={18} />} label="CPU threads" value={hardware?.effective_threads} detail={hardware && `${hardware.logical_cpus} logical · ${hardware.architecture}`} />
    <InfoCard icon={<HardDrive size={18} />} label="Available memory" value={hardware && bytes(hardware.memory_available_bytes)} detail={hardware && `of ${bytes(hardware.memory_total_bytes)} host RAM`} />
    <InfoCard icon={<Activity size={18} />} label="Active jobs" value={active} detail={active !== undefined ? 'Current project' : 'Select a project to view jobs'} />
  </div>;
}

function HardwareView({ hardware }: { hardware?: Hardware }) {
  if (!hardware) return <Panel title="Host resources"><Empty>Waiting for the host profile.</Empty></Panel>;
  return <div className="stack">
    <div className="cols">
      <Panel title="Processor">
        <Values>
          <Entry name="Model">{hardware.model_name}</Entry>
          <Entry name="Architecture">{hardware.architecture}</Entry>
          <Entry name="Physical cores">{hardware.physical_cores}</Entry>
          <Entry name="Logical CPUs">{hardware.logical_cpus}</Entry>
          <Entry name="Affinity threads">{hardware.affinity_threads}</Entry>
          <Entry name="Effective threads">{hardware.effective_threads}</Entry>
          <Entry name="CPU quota">{hardware.cpu_quota ?? 'Unlimited or unavailable'}</Entry>
          <Entry name="Load average">{hardware.load_average?.map((load) => number.format(load)).join(' / ')}</Entry>
        </Values>
      </Panel>
      <Panel title="Memory">
        <Values>
          <Entry name="Host RAM">{bytes(hardware.memory_total_bytes)}</Entry>
          <Entry name="Host available RAM">{bytes(hardware.host_memory_available_bytes)}</Entry>
          <Entry name="Effective available RAM">{bytes(hardware.memory_available_bytes)}</Entry>
          <Entry name="Cgroup limit">{bytes(hardware.cgroup_memory_limit_bytes)}</Entry>
          <Entry name="Cgroup available RAM">{bytes(hardware.cgroup_memory_available_bytes)}</Entry>
          <Entry name="Swap">{bytes(hardware.swap_total_bytes)}</Entry>
          <Entry name="Free swap">{bytes(hardware.swap_free_bytes)}</Entry>
        </Values>
      </Panel>
    </div>
    <div className="cols">
      <Panel title="Instruction sets">
        {hardware.instruction_sets?.length ? <ul className="chips">
          {hardware.instruction_sets.map((instruction) => <li key={instruction}>{instruction}</li>)}
        </ul> : <Empty>Instruction sets were unavailable.</Empty>}
      </Panel>
      <Panel title="NUMA topology">
        {hardware.numa_nodes?.length ? <Values>
          {hardware.numa_nodes.map((node) => <Entry name={`Node ${node.id}`} key={node.id}>
            {node.cpus.length} CPUs · {bytes(node.memory_total_bytes)}
          </Entry>)}
        </Values> : <Empty>NUMA information was unavailable.</Empty>}
      </Panel>
    </div>
  </div>;
}

function SettingsView({ settings, signOut }: { settings?: Settings; signOut: () => void }) {
  return <div className="cols">
    <Panel title="Runtime settings">
      {settings ? <Values>
        <Entry name="Database">{settings.database}</Entry>
        <Entry name="Maximum concurrent jobs">{settings.max_jobs}</Entry>
        <Entry name="Maximum threads per job">{settings.max_threads_per_job}</Entry>
        {settings.max_queued_jobs !== undefined && <Entry name="Maximum queued jobs">{settings.max_queued_jobs}</Entry>}
        {settings.memory_budget_bytes !== undefined && <Entry name="Worker memory budget">{bytes(settings.memory_budget_bytes)}</Entry>}
        {settings.worker_memory_reservation_bytes !== undefined && <Entry name="Memory reserved per worker">{bytes(settings.worker_memory_reservation_bytes)}</Entry>}
        <Entry name="Maximum source upload">{bytes(settings.max_upload_bytes)}</Entry>
        {settings.upload_timeout_seconds !== undefined && <Entry name="Upload timeout">{settings.upload_timeout_seconds} seconds</Entry>}
        <Entry name="Remote access">{settings.remote_access ? 'Enabled' : 'Loopback only'}</Entry>
      </Values> : <Empty>Waiting for runtime settings.</Empty>}
      <p className="muted">Update these settings in the server configuration.</p>
    </Panel>
    <Panel title="API session">
      <p className="muted">The access token is kept in this page’s memory. Reloading closes the session.</p>
      <button type="button" className="button" onClick={signOut}><LogOut size={16} /> Disconnect</button>
    </Panel>
  </div>;
}

function Projects({ api, projects, active, activate, onCreate }: {
  api: Api;
  projects: Project[];
  active?: Project;
  activate: (id: string) => void;
  onCreate: (project: Project) => void;
}) {
  return <div className="cols">
    <Panel title="Create project">
      <RequestForm label="Create project" submit={async (data) => {
        const name = String(data.get('name') ?? '').trim();
        if (!name) throw new Error('Enter a project name.');
        onCreate(await api.createProject(name));
      }}>
        <label className="field"><span>Project name</span><input name="name" required maxLength={100} placeholder="e.g. Research corpus" /></label>
      </RequestForm>
    </Panel>
    <Panel title="Project list">
      {projects.length ? <ul className="summary-list">{projects.map((project) => <li key={project.id}>
        <div><button type="button" className="text-button" onClick={() => activate(project.id)}>{project.name}</button>
          <p className="muted">Created {date(project.created_at)}</p></div>
        {project.id === active?.id ? <span className="project-active">Selected</span> : <ArrowUpRight size={16} aria-hidden="true" />}
      </li>)}</ul> : <Empty>No projects have been created.</Empty>}
    </Panel>
  </div>;
}

function ProjectView({ api, project, view, hardware, settings, navigate, selected, setSelected }: {
  api: Api;
  project: Project;
  view: View;
  hardware?: Hardware;
  settings?: Settings;
  navigate: (view: View) => void;
  selected?: string;
  setSelected: (id: string) => void;
}) {
  // Detail and action responses can be newer than the project-list snapshot.
  const [observedJobs, setObservedJobs] = useState<Record<string, Job>>({});
  const observeJob = useCallback((job: Job) => {
    setObservedJobs((current) => {
      const previous = current[job.id];
      if (previous === job || (previous && compareTimestamps(previous.updated_at, job.updated_at) > 0)) return current;
      return { ...current, [job.id]: job };
    });
  }, []);
  const loadJobs = useCallback(async (signal: AbortSignal) => {
    const next = await api.jobs(project.id, signal);
    if (!signal.aborted) setObservedJobs((current) => {
      const remaining = { ...current };
      let changed = false;
      for (const job of next) {
        if (remaining[job.id] && compareTimestamps(job.updated_at, remaining[job.id].updated_at) >= 0) {
          delete remaining[job.id];
          changed = true;
        }
      }
      return changed ? remaining : current;
    });
    return next;
  }, [api, project.id]);
  const loadArtifacts = useCallback((signal: AbortSignal) => api.artifacts(project.id, signal), [api, project.id]);
  const jobs = usePolling(loadJobs, 2400);
  const artifacts = usePolling(loadArtifacts, 4500);
  const records = new Map((jobs.value ?? []).map((job) => [job.id, job]));
  for (const job of Object.values(observedJobs)) {
    const listed = records.get(job.id);
    if (!listed || compareTimestamps(job.updated_at, listed.updated_at) > 0) records.set(job.id, job);
  }
  const ordered = [...records.values()].sort((a, b) => compareTimestamps(b.updated_at, a.updated_at));
  const selectedJob = ordered.find((job) => job.id === selected) ?? ordered[0];
  const openJob = (job: Job) => {
    setSelected(job.id);
    navigate('runs');
  };
  const submittedJob = (job: Job) => {
    observeJob(job);
    jobs.refresh();
    openJob(job);
  };
  const options = {
    api, project,
    artifacts: artifacts.value ?? [],
    jobs: ordered,
    settings,
    maxThreads: Math.max(1, Math.min(hardware?.effective_threads ?? 1, settings?.max_threads_per_job ?? Infinity)),
    onSubmitJob: submittedJob,
    onOpenJob: openJob,
    onArtifacts: artifacts.refresh,
  };
  const update = () => {
    jobs.refresh();
    artifacts.refresh();
  };
  const resumable = selectedJob?.operation === 'train' && ['failed', 'canceled', 'interrupted'].includes(selectedJob.state) &&
    options.artifacts.some(({ path, kind }) => kind === 'directory' && path.startsWith(`${selectedJob.spec.output}/checkpoints/`));
  let content: ReactNode;
  switch (view) {
    case 'datasets': content = <Datasets {...options} />; break;
    case 'models': content = <Models {...options} />; break;
    case 'checkpoints': content = <Checkpoints {...options} />; break;
    case 'evaluation': content = <Evaluation {...options} />; break;
    case 'deployment': content = <Deployment {...options} />; break;
    case 'training': content = <Training {...options} />; break;
    case 'runs': content = <>
      <Panel title="Experiment history">
        <RunTable jobs={ordered} selected={selectedJob?.id} onSelect={openJob} />
      </Panel>
      {selectedJob && <JobDetails key={selectedJob.id} api={api} initial={selectedJob} onChange={update} onUpdate={observeJob} resumable={!!resumable} />}
    </>; break;
    default: content = <>
      <HostCards hardware={hardware} active={jobs.value ? ordered.filter(isActive).length : undefined} />
      <Panel title="Recent jobs" actions={<button className="button compact" type="button" onClick={() => navigate('runs')}>Experiments<ArrowUpRight size={15} /></button>}>
        <RunTable jobs={ordered.slice(0, 8)} onSelect={openJob} empty={jobs.value ? 'Submit a dataset, model, or training job to start tracking runs.' : 'Loading project jobs…'} />
      </Panel>
    </>;
  }
  return <div className="stack">
    <Notice error>{jobs.error || artifacts.error}</Notice>
    {content}
  </div>;
}

function Workbench({ api, initial, signOut }: { api: Api; initial: Project[]; signOut: () => void }) {
  const [view, setView] = useState<View>(initial.length ? 'overview' : 'projects');
  const [projectId, setProjectId] = useState(initial[0]?.id);
  const [newProject, setNewProject] = useState<Project>();
  const [selected, setSelected] = useState<string>();
  const [menuOpen, setMenuOpen] = useState(false);
  const projects = usePolling(api.projects, 15000);
  const hardware = usePolling(api.hardware, 7000);
  const settings = usePolling(api.settings, 15000);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus(); }, [view]);
  const current = projects.value ?? initial;
  const allProjects = newProject && !current.some(({ id }) => id === newProject.id) ? [newProject, ...current] : current;
  const project = allProjects.find(({ id }) => id === projectId);
  const active = sections.find((item) => item.view === view)!;
  const navigate = (next: View) => {
    setView(next);
    setMenuOpen(false);
  };
  const choose = (id: string) => {
    setProjectId(id);
    setSelected(undefined);
    navigate('overview');
  };
  return <div className="layout">
    <header className="mobile-header">
      <Brand />
      <button className="icon-button" type="button" aria-controls="workbench-sidebar" aria-label={menuOpen ? 'Close navigation' : 'Open navigation'} aria-expanded={menuOpen} onClick={() => setMenuOpen(!menuOpen)}>
        {menuOpen ? <X size={21} /> : <Menu size={21} />}
      </button>
    </header>
    <aside id="workbench-sidebar" className={`sidebar ${menuOpen ? 'sidebar-open' : ''}`}>
      <Brand />
      <div className="project-control">
        <label htmlFor="active-project">Active project</label>
        <div className="project-select">
          <select id="active-project" value={project?.id ?? ''} onChange={(event) => choose(event.target.value)} disabled={!allProjects.length}>
            {!project && <option value="" disabled>{allProjects.length ? 'Select a project' : 'No projects yet'}</option>}
            {allProjects.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select>
          <ChevronDown size={15} aria-hidden="true" />
        </div>
      </div>
      <nav aria-label="Workbench">
        {sections.map(({ view: item, title, icon: Icon }, index) => <button
          key={item} type="button" className={`nav-item ${index === 9 ? 'nav-separator' : ''}`}
          aria-current={view === item ? 'page' : undefined} onClick={() => navigate(item)}>
          <Icon size={17} strokeWidth={1.8} /><span>{title}</span>
        </button>)}
      </nav>
      <div className="sidebar-footer">
        <span className={`connection ${projects.error ? 'disconnected' : ''}`}><i />{projects.error ? 'API connection error' : 'Paracore API'}</span>
        <button className="icon-button" type="button" onClick={signOut} aria-label="Disconnect API session" title="Disconnect"><LogOut size={17} /></button>
      </div>
    </aside>
    <main className="workspace">
      <div className="masthead">
        <div>
          <span className="breadcrumb">{project && !['projects', 'hardware', 'settings'].includes(view) ? project.name : 'Workbench'}</span>
          <h1 ref={heading} tabIndex={-1}>{active.title}</h1>
        </div>
        {view === 'overview' && project && <button className="button primary" type="button" onClick={() => navigate('training')}><Play size={16} />Configure training</button>}
      </div>
      <Notice error>{projects.error || hardware.error || settings.error}</Notice>
      {view === 'projects' ? <Projects api={api} projects={allProjects} active={project} activate={choose} onCreate={(item) => {
        setNewProject(item);
        projects.refresh();
        choose(item.id);
      }} /> :
        view === 'hardware' ? <div className="stack">
          <PipelinePanel api={api} />
          <HardwareView hardware={hardware.value} />
        </div> :
        view === 'settings' ? <SettingsView settings={settings.value} signOut={signOut} /> :
        project ? <ProjectView key={project.id} api={api} project={project} view={view} hardware={hardware.value}
          settings={settings.value} navigate={navigate} selected={selected} setSelected={setSelected} /> :
          <div className="stack">
            {view === 'overview' && <HostCards hardware={hardware.value} />}
            <Panel title="Select a project"><Empty>
              {allProjects.length ? 'Choose a project from the sidebar.' : 'Create a project to begin managing datasets, models, and runs.'}
              <button type="button" className="button" onClick={() => navigate('projects')}>Open projects</button>
            </Empty></Panel>
          </div>}
    </main>
  </div>;
}

export function App() {
  const [session, setSession] = useState<{ api: Api; projects: Project[] }>();
  return session ? <Workbench api={session.api} initial={session.projects} signOut={() => setSession(undefined)} /> :
    <Login onConnect={(api, projects) => setSession({ api, projects })} />;
}
