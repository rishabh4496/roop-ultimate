import { FolderClock } from 'lucide-react';
import { useProjects } from '../state/queries/files';
import { Button, Empty, ErrorState, Skeleton } from '../ui';
import type { ProjectSummary } from '../engine/server';

const STATES = new Set(['RECOVERABLE', 'INTERRUPTED', 'PAUSED']);

export function RecoveryDesk() {
  const query = useProjects();
  if (query.isPending) return <Skeleton lines={4} label="Checking unfinished renders" />;
  if (query.error) return <ErrorState title="Recovery state could not be read" error={query.error} onRetry={() => { void query.refetch(); }} />;
  const rows = (query.data || []).filter((project: ProjectSummary) => STATES.has(project.state));
  if (!rows.length) return <Empty title="No unfinished renders" icon={FolderClock}>Interrupted, paused, and recoverable projects will be listed here.</Empty>;
  return <div id="editor-recovery" className="ed-recovery"><p>Recovery checks and resumes a project in History. The original output remains untouched.</p><ul>{rows.map((project) => <li key={project.id} className="ed-recovery-row"><div><h3>{project.name || project.id}</h3><p>{project.recoverable ? `Can resume${project.next_frame == null ? '' : ` from frame ${project.next_frame.toLocaleString()}`}` : 'Cannot resume from this checkpoint'} · {project.state}</p>{!project.recoverable && (project.validation_errors.length > 0 || project.error) && <p className="ed-error">{[...project.validation_errors, project.error].filter(Boolean).join('; ')}</p>}</div><Button size="sm" onClick={() => { window.location.hash = `#/history?project=${encodeURIComponent(project.id)}`; }}>Open in History</Button></li>)}</ul></div>;
}
