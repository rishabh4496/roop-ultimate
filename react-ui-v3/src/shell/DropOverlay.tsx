import { useEffect, useRef, useState } from 'react';
import { AnimatePresence } from 'framer-motion';
import { Film, UserRound, X } from 'lucide-react';
import {
  bridge,
  registerLocalPaths,
  type RegisterLocalPathsOptions,
  type RegistrationKind,
} from '@desktop/bridge';
import { notify } from '@state/notices';
import { IconButton } from '../ui';
import { Modal } from '../ui/Dialog';

export interface DropHandlers {
  onSourceFiles?: (files: File[]) => void | Promise<void>;
  onTargetFiles?: (files: File[]) => void | Promise<void>;
  onSourcePaths?: (paths: string[]) => void | Promise<void>;
  onTargetPaths?: (paths: string[]) => void | Promise<void>;
}

const IMAGE_EXTS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif', '.tif', '.tiff']);
const FACESET_EXTS = new Set(['.fsz', '.fsz3d']);
const VIDEO_EXTS = new Set([
  '.mp4',
  '.m4v',
  '.mov',
  '.mkv',
  '.webm',
  '.avi',
  '.ts',
  '.mts',
  '.m2ts',
  '.mxf',
  '.mpg',
  '.mpeg',
  '.wmv',
  '.flv',
  '.3gp',
  '.ogv',
]);

let registeredHandlers: DropHandlers | null = null;

export function setDropHandlers(handlers: DropHandlers | null): void {
  registeredHandlers = handlers;
}

function extensionOf(nameOrPath: string): string {
  const clean = nameOrPath.trim();
  const dot = clean.lastIndexOf('.');
  if (dot < 0) return '';
  return clean.slice(dot).toLowerCase();
}

export function isAcceptedForKind(nameOrPath: string, kind: RegistrationKind): boolean {
  const ext = extensionOf(nameOrPath);
  if (!ext) return false;
  if (kind === 'source') return IMAGE_EXTS.has(ext) || FACESET_EXTS.has(ext);
  return IMAGE_EXTS.has(ext) || VIDEO_EXTS.has(ext);
}

export function partitionByKind<T>(
  items: T[],
  getName: (item: T) => string,
  kind: RegistrationKind,
): { accepted: T[]; rejected: { name: string; reason: string }[] } {
  const accepted: T[] = [];
  const rejected: { name: string; reason: string }[] = [];
  const expected = kind === 'source' ? 'image or faceset' : 'image or video';
  for (const item of items) {
    const name = getName(item);
    if (isAcceptedForKind(name, kind)) {
      accepted.push(item);
    } else {
      rejected.push({ name, reason: `Unsupported file type for ${kind} (expected ${expected}).` });
    }
  }
  return { accepted, rejected };
}

export function hasDraggedFiles(dataTransfer: DataTransfer | null): boolean {
  if (!dataTransfer) return false;
  return Array.from(dataTransfer.types).includes('Files');
}

export function classifyDropZone(clientX: number, viewportWidth: number): RegistrationKind {
  return clientX < viewportWidth / 2 ? 'source' : 'target';
}

export async function routeBrowserDrop(
  files: File[],
  kind: RegistrationKind,
  handlers: DropHandlers | null = registeredHandlers,
  report: (message: string, type: 'warn' | 'error' | 'info' | 'success') => void = notify,
): Promise<{ accepted: File[]; rejected: { name: string; reason: string }[] }> {
  const result = partitionByKind(files, (file) => file.name, kind);
  for (const item of result.rejected) {
    report(`${item.name}: ${item.reason}`, 'warn');
  }
  if (result.accepted.length > 0) {
    const targetHandler = kind === 'source' ? handlers?.onSourceFiles : handlers?.onTargetFiles;
    if (targetHandler) {
      await targetHandler(result.accepted);
    }
  }
  return result;
}

export async function routeDesktopDrop(
  paths: string[],
  kind: RegistrationKind,
  handlers: DropHandlers | null = registeredHandlers,
  report: (message: string, type: 'warn' | 'error' | 'info' | 'success') => void = notify,
  options?: RegisterLocalPathsOptions,
): Promise<{ accepted: string[]; rejected: { path: string; reason: string }[] }> {
  const registration = await registerLocalPaths(paths, kind, options);
  for (const item of registration.rejected) {
    report(`${item.path}: ${item.reason}`, 'warn');
  }
  if (registration.accepted.length > 0) {
    const targetHandler = kind === 'source' ? handlers?.onSourcePaths : handlers?.onTargetPaths;
    if (targetHandler) {
      await targetHandler(registration.accepted);
    }
  }
  return { accepted: registration.accepted, rejected: registration.rejected };
}

function fileNameFromPath(path: string): string {
  const idx = Math.max(path.lastIndexOf('\\'), path.lastIndexOf('/'));
  return idx >= 0 ? path.slice(idx + 1) : path;
}

export default function DropOverlay() {
  const [active, setActive] = useState(false);
  const [hoverZone, setHoverZone] = useState<RegistrationKind>('source');
  const [pendingPaths, setPendingPaths] = useState<string[] | null>(null);
  const depthRef = useRef(0);

  const dismiss = (): void => {
    depthRef.current = 0;
    setActive(false);
    setPendingPaths(null);
  };

  useEffect(() => {
    const gated = (): boolean => !!document.querySelector('[data-gate]');

    if (bridge.isDesktop) {
      return bridge.onNativeFileDrop((paths) => {
        if (gated()) {
          depthRef.current = 0;
          setActive(false);
          setPendingPaths(null);
          return;
        }
        if (paths.length > 0) {
          setPendingPaths(paths);
          setActive(false);
        }
      });
    }

    // The editor's File tools take a dropped file themselves.
    const ownDesk = (): boolean => !!document.getElementById('editor-tools');

    const resetDrag = (): void => {
      depthRef.current = 0;
      setActive(false);
    };

    const onDragEnter = (event: DragEvent): void => {
      if (gated()) { resetDrag(); return; }
      if (!hasDraggedFiles(event.dataTransfer)) return;
      event.preventDefault();
      if (ownDesk()) return;
      depthRef.current += 1;
      setHoverZone(classifyDropZone(event.clientX, window.innerWidth || 1));
      setActive(true);
    };

    const onDragOver = (event: DragEvent): void => {
      if (gated()) { resetDrag(); return; }
      if (!hasDraggedFiles(event.dataTransfer)) return;
      event.preventDefault();
      if (event.dataTransfer) {
        event.dataTransfer.dropEffect = 'copy';
      }
      if (ownDesk()) return;
      setHoverZone(classifyDropZone(event.clientX, window.innerWidth || 1));
    };

    const onDragLeave = (event: DragEvent): void => {
      if (gated()) { resetDrag(); return; }
      if (!hasDraggedFiles(event.dataTransfer)) return;
      depthRef.current = Math.max(0, depthRef.current - 1);
      if (depthRef.current === 0) setActive(false);
    };

    const onDrop = (event: DragEvent): void => {
      if (gated()) { event.preventDefault(); resetDrag(); return; }
      if (!hasDraggedFiles(event.dataTransfer)) return;
      event.preventDefault();
      resetDrag();
      if (ownDesk()) return;
      const files = Array.from(event.dataTransfer?.files ?? []);
      if (files.length === 0) return;
      const zone = classifyDropZone(event.clientX, window.innerWidth || 1);
      void routeBrowserDrop(files, zone);
    };

    window.addEventListener('dragenter', onDragEnter);
    window.addEventListener('dragover', onDragOver);
    window.addEventListener('dragleave', onDragLeave);
    window.addEventListener('drop', onDrop);
    window.addEventListener('dragend', resetDrag);
    window.addEventListener('blur', resetDrag);
    return () => {
      window.removeEventListener('dragenter', onDragEnter);
      window.removeEventListener('dragover', onDragOver);
      window.removeEventListener('dragleave', onDragLeave);
      window.removeEventListener('drop', onDrop);
      window.removeEventListener('dragend', resetDrag);
      window.removeEventListener('blur', resetDrag);
    };
  }, []);

  const choosePendingZone = (kind: RegistrationKind): void => {
    const paths = pendingPaths;
    setPendingPaths(null);
    if (paths && paths.length > 0) {
      void routeDesktopDrop(paths, kind);
    }
  };

  const open = active || !!pendingPaths;

  return (
    <AnimatePresence>
      {open && (
        <Modal
          className="dialog"
          size="lg"
          onClose={dismiss}
          label={pendingPaths ? 'Choose where to add dropped files' : 'Drop files into Face photos or Clips'}
        >
          <div className="floating-bar">
            <h2>
              {pendingPaths
                ? `Add ${pendingPaths.length} local ${pendingPaths.length === 1 ? 'file' : 'files'}`
                : 'Drop media to add'}
            </h2>
            {pendingPaths && (
              <IconButton icon={X} label="Cancel file drop" onClick={dismiss} />
            )}
          </div>
          <div className="floating-body">
            <p className="m-0 mb-4 text-text-2">
              {pendingPaths
                ? 'Choose Face photos or Clips. Local paths are registered directly without copying video bytes.'
                : 'Drop on the left for Face photos or on the right for Clips.'}
            </p>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <button
                type="button"
                onClick={() => choosePendingZone('source')}
                disabled={!pendingPaths}
                className="flex min-h-[156px] flex-col items-center justify-center gap-2.5 border p-5 text-center transition-colors disabled:cursor-default"
                style={{
                  borderRadius: 'var(--radius-card)',
                  borderColor: !pendingPaths && hoverZone === 'source' ? 'var(--engrave)' : 'var(--line-strong)',
                  background: !pendingPaths && hoverZone === 'source' ? 'var(--lifted)' : 'var(--raised)',
                  color: 'var(--text)',
                }}
              >
                <UserRound className="h-6 w-6 text-text-2" aria-hidden="true" />
                <span className="font-medium text-text">Face photos</span>
                <span className="count">PNG, JPG, WebP, or faceset</span>
              </button>

              <button
                type="button"
                onClick={() => choosePendingZone('target')}
                disabled={!pendingPaths}
                className="flex min-h-[156px] flex-col items-center justify-center gap-2.5 border p-5 text-center transition-colors disabled:cursor-default"
                style={{
                  borderRadius: 'var(--radius-card)',
                  borderColor: !pendingPaths && hoverZone === 'target' ? 'var(--engrave)' : 'var(--line-strong)',
                  background: !pendingPaths && hoverZone === 'target' ? 'var(--lifted)' : 'var(--raised)',
                  color: 'var(--text)',
                }}
              >
                <Film className="h-6 w-6 text-text-2" aria-hidden="true" />
                <span className="font-medium text-text">Clips</span>
                <span className="count">Video clips or target photos</span>
              </button>
            </div>

            {pendingPaths && pendingPaths.length > 0 && (
              <ul className="mt-4 max-h-28 overflow-y-auto border border-line bg-well px-3 py-2 figures text-text-2">
                {pendingPaths.slice(0, 8).map((path) => (
                  <li key={path} className="truncate py-0.5" data-tip={path}>
                    {fileNameFromPath(path)}
                  </li>
                ))}
                {pendingPaths.length > 8 && (
                  <li className="py-0.5 text-text-3">and {pendingPaths.length - 8} more</li>
                )}
              </ul>
            )}
          </div>
        </Modal>
      )}
    </AnimatePresence>
  );
}
