// Desktop runtime bridge (Contract D). No @tauri-apps/* imports in the web bundle.

export type MediaKind = 'image' | 'video' | 'faceset';
export type RegistrationKind = 'source' | 'target';

export interface BackendStatus {
  running: boolean;
  url: string;
  pid?: number;
}

export interface BackendInfo extends BackendStatus {
  port?: number;
  attached?: boolean;
  desktopToken?: string | null;
}

export interface RejectedPath {
  path: string;
  reason: string;
}

export interface RegisterLocalPathsResult {
  kind: RegistrationKind;
  accepted: string[];
  rejected: RejectedPath[];
  roots_registered: string[];
}

export interface RoopDesktopBridge {
  isDesktop: boolean;
  runtime: 'tauri-v2' | 'browser';
  backendUrl: string;
  onNativeFileDrop(handler: (paths: string[]) => void): () => void;
  pickFiles(options?: { multiple?: boolean; kinds?: MediaKind[] }): Promise<string[]>;
  revealInExplorer(path: string): Promise<boolean>;
  notify(title: string, body?: string): Promise<void>;
  getBackendStatus(): Promise<BackendStatus>;
}

type UnlistenFn = () => void;
type InvokeFn = <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
type ListenFn = <T = unknown>(
  event: string,
  handler: (event: { payload: T }) => void,
) => Promise<UnlistenFn>;

interface TauriGlobal {
  core?: { invoke?: InvokeFn };
  event?: { listen?: ListenFn };
  notification?: {
    isPermissionGranted?: () => Promise<boolean>;
    requestPermission?: () => Promise<string>;
    sendNotification?: (options: { title: string; body?: string }) => void | Promise<void>;
  };
}

interface TauriInternals {
  invoke?: InvokeFn;
}

export interface DesktopWindowLike {
  location?: { origin?: string };
  __TAURI__?: TauriGlobal;
  __TAURI_INTERNALS__?: TauriInternals;
  Notification?: {
    permission: NotificationPermission;
    requestPermission?: () => Promise<NotificationPermission>;
    new (title: string, options?: NotificationOptions): unknown;
  };
}

export const NATIVE_DROP_EVENT = 'roop://native-file-drop';

function defaultWindow(): DesktopWindowLike | undefined {
  return typeof window === 'undefined' ? undefined : (window as unknown as DesktopWindowLike);
}

function getInvoke(win: DesktopWindowLike | undefined): InvokeFn | null {
  const globalInvoke = win?.__TAURI__?.core?.invoke;
  if (typeof globalInvoke === 'function') return globalInvoke;
  const internalInvoke = win?.__TAURI_INTERNALS__?.invoke;
  if (typeof internalInvoke === 'function') return internalInvoke;
  return null;
}

function getListen(win: DesktopWindowLike | undefined): ListenFn | null {
  const listen = win?.__TAURI__?.event?.listen;
  return typeof listen === 'function' ? listen : null;
}

function extractPaths(payload: unknown): string[] {
  if (Array.isArray(payload)) {
    return payload.filter((item): item is string => typeof item === 'string' && item.length > 0);
  }
  if (payload && typeof payload === 'object' && 'paths' in payload) {
    const paths = (payload as { paths?: unknown }).paths;
    if (Array.isArray(paths)) {
      return paths.filter((item): item is string => typeof item === 'string' && item.length > 0);
    }
  }
  return [];
}

function resolveOrigin(win: DesktopWindowLike | undefined): string {
  const origin = win?.location?.origin;
  if (origin && origin !== 'null') return origin;
  return 'http://127.0.0.1:8001';
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function parseBackendInfo(raw: unknown, fallbackUrl: string): BackendInfo {
  if (!isRecord(raw)) {
    return { running: false, url: fallbackUrl };
  }
  const url = typeof raw.url === 'string' && raw.url.length > 0 ? raw.url : fallbackUrl;
  const running = Boolean(raw.running);
  const pid = typeof raw.pid === 'number' && Number.isFinite(raw.pid) ? raw.pid : undefined;
  const port = typeof raw.port === 'number' && Number.isFinite(raw.port) ? raw.port : undefined;
  const attached = typeof raw.attached === 'boolean' ? raw.attached : undefined;
  const desktopToken = typeof raw.desktopToken === 'string' && raw.desktopToken.length > 0
    ? raw.desktopToken
    : null;
  return { running, url, pid, port, attached, desktopToken };
}

export function createBrowserBridge(win: DesktopWindowLike | undefined = defaultWindow()): RoopDesktopBridge {
  const backendUrl = resolveOrigin(win);
  return {
    isDesktop: false,
    runtime: 'browser',
    backendUrl,
    onNativeFileDrop: () => () => {},
    pickFiles: async () => [],
    revealInExplorer: async () => false,
    notify: async (title: string, body?: string) => {
      const Notif = win?.Notification;
      if (!Notif || Notif.permission !== 'granted') return;
      try {
        new Notif(title, body ? { body } : undefined);
      } catch {
        // Browser notification API may be blocked in background or headless contexts.
      }
    },
    getBackendStatus: async () => ({ running: true, url: backendUrl }),
  };
}

export function createDesktopBridge(win: DesktopWindowLike | undefined = defaultWindow()): RoopDesktopBridge {
  const invoke = getInvoke(win);
  if (!invoke) return createBrowserBridge(win);

  const listen = getListen(win);
  const backendUrl = resolveOrigin(win);

  return {
    isDesktop: true,
    runtime: 'tauri-v2',
    backendUrl,
    onNativeFileDrop: (handler: (paths: string[]) => void): (() => void) => {
      if (!listen) return () => {};
      let disposed = false;
      let unlisten: UnlistenFn | null = null;
      const subscribe = async (): Promise<void> => {
        try {
          const stop = await listen<unknown>(NATIVE_DROP_EVENT, (event) => {
            if (disposed) return;
            const paths = extractPaths(event.payload);
            if (paths.length > 0) handler(paths);
          });
          if (disposed) {
            stop();
          } else {
            unlisten = stop;
          }
        } catch {
          // Event capability unavailable; leave as no-op listener.
        }
      };
      void subscribe();
      return () => {
        disposed = true;
        if (unlisten) {
          unlisten();
          unlisten = null;
        }
      };
    },
    pickFiles: async (options?: { multiple?: boolean; kinds?: MediaKind[] }): Promise<string[]> => {
      try {
        const result = await invoke<unknown>('pick_media_files', {
          multiple: options?.multiple ?? true,
          kinds: options?.kinds ?? ['image', 'video'],
        });
        return extractPaths(result);
      } catch {
        return [];
      }
    },
    revealInExplorer: async (path: string): Promise<boolean> => {
      if (!path.trim()) return false;
      try {
        const ok = await invoke<unknown>('reveal_in_explorer', { path });
        return Boolean(ok);
      } catch {
        return false;
      }
    },
    notify: async (title: string, body?: string): Promise<void> => {
      const api = win?.__TAURI__?.notification;
      if (api?.sendNotification) {
        try {
          let granted = api.isPermissionGranted ? await api.isPermissionGranted() : true;
          if (!granted && api.requestPermission) {
            const state = await api.requestPermission();
            granted = state === 'granted';
          }
          if (granted) {
            await api.sendNotification(body ? { title, body } : { title });
            return;
          }
        } catch {
          // Fall back to plugin IPC / standard Notification API below.
        }
      }
      try {
        // withGlobalTauri does not populate __TAURI__.notification unless the plugin JS package is bundled.
        let granted = await invoke<boolean | null>('plugin:notification|is_permission_granted');
        if (granted === null) {
          granted = (await invoke<string>('plugin:notification|request_permission')) === 'granted';
        }
        if (granted) {
          await invoke('plugin:notification|notify', { options: body ? { title, body } : { title } });
          return;
        }
      } catch {
        // Plugin unavailable or denied; fall back to standard Notification API below.
      }
      const Notif = win?.Notification;
      if (Notif && Notif.permission === 'granted') {
        try {
          new Notif(title, body ? { body } : undefined);
        } catch {
          // Ignore unavailable Notification constructor.
        }
      }
    },
    getBackendStatus: async (): Promise<BackendStatus> => {
      try {
        const raw = await invoke<unknown>('get_backend_info');
        const info = parseBackendInfo(raw, backendUrl);
        return {
          running: info.running,
          url: info.url,
          ...(info.pid !== undefined ? { pid: info.pid } : {}),
        };
      } catch {
        return { running: false, url: backendUrl };
      }
    },
  };
}

export const bridge: RoopDesktopBridge = createDesktopBridge();

export async function getBackendInfo(
  win: DesktopWindowLike | undefined = defaultWindow(),
): Promise<BackendInfo | null> {
  const invoke = getInvoke(win);
  if (!invoke) return null;
  try {
    const raw = await invoke<unknown>('get_backend_info');
    return parseBackendInfo(raw, resolveOrigin(win));
  } catch {
    return null;
  }
}

export async function getDesktopToken(
  win: DesktopWindowLike | undefined = defaultWindow(),
): Promise<string | null> {
  const info = await getBackendInfo(win);
  return info?.desktopToken ?? null;
}

export interface RegisterLocalPathsOptions {
  win?: DesktopWindowLike;
  fetchImpl?: typeof fetch;
  token?: string | null;
  backendUrl?: string;
}

function rejectAll(paths: string[], kind: RegistrationKind, reason: string): RegisterLocalPathsResult {
  return {
    kind,
    accepted: [],
    rejected: paths.map((path) => ({ path, reason })),
    roots_registered: [],
  };
}

export async function registerLocalPaths(
  paths: string[],
  kind: RegistrationKind,
  options: RegisterLocalPathsOptions = {},
): Promise<RegisterLocalPathsResult> {
  if (paths.length === 0) {
    return { kind, accepted: [], rejected: [], roots_registered: [] };
  }
  const win = options.win ?? defaultWindow();
  const info = options.token !== undefined && options.backendUrl !== undefined
    ? { running: true, url: options.backendUrl, desktopToken: options.token }
    : await getBackendInfo(win);

  if (!info) {
    return rejectAll(paths, kind, 'Native local path registration is only available in the desktop app.');
  }
  const token = options.token !== undefined ? options.token : (info.desktopToken ?? null);
  if (!token) {
    return rejectAll(
      paths,
      kind,
      'Desktop wrapper attached to an existing backend without a token; use upload instead.',
    );
  }

  const baseUrl = (options.backendUrl ?? info.url ?? resolveOrigin(win)).replace(/\/+$/, '');
  const fetchFn = options.fetchImpl ?? (typeof fetch === 'function' ? fetch : undefined);
  if (!fetchFn) {
    return rejectAll(paths, kind, 'Fetch API is unavailable in this environment.');
  }

  try {
    const response = await fetchFn(`${baseUrl}/api/v2/desktop/register-local-paths`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Roop-Desktop-Token': token,
      },
      body: JSON.stringify({ paths, kind }),
    });

    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const errBody: unknown = await response.json();
        if (isRecord(errBody) && typeof errBody.detail === 'string' && errBody.detail) {
          detail = errBody.detail;
        }
      } catch {
        // Keep HTTP status message.
      }
      return rejectAll(paths, kind, detail);
    }

    const data: unknown = await response.json();
    if (!isRecord(data)) {
      return rejectAll(paths, kind, 'Unexpected response from desktop bridge.');
    }

    const accepted = Array.isArray(data.accepted)
      ? data.accepted.filter((item): item is string => typeof item === 'string')
      : [];
    const rejected: RejectedPath[] = Array.isArray(data.rejected)
      ? data.rejected
          .filter((item): item is Record<string, unknown> => isRecord(item))
          .map((item) => ({
            path: typeof item.path === 'string' ? item.path : '<unknown>',
            reason: typeof item.reason === 'string' ? item.reason : 'rejected',
          }))
      : [];
    const roots_registered = Array.isArray(data.roots_registered)
      ? data.roots_registered.filter((item): item is string => typeof item === 'string')
      : [];

    return { kind, accepted, rejected, roots_registered };
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Network error';
    return rejectAll(paths, kind, message);
  }
}
