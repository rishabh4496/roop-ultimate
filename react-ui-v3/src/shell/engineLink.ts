// The one seam between the shell and the engine stores. App.tsx reads the engine through this hook only.
// MERGE: fill it from useRun and useStudio (src/engine); until then it answers "connecting" and nothing pretends to run.
export interface EngineLink {
  /** Null until the engine has answered or failed once. */
  online: boolean | null;
  /** Offline because it takes connections but does not reply: it is busy, not gone. */
  stalled: boolean;
  /** Live numbers arrive by socket, not by polling. */
  socket: boolean;
  /** "tensorrt", "cuda"; null until known. */
  provider: string | null;
  clip: string | null;
  processing: boolean;
  /** Paused, or asked to. */
  paused: boolean;
  stopping: boolean;
  /** A control request is on its way. */
  busy: boolean;
  /** Jobs waiting in the batch. */
  queued: number;
  control: (action: 'pause' | 'resume' | 'stop') => void;
  /** Ask the engine if it is back. It sets `online`. */
  reconnect: () => Promise<unknown>;
}

const UNWIRED: EngineLink = {
  online: null, stalled: false, socket: false, provider: null, clip: null, processing: false, paused: false, stopping: false, busy: false, queued: 0,
  control: () => {}, reconnect: async () => {},
};
export const useEngineLink = (): EngineLink => UNWIRED;
