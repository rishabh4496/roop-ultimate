// The cache keys of the server-owned lists, and which of them a finished write makes stale.

export const keys = {
  meta: ['meta'],
  defaults: ['settings', 'defaults'],
  profiles: ['profiles'],
  facesets: ['facesets'],
  outputs: ['outputs'],
  exportPresets: ['export-presets'],
  history: ['history'],
  projects: ['projects'],
  project: (id: string) => ['projects', id],
  projectConsent: (id: string) => ['projects', id, 'consent'],
  segments: ['segments'],
  orphans: ['orphan-segments'],
  reviews: ['reviews'],
  review: (id: string) => ['reviews', id],
  reviewFaces: (id: string, frame: number) => ['reviews', id, 'faces', frame],
  quality: ['quality'],
  integrity: ['models', 'integrity'],
  engines: ['models', 'engines'],
  catalog: ['models', 'catalog'],
  helpers: ['models', 'helpers'],
  dfm: ['models', 'dfm'],
  provenance: ['provenance'],
  trtCache: ['trt-cache'],
  storage: ['storage'],
  hardware: ['hardware'],
  stageProfile: ['stage-profile'],
  update: ['update'],
  terms: ['terms'],
  benchmark: ['benchmark'],
  benchmarkPrompt: ['benchmark', 'prompt'],
  benchmarkProgress: ['benchmark', 'progress'],
  benchmarkResult: ['benchmark', 'result'],
  benchmarkProfiles: ['benchmark', 'profiles'],
  autotune: ['autotune'],
  recognition: ['recognition'],
  recognitionModels: ['recognition', 'models'],
  recognitionCurrent: ['recognition', 'current'],
  timelineTracks: ['timeline-tracks'],
  timelineCatalog: ['timeline-catalog'],
  preflight: ['preflight'],
  luts: ['luts'],
  live: ['live'],
  liveSources: ['live', 'sources'],
  liveAudio: ['live', 'audio'],
  tracking: ['tracking'],
} as const;

export type QueryKey = readonly unknown[];

/** Path → what it changed. Every rule that matches counts. The storage scan takes minutes, so nothing here starts one. */
const RULES: ReadonlyArray<readonly [RegExp, readonly QueryKey[]]> = [
  [/^\/api\/output\/delete$/, [keys.outputs]],
  [/^\/api\/export\/apply$/, [keys.outputs]],
  [/^\/api\/extras\/(apply|enhance)$/, [keys.outputs]],
  [/^\/api\/faceset\/library\/(save|delete|rename|import|rebuild_thumbs)$/, [keys.facesets]],
  [/^\/api\/(facemgr\/morph\/save|identity\/export_fsz)$/, [keys.facesets]],
  [/^\/api\/facemgr\/build$/, [keys.outputs]],
  [/^\/api\/settings$/, [keys.meta, keys.benchmarkPrompt]],
  [/^\/api\/(benchmark\/(apply|revert|profiles\/apply)|autotune\/revert)$/, [keys.meta, keys.benchmarkPrompt]],
  [/^\/api\/trt_cache\/clear$/, [keys.trtCache]],
  [/^\/api\/history\/delete$/, [keys.history]],
  [/^\/api\/projects\//, [keys.projects]],
  [/^\/api\/projects\/[^/]+\/(resume|discard|consent\/revoke)$/, [keys.segments]],
  [/^\/api\/swap$/, [keys.projects]],
  [/^\/api\/queue\//, [keys.segments]],
  [/^\/api\/queue\/(segments\/)?join$/, [keys.outputs]],
  [/^\/api\/queue\/segments\/orphans\/delete$/, [keys.orphans]],
  [/^\/api\/reviews\/(resolve|repair|delete)$/, [keys.reviews]],
  [/^\/api\/models\/dfm\/import$/, [keys.dfm, keys.engines, keys.meta]],
  [/^\/api\/recognition\/set$/, [keys.recognition]],
  [/^\/api\/benchmark\/(start|cancel|apply|decline|revert|profiles\/apply)$/, [keys.benchmark]],
  [/^\/api\/autotune\//, [keys.autotune]],
  [/^\/api\/profiles$/, [keys.profiles]],
  [/^\/api\/terms\/acknowledge$/, [keys.terms]],
  [/^\/api\/lut\/upload$/, [keys.luts]],
  [/^\/api\/target\/(use_face|add_angle|auto_angles|auto_capture|remove_face|clear_faces|group|name|face_bank|autocluster)$/, [keys.timelineTracks]],
];

export function staleAfter(path: string): QueryKey[] {
  return [...new Set(RULES.filter(([rule]) => rule.test(path)).flatMap(([, stale]) => stale))];
}

/** A render that ended wrote files, a history row, a project record and a review, with no request from this client. */
export const AFTER_RENDER: readonly QueryKey[] = [keys.outputs, keys.history, keys.projects, keys.segments, keys.orphans, keys.reviews, keys.quality, keys.tracking];
