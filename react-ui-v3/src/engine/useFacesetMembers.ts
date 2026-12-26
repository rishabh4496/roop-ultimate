import { useEffect, useState } from 'react';
import { messageOf } from './api';
import { readFaceset, revokeAll, type FacesetContents } from './models/facesetFile';
import type { FacesetEntry } from './server';

export interface FacesetMembers { loading: boolean; error: string; data: FacesetContents | null }
const LOADING: FacesetMembers = { loading: true, error: '', data: null };

/** The faces saved in one library entry: { loading, error, data }. Re-reads when the file changes. */
export function useFacesetMembers(entry: Pick<FacesetEntry, 'path' | 'mtime' | 'size'>): FacesetMembers {
  const { path, mtime, size } = entry;
  const file = `${path}|${mtime}|${size}`;
  const [read, setRead] = useState<{ file: string; members: FacesetMembers } | null>(null);
  useEffect(() => {
    let alive = true;
    let urls: string[] = [];
    const show = (members: FacesetMembers) => setRead({ file, members });
    readFaceset(path).then((data) => {
      urls = data.urls;
      if (alive) show({ loading: false, error: '', data }); else revokeAll(urls);
    }).catch((e) => { if (alive) show({ loading: false, error: messageOf(e), data: null }); });
    return () => { alive = false; revokeAll(urls); };
  }, [path, file]);
  return read?.file === file ? read.members : LOADING;
}
