import { useEffect, useState } from 'react';
import { readFaceset, revokeAll } from './facesetFile';

/** The faces saved in one library entry: { loading, error, data }. Re-reads when the file changes. */
export function useFacesetMembers(entry) {
  const [state, setState] = useState({ loading: true, error: '', data: null });
  const { path, mtime, size } = entry;
  useEffect(() => {
    let alive = true;
    let urls = [];
    setState({ loading: true, error: '', data: null });
    readFaceset(path).then((data) => {
      urls = data.urls;
      if (alive) setState({ loading: false, error: '', data }); else revokeAll(urls);
    }).catch((e) => { if (alive) setState({ loading: false, error: e.message || String(e), data: null }); });
    return () => { alive = false; revokeAll(urls); };
  }, [path, mtime, size]);
  return state;
}
