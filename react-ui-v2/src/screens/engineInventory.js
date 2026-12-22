import { useEffect, useState } from 'react';
import { getJSON } from '@engine/api';

/** GET /api/models/engines: which choices this PC can run. Null until it answers, and when it does not. */
export function useEngines(revision = 0) {
  const [engines, setEngines] = useState(null);
  useEffect(() => {
    let live = true;
    getJSON('/api/models/engines', { timeout: 30000 }).then((r) => { if (live) setEngines(r); }).catch(() => { if (live) setEngines(null); });
    return () => { live = false; };
  }, [revision]);
  return engines;
}
