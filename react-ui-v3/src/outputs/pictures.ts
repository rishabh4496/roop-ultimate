// The frames of a review by number and view: read once, kept while the review is open, and given back when it closes.
const KEPT = 400;
export type ReviewLayer = 'original' | 'output' | 'diff';
export interface Pictures { get: (frame: number, view: ReviewLayer) => Promise<string>; forget: () => void }

export function createPictures(id: string): Pictures {
  const kept = new Map<string, Promise<string>>();
  const release = (p: Promise<string>) => { p.then((url) => URL.revokeObjectURL(url), () => {}); };
  return {
    get(frame, view) {
      const key = `${frame}|${view}`;
      const had = kept.get(key);
      if (had) return had;
      const picture = fetch(`/api/reviews/frame?id=${encodeURIComponent(id)}&frame=${frame}&view=${view}&width=1280`, { signal: AbortSignal.timeout(15000) }).then(async (r) => {
        if (!r.ok) throw new Error(((await r.json().catch(() => null)) as { message?: string } | null)?.message || 'This frame could not be read');
        return URL.createObjectURL(await r.blob());
      });
      picture.catch(() => kept.delete(key));
      kept.set(key, picture);
      if (kept.size > KEPT) { const [old, p] = [...kept][0]; kept.delete(old); release(p); }
      return picture;
    },
    forget() { kept.forEach(release); kept.clear(); },
  };
}
