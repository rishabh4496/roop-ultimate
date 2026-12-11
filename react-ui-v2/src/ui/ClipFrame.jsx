import React, { useEffect, useState } from 'react';

// The frame a "cut faces from this frame" slider is on (React UI 1.0's VideoFramesetExtractor showed it; v2
// cut blind). GET /api/facemgr/frame decodes it at full size from the clip last added to the Face Manager
// workspace, so it is asked for once the slider has rested 200 ms. `clip.at` busts the cache when another clip
// replaces it at the same frame number.
export default function ClipFrame({ frame, clip }) {
  const [shown, setShown] = useState(frame);
  useEffect(() => { const t = setTimeout(() => setShown(frame), 200); return () => clearTimeout(t); }, [frame]);
  return (
    <div className="overflow-hidden rounded-lg border border-[var(--rule)] bg-black/40" data-testid="clip-frame">
      <img src={`/api/facemgr/frame?frame=${shown}&clip=${clip.at || 0}`} alt={`Frame ${shown} of ${clip.name}`} className="block max-h-[260px] w-full object-contain" />
    </div>
  );
}
