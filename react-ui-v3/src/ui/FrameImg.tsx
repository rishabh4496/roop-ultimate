import { useEffect, useRef, useState } from 'react';
import { Tally } from './Status';

export interface FrameImgProps { src: string | null; /** Empty for a picture that only decorates its caption. */ alt: string; fit?: 'cover' | 'contain'; onStatus?: (status: 'ok' | 'failed') => void; className?: string }

/**
 * A picture from the engine. The last good one stays while the next loads. While a render analyses, the engine refuses frames on
 * purpose (they would share its GPU), so a failure says so and tries again after 2, 4, 8, 16, then 30 seconds.
 */
export function FrameImg({ src, alt, fit = 'cover', onStatus, className = '' }: FrameImgProps) {
  const [good, setGood] = useState<string | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const onStatusRef = useRef(onStatus);
  useEffect(() => { onStatusRef.current = onStatus; }, [onStatus]);
  if (src === null && (good !== null || failed !== null)) { setGood(null); setFailed(null); }
  useEffect(() => {
    if (!src) return;
    let live = true;
    let timer = 0;
    let tries = 0;
    const load = () => {
      const img = new Image();
      const url = tries && !/^(blob|data):/.test(src) ? `${src}${src.includes('?') ? '&' : '?'}retry=${tries}` : src;
      img.onload = () => { if (live) { setGood(url); setFailed(null); onStatusRef.current?.('ok'); } };
      img.onerror = () => {
        if (!live) return;
        setFailed(src);
        onStatusRef.current?.('failed');
        timer = window.setTimeout(load, Math.min(30_000, 2000 * 2 ** tries));
        tries += 1;
      };
      img.src = url;
    };
    load();
    return () => { live = false; clearTimeout(timer); };
  }, [src]);
  const lost = src !== null && failed === src;
  return (
    <span className={`frame ${className}`} style={{ objectFit: fit }}>
      {src && good && <img src={good} alt={alt} draggable={false} />}
      {lost && <span className="frame-note"><Tally state="caution">Not ready, trying again</Tally></span>}
    </span>
  );
}
