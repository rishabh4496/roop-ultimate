import { useRef, type PointerEvent, type ReactNode } from 'react';
import { decorativeAllowed, motionStore } from '@motion3d/motionGovernor';
import { FrameImg } from './FrameImg';
import { tiltOf } from './scale';

export interface MediaCardProps {
  title: string;
  /** The second line: size, length, date. */
  meta?: ReactNode;
  /** The picture. Or give `media` for anything else. */
  src?: string | null;
  media?: ReactNode;
  /** Width to height of the picture. */
  aspect?: string;
  selected?: boolean;
  /** Pressing anywhere on the card, or Enter on its title. */
  onOpen?: () => void;
  /** Over the picture: a Tally, a CheckBox. */
  mark?: ReactNode;
  /** Beside the title: a Menu, an IconButton. */
  actions?: ReactNode;
}

/** A thing you can pick up: a face, a clip, an output. It tilts up to 4 degrees towards the pointer when decorative motion is allowed. */
export function MediaCard({ title, meta, src, media, aspect = '16 / 9', selected, onOpen, mark, actions }: MediaCardProps) {
  const card = useRef<HTMLDivElement>(null);
  // Written to the element, so moving the pointer costs no render.
  const tilt = (e: PointerEvent<HTMLDivElement>) => {
    const el = card.current;
    if (!el || e.pointerType !== 'mouse' || !decorativeAllowed(motionStore.getState())) return;
    const box = e.currentTarget.getBoundingClientRect();
    const [x, y] = [(e.clientX - box.left) / box.width, (e.clientY - box.top) / box.height];
    const { rx, ry } = tiltOf(Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y)));
    el.style.cssText = `--rx:${rx.toFixed(2)};--ry:${ry.toFixed(2)};--lx:${(x * 100).toFixed(0)}%;--ly:${(y * 100).toFixed(0)}%`;
    el.dataset.tilting = '';
  };
  const level = () => { if (card.current) { card.current.style.cssText = ''; delete card.current.dataset.tilting; } };
  const words = <><span>{title}</span>{meta && <span>{meta}</span>}</>;
  return (
    <div className="slab-stage" onPointerMove={tilt} onPointerLeave={level}>
      <div ref={card} className="slab" data-selected={selected || undefined}>
        <div className="slab-face" style={{ aspectRatio: aspect }}>
          {media ?? <FrameImg src={src ?? null} alt="" />}
          <span className="slab-light" />
        </div>
        {mark && <div className="slab-mark">{mark}</div>}
        <div className="slab-words">
          {onOpen ? <button type="button" className="slab-open" aria-pressed={selected} onClick={onOpen}>{words}</button> : <div className="slab-open">{words}</div>}
          {actions && <div className="slab-actions">{actions}</div>}
        </div>
      </div>
    </div>
  );
}
