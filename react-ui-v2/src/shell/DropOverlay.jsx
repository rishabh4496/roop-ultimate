import React, { useEffect, useRef, useState } from 'react';
import { ImagePlus, Film, UploadCloud, X } from 'lucide-react';
import { useStudio } from '../engine/studio';
import { notify } from '../ui/controls';

// Drop image or video files anywhere in the window. A cue covers the window while files are being
// dragged; on drop a small chooser asks whether they are SOURCE faces (the cast) or TARGET media,
// and calls the Studio's own upload actions (addSources / addTargets), so the engine sees exactly
// what a drop on the Studio's own zones sends. Those zones keep working: a drop one of them handled
// (preventDefault) is not handled again here.

const IMAGE = /\.(jpe?g|png|webp|bmp|fsz|fsz3d)$/i;
const VIDEO = /\.(mp4|m4v|mov|mkv|webm|avi|wmv|flv|mpe?g|m2ts|gif)$/i;

/** 'image' | 'video' | 'other' for one dropped file. GIF is target media, never a source face. */
export function kindOf(file) {
  const name = file?.name || '';
  const type = file?.type || '';
  if (/\.gif$/i.test(name) || type === 'image/gif') return 'video';
  if (type.startsWith('image/') || IMAGE.test(name)) return 'image';
  if (type.startsWith('video/') || VIDEO.test(name)) return 'video';
  return 'other';
}

const hasFiles = (e) => Array.from(e.dataTransfer?.types || []).includes('Files');
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;

export default function DropOverlay({ disabled }) {
  const [dragging, setDragging] = useState(false);
  const [pending, setPending] = useState(null); // { images, videos }
  const depth = useRef(0);
  const chooser = useRef(null);

  useEffect(() => {
    if (disabled) return undefined;
    const reset = () => { depth.current = 0; setDragging(false); };
    const onEnter = (e) => { if (!hasFiles(e)) return; depth.current += 1; setDragging(true); };
    const onOver = (e) => { if (hasFiles(e)) e.preventDefault(); }; // required for the drop to fire at all
    const onLeave = (e) => { if (!hasFiles(e)) return; depth.current = Math.max(0, depth.current - 1); if (!depth.current) setDragging(false); };
    const onDrop = (e) => {
      if (!hasFiles(e)) return;
      reset();
      if (e.defaultPrevented) return; // a Studio drop zone took it
      e.preventDefault();
      const files = Array.from(e.dataTransfer.files || []);
      const images = files.filter((f) => kindOf(f) === 'image');
      const videos = files.filter((f) => kindOf(f) === 'video');
      if (!images.length && !videos.length) { notify(`Nothing to add: ${plural(files.length, 'file')} that are not images or videos`, 'warn'); return; }
      if (files.length > images.length + videos.length) notify(`${plural(files.length - images.length - videos.length, 'file')} ignored (not an image or video)`, 'info');
      setPending({ images, videos });
    };
    window.addEventListener('dragenter', onEnter);
    window.addEventListener('dragover', onOver);
    window.addEventListener('dragleave', onLeave);
    window.addEventListener('drop', onDrop);
    window.addEventListener('dragend', reset);
    return () => {
      window.removeEventListener('dragenter', onEnter); window.removeEventListener('dragover', onOver);
      window.removeEventListener('dragleave', onLeave); window.removeEventListener('drop', onDrop); window.removeEventListener('dragend', reset);
    };
  }, [disabled]);

  const choose = (as) => {
    if (!pending) return;
    const { images, videos } = pending;
    setPending(null);
    if (as === 'source') useStudio.getState().addSources(images);
    else useStudio.getState().addTargets([...videos, ...images]);
  };

  useEffect(() => {
    if (!pending) return undefined;
    chooser.current?.querySelector('[data-suggested="true"]')?.focus();
    const onKey = (e) => {
      if (e.key === 'Escape') { e.preventDefault(); setPending(null); }
      else if (e.key.toLowerCase() === 's' && pending.images.length) choose('source');
      else if (e.key.toLowerCase() === 't') choose('target');
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [pending]); // eslint-disable-line react-hooks/exhaustive-deps

  if (disabled) return null;
  if (pending) {
    const { images, videos } = pending;
    const suggest = videos.length ? 'target' : 'source';
    return (
      <div className="sh-scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) setPending(null); }}>
        <div ref={chooser} className="panel sh-drop-card" role="dialog" aria-modal="true" aria-label="Add dropped files" data-testid="drop-chooser">
          <div className="flex items-start gap-3">
            <UploadCloud size={20} className="mt-0.5 text-[var(--accent-2)]" aria-hidden="true" />
            <div className="min-w-0 flex-1">
              <h2 className="text-[14px] font-semibold">Add {[images.length && plural(images.length, 'image'), videos.length && plural(videos.length, 'video')].filter(Boolean).join(' and ')}</h2>
              <p className="text-[12px] text-[var(--fg-dim)]">Source faces go into the cast; target media is what you swap onto.</p>
            </div>
            <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Cancel" onClick={() => setPending(null)}><X size={15} /></button>
          </div>
          <div className="mt-4 grid grid-cols-2 gap-2">
            <button type="button" className={`btn ${suggest === 'source' ? 'btn-primary' : ''}`} disabled={!images.length} data-suggested={suggest === 'source'} onClick={() => choose('source')} data-testid="drop-as-source">
              <ImagePlus size={15} /> As source <kbd className="sh-kbd">S</kbd>
            </button>
            <button type="button" className={`btn ${suggest === 'target' ? 'btn-primary' : ''}`} data-suggested={suggest === 'target'} onClick={() => choose('target')} data-testid="drop-as-target">
              <Film size={15} /> As target <kbd className="sh-kbd">T</kbd>
            </button>
          </div>
          {!images.length && <p className="mt-2 text-[11.5px] text-[var(--fg-faint)]">Videos cannot be source faces.</p>}
        </div>
      </div>
    );
  }
  if (!dragging) return null;
  return (
    <div className="sh-drop-cue" aria-hidden="true" data-testid="drop-cue">
      <div className="sh-drop-cue-card">
        <UploadCloud size={28} />
        <b>Drop to add as source / target</b>
        <span>Images and videos; you choose which on drop</span>
      </div>
    </div>
  );
}
