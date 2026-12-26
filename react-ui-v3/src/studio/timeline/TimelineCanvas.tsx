import { useEffect, useRef } from 'react';
import { countRender } from '@state/renderCounter';
import { transientStore } from '@state/transientStore';
import type { TimelineProps } from '@state/contracts';
import { frameTimecode, TimelineController } from './TimelineController';
import './timeline.css';

export default function TimelineCanvas(props: TimelineProps) {
  countRender('TimelineCanvas');
  const rootRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const sliderRef = useRef<HTMLDivElement>(null);
  const controllerRef = useRef<TimelineController | null>(null);
  const propsRef = useRef(props);

  useEffect(() => {
    if (!rootRef.current || !canvasRef.current) return undefined;
    const controller = new TimelineController(canvasRef.current, propsRef.current, rootRef.current, sliderRef.current);
    controllerRef.current = controller;
    return () => { controller.destroy(); controllerRef.current = null; };
  }, []);
  useEffect(() => { propsRef.current = props; }, [props]);
  useEffect(() => { controllerRef.current?.update(props); }, [props]);

  const frame = transientStore.getState().playheadFrame;
  const format = (n: number) => `Frame ${n}, ${frameTimecode(n, props.fps)}`;
  const nudgeRange = (which: 'in' | 'out', delta: number) => {
    const [start, end] = props.range;
    const next = which === 'in' ? [Math.min(Math.max(1, start + delta), end), end] as [number, number]
      : [start, Math.max(start, Math.min(Math.max(1, props.frames), end + delta))] as [number, number];
    props.onRange(next);
  };
  return (
    <section className="timeline-panel" data-testid="TimelineCanvas" aria-label="Clip timeline">
      <div className="timeline-canvas-wrap" ref={rootRef}>
        <canvas ref={canvasRef} className="timeline-canvas" style={{ height: Math.max(224, Math.min(400, 136 + props.lanes.length * 21)) }} aria-hidden="true" />
        <div
          ref={sliderRef}
          className="timeline-slider"
          role="slider"
          tabIndex={0}
          aria-label="Timeline playhead"
          aria-describedby="timeline-summary"
          aria-valuemin={props.frames > 0 ? 1 : 0}
          aria-valuemax={Math.max(0, props.frames)}
          aria-valuenow={frame}
          aria-valuetext={props.frames > 0 ? format(frame) : 'No frames'}
        />
        <span className="timeline-summary" id="timeline-summary">
          {props.frames > 0 ? `${props.frames} frames at ${props.fps > 0 ? `${props.fps} frames per second` : 'unknown frame rate'}. In ${props.range[0]}, out ${props.range[1]}.` : 'No frames in this clip.'}
        </span>
      </div>
      <div className="timeline-keyboard" aria-label="Timeline markers and range controls">
        <button type="button" aria-label={`Set in point to frame ${frame}`} onClick={() => nudgeRange('in', transientStore.getState().playheadFrame - props.range[0])} onKeyDown={(event) => {
          if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') { event.preventDefault(); nudgeRange('in', event.key === 'ArrowLeft' ? -1 : 1); }
        }}>In point</button>
        <button type="button" aria-label={`Set out point to frame ${frame}`} onClick={() => nudgeRange('out', transientStore.getState().playheadFrame - props.range[1])} onKeyDown={(event) => {
          if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') { event.preventDefault(); nudgeRange('out', event.key === 'ArrowLeft' ? -1 : 1); }
        }}>Out point</button>
        {props.markers.map((marker) => (
          <button key={`marker-${marker.id}`} type="button" aria-label={`${marker.kind} marker ${marker.label}, frame ${marker.frame}`} onClick={() => props.onSeek(marker.frame)}>
            {marker.label}
          </button>
        ))}
        {props.keyframes.map((key) => (
          <button key={`key-${key.id}`} type="button" aria-label={`Keyframe${key.label ? ` ${key.label}` : ''}, frame ${key.frame}`} onClick={() => props.onSeek(key.frame)} onKeyDown={(event) => {
            if (!props.onMoveKeyframe || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
            event.preventDefault(); props.onMoveKeyframe(key.id, Math.max(1, Math.min(props.frames, key.frame + (event.key === 'ArrowLeft' ? -1 : 1))));
          }}>Keyframe {key.frame}</button>
        ))}
      </div>
    </section>
  );
}
