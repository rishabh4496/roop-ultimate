import { useEffect, useRef } from 'react';
import { useViewport } from '@viewport/viewportContext';
import { countRender } from '@state/renderCounter';
import type { RotoProps } from '@state/contracts';
import { RotoController } from './RotoController';
import './roto.css';

export default function RotoCanvas(props: RotoProps) {
  countRender('RotoCanvas');
  const viewport = useViewport();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const controllerRef = useRef<RotoController | null>(null);
  const propsRef = useRef(props);
  const viewportRef = useRef(viewport);
  useEffect(() => {
    if (!canvasRef.current) return undefined;
    const controller = new RotoController(canvasRef.current, propsRef.current, viewportRef.current);
    controllerRef.current = controller;
    return () => { controller.destroy(); controllerRef.current = null; };
  }, []);
  useEffect(() => { propsRef.current = props; viewportRef.current = viewport; }, [props, viewport]);
  useEffect(() => { controllerRef.current?.update(props, viewport); }, [props, viewport]);
  return <canvas ref={canvasRef} className="roto-canvas" data-testid="RotoCanvas" tabIndex={0} role="img" aria-label="Roto zone editor. Select a zone, then use arrow keys to nudge its selected vertex. Delete removes the selected vertex or zone; Enter closes a draft; Escape cancels it." />;
}
