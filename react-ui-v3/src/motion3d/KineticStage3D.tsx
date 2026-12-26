import { useEffect, useRef, useState } from 'react';
import {
  AmbientLight, Color, DirectionalLight, DoubleSide, GridHelper, Group, LineBasicMaterial, LineSegments,
  Mesh, MeshPhysicalMaterial, MeshStandardMaterial, PerspectiveCamera, PointLight, Scene,
  WebGLRenderer,
} from 'three';
import type { KineticStageProps } from '@state/contracts';
import { transientStore, setTransient } from '@state/transientStore';
import { governedLoop, motionStore, stillBecause } from './motionGovernor';
import { createLandmarkTicks, createMachinedHeadGeometry, createMeasuredWireframe, createWitnessMark } from './headGeometry';
import './motion3d.css';

export default function KineticStage3D({ phase, className }: KineticStageProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const phaseRef = useRef(phase);
  const [message, setMessage] = useState<string | null>(null);
  const [still, setStill] = useState(() => stillBecause(motionStore.getState()));
  useEffect(() => { phaseRef.current = phase; }, [phase]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let renderer: WebGLRenderer;
    try {
      renderer = new WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'low-power' });
    } catch {
      queueMicrotask(() => setMessage('This stage needs WebGL. Enable WebGL in the browser to view the head.'));
      return;
    }
    const scene = new Scene();
    scene.background = new Color(getComputedStyle(host).getPropertyValue('--well').trim());
    const camera = new PerspectiveCamera(31, 1, 0.1, 30);
    camera.position.set(0, 0.04, 3.55);
    const head = new Group();
    scene.add(head);
    const faceGeometry = createMachinedHeadGeometry();
    const metal = new MeshPhysicalMaterial({
      color: new Color(getComputedStyle(host).getPropertyValue('--raised').trim()),
      metalness: 0.72,
      roughness: 0.34,
      clearcoat: 0.4,
      clearcoatRoughness: 0.32,
    });
    const face = new Mesh(faceGeometry, metal);
    head.add(face);
    const wire = new LineSegments(createMeasuredWireframe(faceGeometry), new LineBasicMaterial({
      color: new Color(getComputedStyle(host).getPropertyValue('--text-3').trim()),
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
    }));
    wire.scale.setScalar(1.0015);
    head.add(wire);
    const tickGeometry = createLandmarkTicks();
    const tickLines = new LineSegments(tickGeometry, new LineBasicMaterial({
      color: new Color(getComputedStyle(host).getPropertyValue('--line-strong').trim()),
      transparent: true,
      opacity: 0.9,
    }));
    head.add(tickLines);
    const witnessGeometry = createWitnessMark();
    const witness = new Mesh(witnessGeometry, new MeshStandardMaterial({
      color: new Color(getComputedStyle(host).getPropertyValue('--engrave').trim()),
      metalness: 0.55,
      roughness: 0.3,
      side: DoubleSide,
    }));
    head.add(witness);

    scene.add(new AmbientLight(0xffffff, 0.62));
    const key = new DirectionalLight(0xc9c9c2, 2.1);
    key.position.set(-3.2, 2.6, 3.5);
    scene.add(key);
    const fill = new DirectionalLight(0x8d9294, 0.8);
    fill.position.set(2.8, 0.8, 1.2);
    scene.add(fill);
    const lamp = new PointLight(0xffffff, 2.2, 7, 1.8);
    lamp.position.set(1.0, 1.2, 2.4);
    scene.add(lamp);

    const grid = new GridHelper(5.6, 48,
      new Color(getComputedStyle(host).getPropertyValue('--line-strong').trim()),
      new Color(getComputedStyle(host).getPropertyValue('--line').trim()));
    grid.position.set(0, -1.16, -0.4);
    scene.add(grid);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, motionStore.getState().tier === 'cinematic' ? 2 : 1));
    renderer.setSize(Math.max(1, host.clientWidth), Math.max(1, host.clientHeight), false);
    renderer.outputColorSpace = 'srgb';
    renderer.domElement.className = 'kinetic-stage__canvas';
    renderer.domElement.setAttribute('aria-hidden', 'true');
    host.append(renderer.domElement);
    let contextLost = false;
    let stopLoop: (() => void) | null = null;
    const renderStill = () => { if (!contextLost) renderer.render(scene, camera); };
    const resize = new ResizeObserver(([entry]) => {
      camera.aspect = Math.max(1, entry.contentRect.width) / Math.max(1, entry.contentRect.height);
      camera.updateProjectionMatrix();
      renderer.setSize(Math.max(1, entry.contentRect.width), Math.max(1, entry.contentRect.height), false);
      renderStill();
    });
    resize.observe(host);

    const onLost = (event: Event) => {
      event.preventDefault();
      contextLost = true;
      stopLoop?.();
      setMessage('WebGL was reset. Reopen this inspector to create a new 3D context.');
    };
    renderer.domElement.addEventListener('webglcontextlost', onLost);
    const onPointerMove = (event: PointerEvent) => {
      const rect = host.getBoundingClientRect();
      setTransient({ pointer3D: {
        x: (event.clientX - rect.left) / Math.max(1, rect.width) * 2 - 1,
        y: 1 - (event.clientY - rect.top) / Math.max(1, rect.height) * 2,
      } });
    };
    const onPointerLeave = () => setTransient({ pointer3D: { x: 0, y: 0 } });
    host.addEventListener('pointermove', onPointerMove);
    host.addEventListener('pointerleave', onPointerLeave);

    let parallaxX = 0, parallaxY = 0;
    renderStill();
    stopLoop = governedLoop((_dt, now) => {
      if (contextLost) return;
      const pointer = transientStore.getState().pointer3D;
      parallaxX += (pointer.x - parallaxX) * 0.045;
      parallaxY += (pointer.y - parallaxY) * 0.045;
      const stagePhase = phaseRef.current;
      const drift = stagePhase === 'working' ? 0.00024 : stagePhase === 'ready' ? 0.00012 : 0.00007;
      head.rotation.y = Math.sin(now * drift) * 0.11 + parallaxX * 0.13;
      head.rotation.x = Math.sin(now * drift * 0.63) * 0.035 - parallaxY * 0.075;
      lamp.position.set(1 + parallaxX * 1.45, 1.15 + parallaxY * 1.2, 2.35);
      lamp.intensity = stagePhase === 'working' ? 2.8 : stagePhase === 'ready' ? 2.3 : 1.8;
      grid.position.z = -0.4 + ((now * drift * 0.3) % 0.24);
      renderStill();
    });
    const offMotion = motionStore.subscribe((state, previous) => {
      setStill(stillBecause(state));
      if (state.tier !== previous.tier) {
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, state.tier === 'cinematic' ? 2 : 1));
        renderer.setSize(Math.max(1, host.clientWidth), Math.max(1, host.clientHeight), false);
        renderStill();
      }
    });

    return () => {
      stopLoop?.();
      offMotion();
      resize.disconnect();
      renderer.domElement.removeEventListener('webglcontextlost', onLost);
      host.removeEventListener('pointermove', onPointerMove);
      host.removeEventListener('pointerleave', onPointerLeave);
      faceGeometry.dispose();
      metal.dispose();
      wire.geometry.dispose();
      (wire.material as LineBasicMaterial).dispose();
      tickGeometry.dispose();
      (tickLines.material as LineBasicMaterial).dispose();
      witnessGeometry.dispose();
      (witness.material as MeshStandardMaterial).dispose();
      grid.geometry.dispose();
      (grid.material as LineBasicMaterial).dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, []);

  return <div ref={hostRef} className={`kinetic-stage ${className || ''}`} data-testid="KineticStage3D" aria-label="Machined 3D head preview">
    {message && <div className="kinetic-stage__fallback" role="status">{message}</div>}
    {!message && still && <div className="kinetic-stage__still" role="status">{still}</div>}
  </div>;
}
