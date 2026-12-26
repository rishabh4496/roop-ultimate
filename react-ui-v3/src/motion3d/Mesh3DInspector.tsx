import { useEffect, useRef, useState } from 'react';
import {
  AmbientLight, BufferGeometry, Color, DirectionalLight, Float32BufferAttribute, Group,
  LineBasicMaterial, LineSegments, Mesh, MeshNormalMaterial, MeshPhysicalMaterial,
  PerspectiveCamera, Points, PointsMaterial, Scene, ShaderMaterial, Vector3, WebGLRenderer,
} from 'three';
import { getJSON } from '@engine/api';
import type { MeshInspectorProps, MeshPreview } from '@state/contracts';
import './motion3d.css';

type MaterialMode = 'clay' | 'wire' | 'normals' | 'relit';

function isVec3List(value: unknown): value is [number, number, number][] {
  return Array.isArray(value) && value.every((entry) => Array.isArray(entry) && entry.length === 3 && entry.every((axis) => typeof axis === 'number' && Number.isFinite(axis)));
}

function isMeshPreview(value: unknown): value is MeshPreview {
  if (!value || typeof value !== 'object') return false;
  const data = value as Record<string, unknown>;
  const vertices = data.vertices;
  const faces = data.faces;
  const normals = data.normals;
  if (!isVec3List(vertices) || !isVec3List(faces) || !isVec3List(normals) ||
      vertices.length < 3 || normals.length !== vertices.length ||
      !faces.every((face) => face.every((index) => Number.isInteger(index) && index >= 0 && index < vertices.length))) return false;
  return isVec3List(data.landmarks3d) && data.landmarks3d.length === 68 &&
    Array.isArray(data.shCoeffs) && data.shCoeffs.every((coefficient) => typeof coefficient === 'number' && Number.isFinite(coefficient)) &&
    typeof data.sourceHash === 'string' && (data.mode === 'live' || data.mode === 'fallback');
}

function relightMaterial(coefficients: readonly number[]): ShaderMaterial {
  const values = Array.from({ length: 9 }, (_, index) => {
    const offset = coefficients.length >= 27 ? index * 3 : index;
    return new Vector3(
      coefficients[offset] ?? 0,
      coefficients[offset + (coefficients.length >= 27 ? 1 : 0)] ?? 0,
      coefficients[offset + (coefficients.length >= 27 ? 2 : 0)] ?? 0,
    );
  });
  return new ShaderMaterial({
    uniforms: { sh: { value: values } },
    vertexShader: 'varying vec3 v_normal; void main(){ v_normal = normalize(normalMatrix * normal); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }',
    fragmentShader: `
      uniform vec3 sh[9]; varying vec3 v_normal;
      void main(){
        vec3 n = normalize(v_normal);
        vec3 light = sh[0] * 0.282095 + sh[1] * (0.488603*n.y) + sh[2] * (0.488603*n.z) + sh[3] * (0.488603*n.x)
          + sh[4] * (1.092548*n.x*n.y) + sh[5] * (1.092548*n.y*n.z) + sh[6] * (0.315392*(3.0*n.z*n.z-1.0))
          + sh[7] * (1.092548*n.x*n.z) + sh[8] * (0.546274*(n.x*n.x-n.y*n.y));
        gl_FragColor = vec4(max(light, vec3(0.08)), 1.0);
      }`,
  });
}

function makeAxes(color: Color): LineSegments {
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute([
    0, 0, 0, 0.72, 0, 0,
    0, 0, 0, 0, 0.72, 0,
    0, 0, 0, 0, 0, 0.72,
  ], 3));
  return new LineSegments(geometry, new LineBasicMaterial({ color, transparent: true, opacity: 0.7 }));
}

export default function Mesh3DInspector({ onClose }: MeshInspectorProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const drawRef = useRef<(() => void) | null>(null);
  const rotation = useRef({ yaw: 0, pitch: 0, roll: 0, distance: 3.6 });
  const dragging = useRef<{ id: number; x: number; y: number } | null>(null);
  const outputRef = useRef<HTMLOutputElement>(null);
  const [mesh, setMesh] = useState<MeshPreview | null>(null);
  const [materialMode, setMaterialMode] = useState<MaterialMode>('clay');
  const [showLandmarks, setShowLandmarks] = useState(true);
  const materialModeRef = useRef(materialMode);
  const showLandmarksRef = useRef(showLandmarks);
  const [status, setStatus] = useState('Loading mesh preview');
  const [webglError, setWebglError] = useState<string | null>(null);

  useEffect(() => {
    const abort = new AbortController();
    void (async () => {
      try {
        const payload: unknown = await getJSON('/api/v2/engine3d/mesh-preview', { signal: abort.signal });
        if (!isMeshPreview(payload)) throw new Error('The mesh preview response did not match the UI contract');
        if (!abort.signal.aborted) { setMesh(payload); setStatus(''); }
      } catch (error) {
        if (!abort.signal.aborted) setStatus(error instanceof Error ? `Mesh preview unavailable: ${error.message}` : 'Mesh preview unavailable');
      }
    })();
    return () => abort.abort();
  }, []);

  useEffect(() => {
    materialModeRef.current = materialMode;
    showLandmarksRef.current = showLandmarks;
    drawRef.current?.();
  }, [materialMode, showLandmarks]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const host = canvas?.parentElement;
    if (!canvas || !host || !mesh) return;
    let renderer: WebGLRenderer;
    try {
      renderer = new WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: 'low-power' });
    } catch {
      queueMicrotask(() => setWebglError('This mesh inspector needs WebGL. Enable WebGL in the browser to orbit the mesh.'));
      return;
    }
    const palette = getComputedStyle(host);
    const scene = new Scene();
    scene.background = new Color(palette.getPropertyValue('--well').trim());
    const camera = new PerspectiveCamera(33, 1, 0.1, 30);
    camera.position.set(0, 0.05, rotation.current.distance);
    const head = new Group();
    scene.add(head);

    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute(mesh.vertices.flat(), 3));
    geometry.setAttribute('normal', new Float32BufferAttribute(mesh.normals.flat(), 3));
    geometry.setIndex(mesh.faces.flat());
    geometry.computeBoundingSphere();
    const clay = new MeshPhysicalMaterial({ color: new Color(palette.getPropertyValue('--text-3').trim()), roughness: 0.66, metalness: 0.16, clearcoat: 0.22 });
    const wire = new MeshPhysicalMaterial({ color: new Color(palette.getPropertyValue('--text-3').trim()), roughness: 0.6, metalness: 0.22, wireframe: true });
    const normals = new MeshNormalMaterial();
    const relit = relightMaterial(mesh.shCoeffs);
    const face: Mesh<BufferGeometry, MeshPhysicalMaterial | MeshNormalMaterial | ShaderMaterial> = new Mesh(geometry, clay);
    head.add(face);
    const landmarkGeometry = new BufferGeometry();
    landmarkGeometry.setAttribute('position', new Float32BufferAttribute(mesh.landmarks3d.map(([x, y, z]) => [x, y, z + 0.008]).flat(), 3));
    const landmarks = new Points(landmarkGeometry, new PointsMaterial({ color: new Color(palette.getPropertyValue('--text-2').trim()), size: 0.024, sizeAttenuation: true }));
    head.add(landmarks);
    const axes = makeAxes(new Color(palette.getPropertyValue('--line-strong').trim()));
    scene.add(axes);
    scene.add(new AmbientLight(0xffffff, 0.76));
    const key = new DirectionalLight(0xd6d5ce, 2.0);
    key.position.set(-2.4, 2.0, 3.4);
    scene.add(key);
    const fill = new DirectionalLight(0x929596, 0.72);
    fill.position.set(2.4, 0.9, -0.5);
    scene.add(fill);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.outputColorSpace = 'srgb';
    const draw = () => {
      const state = rotation.current;
      head.rotation.set(state.pitch, state.yaw, state.roll);
      camera.position.z = state.distance;
      const currentMode = materialModeRef.current;
      face.material = currentMode === 'wire' ? wire : currentMode === 'normals' ? normals : currentMode === 'relit' ? relit : clay;
      landmarks.visible = showLandmarksRef.current;
      const width = Math.max(1, host.clientWidth), height = Math.max(1, host.clientHeight);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height, false);
      renderer.render(scene, camera);
      if (outputRef.current) outputRef.current.textContent = `Yaw ${state.yaw.toFixed(2)} · Pitch ${state.pitch.toFixed(2)} · Roll ${state.roll.toFixed(2)}`;
    };
    drawRef.current = draw;
    draw();
    const resize = new ResizeObserver(draw);
    resize.observe(host);
    const onLost = (event: Event) => { event.preventDefault(); setWebglError('WebGL was reset. Reopen the inspector to create a new mesh context.'); };
    canvas.addEventListener('webglcontextlost', onLost);

    return () => {
      drawRef.current = null;
      resize.disconnect();
      canvas.removeEventListener('webglcontextlost', onLost);
      renderer.dispose();
      renderer.forceContextLoss();
      geometry.dispose();
      clay.dispose();
      wire.dispose();
      normals.dispose();
      relit.dispose();
      landmarkGeometry.dispose();
      (landmarks.material as PointsMaterial).dispose();
      axes.geometry.dispose();
      (axes.material as LineBasicMaterial).dispose();
    };
  }, [mesh]);

  const setMode = (mode: MaterialMode) => { setMaterialMode(mode); };
  const orbit = (dx: number, dy: number) => {
    rotation.current.yaw += dx;
    rotation.current.pitch = Math.max(-1.35, Math.min(1.35, rotation.current.pitch + dy));
    drawRef.current?.();
  };
  const onWheel = (event: React.WheelEvent<HTMLCanvasElement>) => {
    event.preventDefault();
    rotation.current.distance = Math.max(1.7, Math.min(8, rotation.current.distance * Math.exp(event.deltaY * 0.001)));
    drawRef.current?.();
  };
  const onKeyDown = (event: React.KeyboardEvent<HTMLCanvasElement>) => {
    const step = event.shiftKey ? 0.14 : 0.06;
    if (event.key === 'ArrowLeft') { event.preventDefault(); orbit(-step, 0); }
    else if (event.key === 'ArrowRight') { event.preventDefault(); orbit(step, 0); }
    else if (event.key === 'ArrowUp') { event.preventDefault(); orbit(0, -step); }
    else if (event.key === 'ArrowDown') { event.preventDefault(); orbit(0, step); }
    else if (event.key.toLowerCase() === 'q') { event.preventDefault(); rotation.current.roll -= step; drawRef.current?.(); }
    else if (event.key.toLowerCase() === 'e') { event.preventDefault(); rotation.current.roll += step; drawRef.current?.(); }
  };

  return <section className="mesh-inspector" data-testid="Mesh3DInspector" aria-label="3D mesh inspector">
    <header className="mesh-inspector__header">
      <span className="mesh-inspector__title">Mesh inspector</span>
      <div className="mesh-inspector__controls" role="group" aria-label="Mesh shading">
        {(['clay', 'wire', 'normals', 'relit'] as const).map((mode) => <button key={mode} type="button" aria-pressed={materialMode === mode} onClick={() => setMode(mode)}>{mode}</button>)}
        <button type="button" aria-pressed={showLandmarks} onClick={() => setShowLandmarks((value) => !value)}>Landmarks</button>
        {onClose && <button type="button" aria-label="Close mesh inspector" onClick={onClose}>Close</button>}
      </div>
    </header>
    <div className="mesh-inspector__body">
      {!mesh && <div className="mesh-inspector__loading" role={status.startsWith('Mesh preview unavailable') ? 'alert' : 'status'}>{status}</div>}
      {mesh && <>
        <canvas ref={canvasRef} className="mesh-inspector__canvas" tabIndex={0} aria-label="3D head mesh. Drag to orbit, use arrow keys to rotate, and scroll to zoom." onWheel={onWheel} onKeyDown={onKeyDown}
          onPointerDown={(event) => { if (event.button !== 0) return; dragging.current = { id: event.pointerId, x: event.clientX, y: event.clientY }; event.currentTarget.setPointerCapture(event.pointerId); }}
          onPointerMove={(event) => { const active = dragging.current; if (!active || active.id !== event.pointerId) return; orbit((event.clientX - active.x) * 0.007, (event.clientY - active.y) * 0.007); active.x = event.clientX; active.y = event.clientY; }}
          onPointerUp={(event) => { if (dragging.current?.id === event.pointerId) dragging.current = null; }}
          onPointerCancel={(event) => { if (dragging.current?.id === event.pointerId) dragging.current = null; }} />
        <div className="mesh-inspector__axes" aria-label="Yaw pitch and roll axes">Yaw ↻ · Pitch ↕ · Roll ⟳<output ref={outputRef} /></div>
        <div className="mesh-inspector__message" role="status">{mesh.mode === 'fallback' ? 'Built-in fallback head · no published live 3DMM state' : 'Live 3DMM mesh'} · {mesh.sourceHash.slice(0, 12)}</div>
      </>}
      {webglError && <div className="mesh-inspector__loading" role="status">{webglError}</div>}
    </div>
    <footer className="mesh-inspector__footer"><span>Drag to orbit · wheel to zoom · arrows to rotate · Q / E roll</span><span>{mesh ? `${mesh.faces.length.toLocaleString()} triangles · 68 landmarks` : '—'}</span></footer>
  </section>;
}
