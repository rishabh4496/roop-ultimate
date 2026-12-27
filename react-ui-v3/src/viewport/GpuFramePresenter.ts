import type { Point, Rect, ViewTransform } from './ViewportController';

export type CanvasViewMode = 'single' | 'compare' | 'quad';
export type CompareStyle = 'wipe' | 'blend' | 'diff';
export type ViewBackdrop = 'void' | 'black' | 'grey' | 'checker';
export interface PresenterOptions extends ViewTransform {
  mode: CanvasViewMode;
  wipeRatio: number;
  compareStyle?: CompareStyle;
  blendPct?: number;
  wipeOrientation?: 'vertical' | 'horizontal';
  backdrop?: ViewBackdrop;
  singleSlot?: 0 | 1;
}

type Backend = 'webgpu' | 'webgl2' | '2d';

const vertexWGSL = `
struct Params { viewportImage: vec4f, transform: vec4f, mode: vec4u, extra: vec4f };
@group(0) @binding(0) var tex0: texture_2d<f32>;
@group(0) @binding(1) var tex1: texture_2d<f32>;
@group(0) @binding(2) var tex2: texture_2d<f32>;
@group(0) @binding(3) var tex3: texture_2d<f32>;
@group(0) @binding(4) var smp: sampler;
@group(0) @binding(5) var<uniform> p: Params;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let xy = array<vec2f, 6>(vec2f(-1,-1), vec2f(1,-1), vec2f(-1,1), vec2f(-1,1), vec2f(1,-1), vec2f(1,1));
  return vec4f(xy[i], 0, 1);
}
// Explicit level: plain textureSample is a compile error behind these per-pixel branches.
fn sampleImage(which: u32, uv: vec2f) -> vec4f {
  if (which == 0u) { return textureSampleLevel(tex0, smp, uv, 0); }
  if (which == 1u) { return textureSampleLevel(tex1, smp, uv, 0); }
  if (which == 2u) { return textureSampleLevel(tex2, smp, uv, 0); }
  return textureSampleLevel(tex3, smp, uv, 0);
}
fn background(pos: vec2f) -> vec4f {
  if (p.mode.z == 1u) { return vec4f(0, 0, 0, 1); }
  if (p.mode.z == 2u) { return vec4f(0.24, 0.24, 0.25, 1); }
  if (p.mode.z == 3u) {
    let cell = (u32(pos.x / 16) + u32(pos.y / 16)) % 2u;
    return select(vec4f(0.10, 0.10, 0.11, 1), vec4f(0.18, 0.18, 0.19, 1), cell == 1u);
  }
  return vec4f(0.039, 0.039, 0.043, 1);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let view = p.viewportImage.xy;
  let image = max(p.viewportImage.zw, vec2f(1, 1));
  let zoom = p.transform.x;
  let pan = p.transform.zw;
  let quad = p.mode.x == 2u;
  var origin = vec2f(0, 0);
  var cellSize = view;
  var which = 0u;
  if (quad) {
    cellSize = view * 0.5;
    let col = min(u32(pos.x / cellSize.x), 1u);
    let row = min(u32(pos.y / cellSize.y), 1u);
    which = row * 2u + col;
    origin = vec2f(f32(col) * cellSize.x, f32(row) * cellSize.y);
  }
  let scale = min(cellSize.x / image.x, cellSize.y / image.y) * zoom;
  let centre = origin + cellSize * 0.5 + pan;
  let local = (pos.xy - centre + image * scale * 0.5) / (image * scale);
  if (any(local < vec2f(0, 0)) || any(local > vec2f(1, 1))) { return background(pos.xy); }
  if (p.mode.x == 1u && p.mode.w == 0u) {
    let coordinate = select(pos.x / view.x, pos.y / view.y, p.extra.y > 0.5);
    which = select(1u, 0u, coordinate < p.transform.y);
  }
  if ((p.mode.y & (1u << which)) == 0u) { return background(pos.xy); }
  if (p.mode.x == 1u && p.mode.w == 1u && (p.mode.y & 3u) == 3u) {
    return mix(sampleImage(0u, local), sampleImage(1u, local), p.extra.x);
  }
  if (p.mode.x == 1u && p.mode.w == 2u && (p.mode.y & 3u) == 3u) {
    let difference = abs(sampleImage(0u, local).rgb - sampleImage(1u, local).rgb);
    return vec4f(clamp(difference * 4.0, vec3f(0), vec3f(1)), 1);
  }
  if (p.mode.x == 0u && p.extra.z > 0.5) { which = 1u; }
  return sampleImage(which, local);
}
`;

const glVertex = `#version 300 es
out vec2 v_pos;
void main() {
  vec2 p = vec2((gl_VertexID == 1 || gl_VertexID == 2) ? 1.0 : -1.0,
                (gl_VertexID >= 2) ? 1.0 : -1.0);
  v_pos = p;
  gl_Position = vec4(p, 0.0, 1.0);
}`;
const glFragment = `#version 300 es
precision highp float;
in vec2 v_pos;
out vec4 outColor;
uniform sampler2D u_tex[4];
uniform vec2 u_view;
uniform vec2 u_image;
uniform vec2 u_pan;
uniform float u_zoom;
uniform float u_wipe;
uniform float u_blend;
uniform int u_orient;
uniform int u_style;
uniform int u_backdrop;
uniform int u_slot;
uniform int u_mode;
uniform int u_mask;
// GLSL ES 3.00 only indexes a sampler array with a constant.
vec4 sampleImage(int which, vec2 uv) {
  vec2 at = vec2(uv.x, 1.0 - uv.y);
  if (which == 0) return textureLod(u_tex[0], at, 0.0);
  if (which == 1) return textureLod(u_tex[1], at, 0.0);
  if (which == 2) return textureLod(u_tex[2], at, 0.0);
  return textureLod(u_tex[3], at, 0.0);
}
void main() {
  vec2 pos = vec2((v_pos.x + 1.0) * 0.5 * u_view.x, (1.0 - v_pos.y) * 0.5 * u_view.y);
  vec2 cell = u_mode == 2 ? u_view * 0.5 : u_view;
  vec2 origin = vec2(0.0);
  int which = 0;
  if (u_mode == 2) {
    int col = pos.x >= cell.x ? 1 : 0;
    int row = pos.y >= cell.y ? 1 : 0;
    which = row * 2 + col;
    origin = vec2(float(col) * cell.x, float(row) * cell.y);
  }
  float scale = min(cell.x / u_image.x, cell.y / u_image.y) * u_zoom;
  vec2 uv = (pos - (origin + cell * 0.5 + u_pan) + u_image * scale * 0.5) / (u_image * scale);
  vec4 bg = u_backdrop == 1 ? vec4(0,0,0,1) : u_backdrop == 2 ? vec4(0.24,0.24,0.25,1) : vec4(0.039,0.039,0.043,1);
  if (u_backdrop == 3) { float c = mod(floor(pos.x/16.0)+floor(pos.y/16.0),2.0); bg = mix(vec4(0.10,0.10,0.11,1),vec4(0.18,0.18,0.19,1),c); }
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) { outColor = bg; return; }
  if (u_mode == 1 && u_style == 0) which = (u_orient == 0 ? pos.x / u_view.x : pos.y / u_view.y) < u_wipe ? 0 : 1;
  if ((u_mask & (1 << which)) == 0) { outColor = bg; return; }
  if (u_mode == 1 && u_style == 1 && (u_mask & 3) == 3) { outColor = mix(sampleImage(0, uv), sampleImage(1, uv), u_blend); return; }
  if (u_mode == 1 && u_style == 2 && (u_mask & 3) == 3) { vec3 d = abs(sampleImage(0, uv).rgb - sampleImage(1, uv).rgb); outColor = vec4(clamp(d*4.0,0.0,1.0),1.0); return; }
  if (u_mode == 0) which = u_slot;
  outColor = sampleImage(which, uv);
}`;

function createCanvas(host: HTMLElement, previous?: HTMLCanvasElement): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.className = previous?.className || 'viewport__canvas';
  canvas.setAttribute('aria-hidden', 'true');
  canvas.style.cssText = previous?.style.cssText || 'display:block;width:100%;height:100%;';
  if (previous?.parentElement) previous.replaceWith(canvas);
  else host.append(canvas);
  return canvas;
}

function bitmapCanvas(bitmap: ImageBitmap): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  // Held in main memory: a graphics driver reset empties a GPU canvas, and the fallback redraws from this copy.
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('2D canvas is unavailable');
  context.drawImage(bitmap, 0, 0);
  return canvas;
}

function shader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const value = gl.createShader(type);
  if (!value) throw new Error('WebGL shader allocation failed');
  gl.shaderSource(value, source);
  gl.compileShader(value);
  if (!gl.getShaderParameter(value, gl.COMPILE_STATUS)) {
    const reason = gl.getShaderInfoLog(value) || 'WebGL shader compilation failed';
    gl.deleteShader(value);
    throw new Error(reason);
  }
  return value;
}

/** Texture presenter. A draw consumes and closes every ImageBitmap passed to it. */
export class GpuFramePresenter {
  private canvas: HTMLCanvasElement;
  private backend: Backend | null = null;
  private starting: Promise<void> | null = null;
  private device: GPUDevice | null = null;
  private gpuContext: GPUCanvasContext | null = null;
  private gl: WebGL2RenderingContext | null = null;
  private glProgram: WebGLProgram | null = null;
  private glTextures: WebGLTexture[] = [];
  private gpuTextures: GPUTexture[] = [];
  private gpuUniform: GPUBuffer | null = null;
  private gpuPipeline: GPURenderPipeline | null = null;
  private sources: (HTMLCanvasElement | null)[] = [];
  private textureDirty = true;
  private options: PresenterOptions = { mode: 'single', zoom: 1, pan: { x: 0, y: 0 }, wipeRatio: 0.5 };
  private resizeObserver: ResizeObserver;
  private disposed = false;

  constructor(private readonly host: HTMLElement, private readonly onCanvas?: (canvas: HTMLCanvasElement) => void) {
    this.canvas = createCanvas(host.querySelector('.viewport__picture') ?? host);
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
  }

  get element(): HTMLCanvasElement { return this.canvas; }

  /** The canvas, freshly drawn: a GPU canvas reads back blank once the browser has shown it. Read it in the same task. */
  paintedCanvas(): HTMLCanvasElement {
    void this.render();
    return this.canvas;
  }

  async draw(images: readonly (ImageBitmap | null)[], options: PresenterOptions): Promise<void> {
    try {
      this.sources = images.slice(0, 4).map((image) => (image ? bitmapCanvas(image) : null));
      this.textureDirty = true;
      this.options = options;
      await (this.starting ??= this.initialize(0));
      this.resize();
      await this.render();
    } finally {
      for (const image of images) image?.close();
    }
  }

  update(options: PresenterOptions): void {
    this.options = options;
    void this.render();
  }

  async capturePixels(): Promise<{ width: number; height: number; data: Uint8ClampedArray }> {
    const bitmap = await createImageBitmap(this.paintedCanvas());
    const sample = document.createElement('canvas');
    sample.width = bitmap.width;
    sample.height = bitmap.height;
    const context = sample.getContext('2d', { willReadFrequently: true });
    if (!context) { bitmap.close(); throw new Error('Pixel sampling is unavailable'); }
    context.drawImage(bitmap, 0, 0);
    bitmap.close();
    const pixels = context.getImageData(0, 0, sample.width, sample.height);
    return { width: sample.width, height: sample.height, data: pixels.data };
  }

  async captureSourcePixels(slot: number): Promise<{ width: number; height: number; data: Uint8ClampedArray }> {
    const source = this.sources[slot] ?? this.sources[0];
    if (!source) throw new Error('The requested frame is unavailable');
    const context = source.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Pixel sampling is unavailable');
    const pixels = context.getImageData(0, 0, source.width, source.height);
    return { width: source.width, height: source.height, data: pixels.data };
  }

  dispose(): void {
    this.disposed = true;
    this.resizeObserver.disconnect();
    this.releaseBackend();
    this.sources = [];
    this.textureDirty = true;
    this.canvas.remove();
  }

  private async initialize(start: number): Promise<void> {
    if (this.backend || this.disposed) return;
    if (start <= 0 && 'gpu' in navigator) {
      try {
        const context = this.canvas.getContext('webgpu') as GPUCanvasContext | null;
        const adapter = await navigator.gpu?.requestAdapter();
        if (!context || !adapter) throw new Error('WebGPU unavailable');
        const device = await adapter.requestDevice();
        // WebGPU reports a refused shader, texture or draw here instead of throwing; unheard, the view stays black.
        device.addEventListener('uncapturederror', (event) => {
          console.warn('WebGPU preview failed, using WebGL2:', event.error.message);
          if (this.device === device) void this.advanceBackend(1);
        });
        const format = navigator.gpu.getPreferredCanvasFormat();
        context.configure({ device, format, alphaMode: 'opaque' });
        const pipeline = await device.createRenderPipelineAsync({
          layout: 'auto',
          vertex: { module: device.createShaderModule({ code: vertexWGSL }), entryPoint: 'vs' },
          fragment: { module: device.createShaderModule({ code: vertexWGSL }), entryPoint: 'fs', targets: [{ format }] },
          primitive: { topology: 'triangle-list' },
        });
        // Owned only once it is complete, so a loss or a dispose during start-up cannot start a second fallback.
        if (this.disposed) { device.destroy(); return; }
        this.device = device;
        this.gpuContext = context;
        this.gpuPipeline = pipeline;
        this.gpuUniform = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.backend = 'webgpu';
        void device.lost.then((info) => {
          if (this.device !== device) return;
          console.warn('WebGPU preview lost its device, using WebGL2:', info.message);
          void this.advanceBackend(1);
        });
        this.resize();
        await this.render();
        return;
      } catch (reason) {
        console.warn('WebGPU preview unavailable, using WebGL2:', reason);
        await this.advanceBackend(1);
        return;
      }
    }
    if (start <= 1) {
      try {
        const gl = this.canvas.getContext('webgl2', { alpha: false, antialias: true });
        if (!gl) throw new Error('WebGL2 unavailable');
        const program = gl.createProgram();
        if (!program) throw new Error('WebGL program allocation failed');
        const vertex = shader(gl, gl.VERTEX_SHADER, glVertex);
        const fragment = shader(gl, gl.FRAGMENT_SHADER, glFragment);
        gl.attachShader(program, vertex);
        gl.attachShader(program, fragment);
        gl.linkProgram(program);
        gl.deleteShader(vertex);
        gl.deleteShader(fragment);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) || 'WebGL link failed');
        this.gl = gl;
        this.glProgram = program;
        this.glTextures = Array.from({ length: 4 }, () => {
          const texture = gl.createTexture();
          if (!texture) throw new Error('WebGL texture allocation failed');
          return texture;
        });
        this.backend = 'webgl2';
        this.canvas.addEventListener('webglcontextlost', this.onContextLost, { once: true });
        this.resize();
        await this.render();
        return;
      } catch (reason) {
        console.warn('WebGL2 preview unavailable, using 2D:', reason);
        await this.advanceBackend(2);
        return;
      }
    }
    this.canvas = createCanvas(this.host, this.canvas);
    this.onCanvas?.(this.canvas);
    this.backend = '2d';
    this.resize();
    await this.render();
  }

  private onContextLost = (event: Event): void => {
    event.preventDefault();
    void this.advanceBackend(2);
  };

  private async advanceBackend(next: number): Promise<void> {
    if (this.disposed) return;
    this.releaseBackend();
    this.canvas = createCanvas(this.host, this.canvas);
    this.onCanvas?.(this.canvas);
    this.backend = null;
    await this.initialize(next);
    if (this.backend === '2d') await this.render();
  }

  private resize(): void {
    if (this.disposed) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(this.host.clientWidth * ratio));
    const height = Math.max(1, Math.round(this.host.clientHeight * ratio));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
      if (this.backend === 'webgpu' && this.device && this.gpuContext) {
        this.gpuContext.configure({ device: this.device, format: navigator.gpu.getPreferredCanvasFormat(), alphaMode: 'opaque' });
      }
      void this.render();
    }
  }

  private async render(): Promise<void> {
    if (!this.backend || this.disposed || !this.sources.some(Boolean)) return;
    if (this.backend === 'webgpu') { this.renderWebGpu(); return; }
    if (this.backend === 'webgl2') { this.renderWebGl(); return; }
    this.render2d();
  }

  private renderWebGpu(): void {
    const device = this.device;
    const context = this.gpuContext;
    const pipeline = this.gpuPipeline;
    const uniform = this.gpuUniform;
    if (!device || !context || !pipeline || !uniform) return;
    if (this.textureDirty) {
      this.gpuTextures.forEach((texture) => texture.destroy());
      this.gpuTextures = this.makeSources().map((source) => {
        const width = source.width;
        const height = source.height;
        const texture = device.createTexture({
          size: [width, height], format: 'rgba8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
        });
        device.queue.copyExternalImageToTexture({ source }, { texture }, [width, height]);
        return texture;
      });
      this.textureDirty = false;
    }
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const views = this.gpuTextures.map((texture) => texture.createView());
    const fallback = this.gpuTextures[0].createView();
    while (views.length < 4) views.push(fallback);
    const dims = this.dimensions();
    const data = new ArrayBuffer(64);
    const floats = new Float32Array(data);
    floats.set([this.canvas.width, this.canvas.height, dims.width, dims.height], 0);
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    floats.set([this.options.zoom, this.options.wipeRatio, this.options.pan.x * ratio, this.options.pan.y * ratio], 4);
    const modeWords = new Uint32Array(data, 32, 4);
    modeWords[0] = this.modeWord();
    modeWords[1] = this.slotMask();
    modeWords[2] = ({ void: 0, black: 1, grey: 2, checker: 3 } as const)[this.options.backdrop ?? 'void'];
    modeWords[3] = ({ wipe: 0, blend: 1, diff: 2 } as const)[this.options.compareStyle ?? 'wipe'];
    floats.set([(this.options.blendPct ?? 50) / 100, this.options.wipeOrientation === 'horizontal' ? 1 : 0], 12);
    floats[14] = this.options.singleSlot === 1 ? 1 : 0;
    device.queue.writeBuffer(uniform, 0, data);
    const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: views[0] }, { binding: 1, resource: views[1] },
      { binding: 2, resource: views[2] }, { binding: 3, resource: views[3] },
      { binding: 4, resource: sampler }, { binding: 5, resource: { buffer: uniform } },
    ] });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), clearValue: { r: 0.039, g: 0.039, b: 0.043, a: 1 }, loadOp: 'clear', storeOp: 'store' }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.draw(6);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  private renderWebGl(): void {
    const gl = this.gl;
    const program = this.glProgram;
    if (!gl || !program) return;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(program);
    this.makeSources().forEach((source, index) => {
      const texture = this.glTextures[index];
      gl.activeTexture(gl.TEXTURE0 + index);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      if (this.textureDirty) {
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 1);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      }
      gl.uniform1i(gl.getUniformLocation(program, `u_tex[${index}]`), index);
    });
    this.textureDirty = false;
    const dims = this.dimensions();
    gl.uniform2f(gl.getUniformLocation(program, 'u_view'), this.canvas.width, this.canvas.height);
    gl.uniform2f(gl.getUniformLocation(program, 'u_image'), dims.width, dims.height);
    gl.uniform2f(gl.getUniformLocation(program, 'u_pan'), this.options.pan.x * Math.min(window.devicePixelRatio || 1, 2), this.options.pan.y * Math.min(window.devicePixelRatio || 1, 2));
    gl.uniform1f(gl.getUniformLocation(program, 'u_zoom'), this.options.zoom);
    gl.uniform1f(gl.getUniformLocation(program, 'u_wipe'), this.options.wipeRatio);
    gl.uniform1f(gl.getUniformLocation(program, 'u_blend'), (this.options.blendPct ?? 50) / 100);
    gl.uniform1i(gl.getUniformLocation(program, 'u_orient'), this.options.wipeOrientation === 'horizontal' ? 1 : 0);
    gl.uniform1i(gl.getUniformLocation(program, 'u_style'), ({ wipe: 0, blend: 1, diff: 2 } as const)[this.options.compareStyle ?? 'wipe']);
    gl.uniform1i(gl.getUniformLocation(program, 'u_backdrop'), ({ void: 0, black: 1, grey: 2, checker: 3 } as const)[this.options.backdrop ?? 'void']);
    gl.uniform1i(gl.getUniformLocation(program, 'u_slot'), this.options.singleSlot ?? 0);
    gl.uniform1i(gl.getUniformLocation(program, 'u_mode'), this.modeWord());
    gl.uniform1i(gl.getUniformLocation(program, 'u_mask'), this.slotMask());
    gl.drawArrays(gl.TRIANGLE_FAN, 0, 4);
  }

  private render2d(): void {
    const context = this.canvas.getContext('2d');
    if (!context) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = this.canvas.width;
    const height = this.canvas.height;
    const dims = this.dimensions();
    const pan: Point = { x: this.options.pan.x * ratio, y: this.options.pan.y * ratio };
    const well = getComputedStyle(this.host).getPropertyValue('--well');
    if (well) context.fillStyle = well;
    if (this.options.backdrop === 'black') context.fillStyle = '#000';
    if (this.options.backdrop === 'grey') context.fillStyle = '#3d3d40';
    if (this.options.backdrop === 'checker') {
      context.fillStyle = '#1b1b1d'; context.fillRect(0, 0, width, height);
      context.fillStyle = '#303033';
      for (let y = 0; y < height; y += 32) for (let x = (y / 32 % 2) * 16; x < width; x += 32) context.fillRect(x, y, 16, 16);
    }
    context.fillRect(0, 0, width, height);
    const imageRect = (slotWidth: number, slotHeight: number, cx: number, cy: number): Rect => {
      const scale = Math.min(slotWidth / dims.width, slotHeight / dims.height) * this.options.zoom;
      return { left: cx - dims.width * scale / 2 + pan.x, top: cy - dims.height * scale / 2 + pan.y, width: dims.width * scale, height: dims.height * scale };
    };
    if (this.options.mode === 'quad') {
      for (let index = 0; index < 4; index += 1) {
        const col = index % 2, row = Math.floor(index / 2);
        const rect = imageRect(width / 2, height / 2, width * (col + 0.5) / 2, height * (row + 0.5) / 2);
        const cell = this.sources[index];
        if (cell) context.drawImage(cell, rect.left, rect.top, rect.width, rect.height);
      }
      return;
    }
    const rect = imageRect(width, height, width / 2, height / 2);
    const first = this.sources[this.options.singleSlot ?? 0] ?? this.sources[0];
    if (first) context.drawImage(first, rect.left, rect.top, rect.width, rect.height);
    if (this.options.mode === 'compare' && this.sources[1]) {
      const split = width * this.options.wipeRatio;
      context.save();
      context.beginPath();
      if (this.options.compareStyle === 'wipe' || !this.options.compareStyle) context.rect(this.options.wipeOrientation === 'horizontal' ? 0 : split, this.options.wipeOrientation === 'horizontal' ? height * this.options.wipeRatio : 0, this.options.wipeOrientation === 'horizontal' ? width : Math.max(0, width - split), this.options.wipeOrientation === 'horizontal' ? Math.max(0, height * (1 - this.options.wipeRatio)) : height);
      else context.rect(0, 0, width, height);
      context.clip();
      if (this.options.compareStyle === 'blend') {
        context.globalAlpha = Math.max(0, Math.min(100, this.options.blendPct ?? 50)) / 100;
        context.drawImage(this.sources[1], rect.left, rect.top, rect.width, rect.height);
        context.globalAlpha = 1;
      } else if (this.options.compareStyle === 'diff') {
        context.globalCompositeOperation = 'difference';
        context.drawImage(this.sources[1], rect.left, rect.top, rect.width, rect.height);
        context.globalCompositeOperation = 'source-over';
      } else context.drawImage(this.sources[1], rect.left, rect.top, rect.width, rect.height);
      context.restore();
    }
  }

  /** Compare with only one of its pictures shows that one whole. */
  private modeWord(): number {
    return this.options.mode === 'quad' ? 2 : this.options.mode === 'compare' && this.sources[0] && this.sources[1] ? 1 : 0;
  }

  private slotMask(): number {
    if (this.options.mode !== 'quad') return 3; // makeSources() fills a missing picture with the other one.
    let mask = 0;
    for (let i = 0; i < 4; i += 1) {
      if (this.sources[i]) mask |= 1 << i;
    }
    return mask;
  }

  private makeSources(): HTMLCanvasElement[] {
    const fallback = this.sources.find((source): source is HTMLCanvasElement => source !== null);
    if (!fallback) return [];
    const limit = this.options.mode === 'quad' ? 4 : 2;
    return [0, 1, 2, 3].map((index) => (index < limit ? (this.sources[index] ?? fallback) : fallback));
  }

  private dimensions(): { width: number; height: number } {
    const source = this.sources.find((item): item is HTMLCanvasElement => item !== null);
    return { width: source?.width || 1, height: source?.height || 1 };
  }

  private releaseBackend(): void {
    this.textureDirty = true;
    this.gpuTextures.forEach((texture) => texture.destroy());
    this.gpuTextures = [];
    this.device?.destroy();
    this.device = null;
    this.gpuContext = null;
    this.gpuPipeline = null;
    this.gpuUniform?.destroy();
    this.gpuUniform = null;
    if (this.gl) {
      this.glTextures.forEach((texture) => this.gl?.deleteTexture(texture));
      if (this.glProgram) this.gl.deleteProgram(this.glProgram);
    }
    this.glTextures = [];
    this.glProgram = null;
    this.gl = null;
    this.backend = null;
  }
}
