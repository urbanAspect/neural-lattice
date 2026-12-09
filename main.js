// A dense network as a lit object: each layer is a tilted plane of neurons,
// every neuron connects to every neuron of the next layer. Front is bright, back recedes.
import * as THREE from 'three';
const corner = new THREE.Vector3();
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { Pass, FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

// ---------------------------------------------------------------- shape
const INPUT = { rows: 4, cols: 4 };
const HIDDEN = { rows: 5, cols: 5 };
const OUTPUT = { rows: 2, cols: 2 };
const MIN_HIDDEN = 1;
const MAX_HIDDEN = 8;
const SPACING = 0.62;   // between neurons in a plane
const GAP = 3.1;        // between layers
const TILT = -0.62;     // plane rotation around the vertical axis (rad) — shows the depth of each layer
const FLOOR_Y = -2.6;
let fitDist = null;     // camera distance to glide to (null = user in control)
let running = false;    // render loop active?
let samples = 0;        // jittered samples averaged into the current still image
let dirty = true;       // geometry needs rebuilding

// ---------------------------------------------------------------- renderer
const canvas = document.getElementById('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
// Two resolutions. STILL: the screen's native pixels (devicePixelRatio, up to 3x, at most ~4K
// pixels in total), refined with jittered samples until it is perfectly sharp. MOVING: starts at
// native too, but steps down while frames come too slowly, so turning stays smooth on weak GPUs.
const MAX_PIXELS = 3840 * 2160;
const LOOK_RATIO = 1.25;       // the ratio the line brightness was tuned at
let fullRatio = 1;             // still-image resolution, set in resize()
let moveRatio = 1;             // resolution while moving, adapts to frame time
let moveCeil = Infinity;       // lowest ratio that proved too slow (never climb back to it)
let ratio = 0;                 // what the buffers are allocated at right now
renderer.setClearColor(0x05070a, 1);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.9;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 400);
camera.position.set(2.0, 2.9, 20);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.enableZoom = false;   // size is always chosen for you (auto-framing)
controls.dampingFactor = 0.06;
controls.enablePan = false;
controls.minPolarAngle = 0.35;
controls.maxPolarAngle = 1.48;
controls.rotateSpeed = 0.55;
controls.target.set(0, -0.2, 0);
// turn at most 115° (90 + 25) to either side of the front view
const FRONT = Math.atan2(camera.position.x - controls.target.x, camera.position.z - controls.target.z);
const TURN = THREE.MathUtils.degToRad(115);
controls.minAzimuthAngle = FRONT - TURN;
controls.maxAzimuthAngle = FRONT + TURN;

// Progressive refinement (as in Sketchfab / path tracers):
// while moving, one plain sample per frame at the moving resolution; once still, switch to native
// resolution and re-render the same view with a sub-pixel camera shift, averaged in, so edges
// smooth out step by step. Then drawing stops.
// Bloom + tone mapping run on the averaged image, so the glow never pulses.
const MAX_SAMPLES = 24;
const rtOpts = { type: THREE.HalfFloatType, depthBuffer: true };
const sceneRT = new THREE.WebGLRenderTarget(1, 1, rtOpts);
let accA = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: false });
let accB = accA.clone();

const accumQuad = new FullScreenQuad(new THREE.ShaderMaterial({
  depthTest: false, depthWrite: false,
  uniforms: { tPrev: { value: null }, tNew: { value: null }, uW: { value: 1 } },
  vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }`,
  fragmentShader: `uniform sampler2D tPrev; uniform sampler2D tNew; uniform float uW; varying vec2 vUv;
    void main(){ gl_FragColor = mix(texture2D(tPrev, vUv), texture2D(tNew, vUv), uW); }`,
}));

// First pass of the post chain: hand the averaged image to bloom.
class AccumulatedPass extends Pass {
  constructor() {
    super();
    this.quad = new FullScreenQuad(new THREE.ShaderMaterial({
      depthTest: false, depthWrite: false, uniforms: { t: { value: null } },
      vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }`,
      fragmentShader: `uniform sampler2D t; varying vec2 vUv; void main(){ gl_FragColor = texture2D(t, vUv); }`,
    }));
  }
  render(r, writeBuffer) {
    this.quad.material.uniforms.t.value = accA.texture;
    r.setRenderTarget(this.renderToScreen ? null : writeBuffer);
    this.quad.render(r);
  }
}
const post = new EffectComposer(renderer, new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType }));
post.addPass(new AccumulatedPass());
post.addPass(new UnrealBloomPass(new THREE.Vector2(1, 1), 0.38, 0.55, 0.3));
post.addPass(new OutputPass());

const halton = (i, b) => { let f = 1; let r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };
const bufSize = new THREE.Vector2();
function renderSample(n) {
  renderer.getDrawingBufferSize(bufSize);
  if (n > 0) {  // sub-pixel jitter; sample 0 is the plain (moving) view
    camera.setViewOffset(bufSize.x, bufSize.y, halton(n, 2) - 0.5, halton(n, 3) - 0.5, bufSize.x, bufSize.y);
  }
  renderer.setRenderTarget(sceneRT);
  renderer.clear();
  renderer.render(scene, camera);
  camera.clearViewOffset();
  // running average: accB = mix(accA, new, 1/(n+1)), then swap
  accumQuad.material.uniforms.tPrev.value = accA.texture;
  accumQuad.material.uniforms.tNew.value = sceneRT.texture;
  accumQuad.material.uniforms.uW.value = 1 / (n + 1);
  renderer.setRenderTarget(accB);
  accumQuad.render(renderer);
  [accA, accB] = [accB, accA];
  post.render();
}

// ---------------------------------------------------------------- shared depth shading
// Brightness falls off with distance from the camera across the object (front → back).
const depthUniforms = { uNear: { value: 10 }, uFar: { value: 20 } };
const depthChunk = /* glsl */`
  uniform float uNear; uniform float uFar;
  float depthFade(float d, float back) { return mix(1.0, back, smoothstep(uNear, uFar, d)); }
`;

// ---------------------------------------------------------------- environment
// Dark studio: vertical gradient dome + a floor with a soft light pool and a fine dot grid.
const dome = new THREE.Mesh(
  new THREE.SphereGeometry(200, 32, 16),
  new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false,
    vertexShader: `varying vec3 vP; void main(){ vP = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.); }`,
    fragmentShader: `varying vec3 vP;
      void main(){
        float h = normalize(vP).y;
        vec3 top = vec3(0.006, 0.008, 0.011);
        vec3 horizon = vec3(0.022, 0.03, 0.034);
        gl_FragColor = vec4(mix(horizon, top, smoothstep(-0.05, 0.6, h)), 1.);
      }`,
  }),
);
scene.add(dome);

const floorUniforms = { uWidth: { value: 8 }, uTime: { value: 0 } };
const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(160, 160),
  new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: floorUniforms,
    vertexShader: `varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position,1.); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`,
    fragmentShader: `varying vec3 vW; uniform float uWidth;
      void main(){
        vec2 p = vW.xz;
        float r = length(p / vec2(uWidth * 0.9 + 6.0, 9.0));
        float fade = exp(-r * r * 1.6);
        vec2 g = fract(p / 0.55) - 0.5;
        float dots = smoothstep(0.055, 0.0, length(g)) * 0.16;
        float pool = exp(-(p.x * p.x) / (uWidth * uWidth * 0.18 + 4.0) - (p.y * p.y) / 7.0);
        vec3 col = vec3(0.37, 0.88, 0.77) * pool * 0.075 + vec3(0.6, 0.75, 0.8) * dots;
        gl_FragColor = vec4(col, fade * (dots + pool * 0.6 + 0.02));
      }`,
  }),
);
floor.rotation.x = -Math.PI / 2;
floor.position.y = FLOOR_Y;
scene.add(floor);

// ---------------------------------------------------------------- network geometry (fixed max buffers)
// Room for a few layers that are still fading out while new ones fade in.
const MAX_SLOTS = MAX_HIDDEN + 3;
const nIn = INPUT.rows * INPUT.cols;
const nH = HIDDEN.rows * HIDDEN.cols;
const nOut = OUTPUT.rows * OUTPUT.cols;
const maxNeurons = nIn + MAX_SLOTS * nH + nOut;
const maxConn = nIn * nH + (MAX_SLOTS + 3) * nH * nH + nH * nOut; // + bridges in flight

// Neurons: soft glowing points.
const nGeo = new THREE.BufferGeometry();
nGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(maxNeurons * 3), 3));
nGeo.setAttribute('alpha', new THREE.BufferAttribute(new Float32Array(maxNeurons), 1));
const neurons = new THREE.Points(nGeo, new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  uniforms: { ...depthUniforms, uSize: { value: 1 }, uRatio: { value: 1 } },
  vertexShader: `attribute float alpha; uniform float uSize; uniform float uRatio; varying float vA; varying float vD;
    void main(){
      vec4 mv = modelViewMatrix * vec4(position, 1.);
      vD = -mv.z; vA = alpha;
      gl_PointSize = uSize * uRatio * 0.30 / -mv.z;
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: `${depthChunk} varying float vA; varying float vD;
    void main(){
      float d = length(gl_PointCoord - 0.5) * 2.0;
      if (d > 1.0) discard;
      float core = smoothstep(0.42, 0.18, d);
      float halo = exp(-d * d * 5.0) * 0.55;
      float k = depthFade(vD, 0.16) * vA;
      vec3 col = mix(vec3(0.42, 0.95, 0.82), vec3(1.0), core) * (core + halo);
      gl_FragColor = vec4(col * k, 1.);
    }`,
}));
scene.add(neurons);

// Connections: each one is two segments (A→mid→B) so the middle fades — soft, not wiry.
// WebGL lines are always 1 device pixel wide, so at a higher ratio they cover less of the screen;
// setRatio() scales the gain with the ratio to keep the same look at every resolution.
const LINE_GAIN = 0.085;
const cGeo = new THREE.BufferGeometry();
cGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(maxConn * 4 * 3), 3));
cGeo.setAttribute('alpha', new THREE.BufferAttribute(new Float32Array(maxConn * 4), 1));
const connections = new THREE.LineSegments(cGeo, new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  uniforms: { ...depthUniforms, uGain: { value: LINE_GAIN } },
  vertexShader: `attribute float alpha; varying float vA; varying float vD;
    void main(){ vec4 mv = modelViewMatrix * vec4(position,1.); vD = -mv.z; vA = alpha; gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `${depthChunk} uniform float uGain; varying float vA; varying float vD;
    void main(){ gl_FragColor = vec4(vec3(0.62, 0.82, 0.9) * uGain * vA * depthFade(vD, 0.07), 1.); }`,
}));
scene.add(connections);

// Layer planes: a faint glass pane and a hairline frame behind each grid.
function paneFor(size) {
  const w = (size.cols - 1) * SPACING + 0.9;
  const h = (size.rows - 1) * SPACING + 0.9;
  const shape = new THREE.Shape();
  const r = 0.28;
  shape.moveTo(-w / 2 + r, -h / 2);
  shape.lineTo(w / 2 - r, -h / 2); shape.quadraticCurveTo(w / 2, -h / 2, w / 2, -h / 2 + r);
  shape.lineTo(w / 2, h / 2 - r); shape.quadraticCurveTo(w / 2, h / 2, w / 2 - r, h / 2);
  shape.lineTo(-w / 2 + r, h / 2); shape.quadraticCurveTo(-w / 2, h / 2, -w / 2, h / 2 - r);
  shape.lineTo(-w / 2, -h / 2 + r); shape.quadraticCurveTo(-w / 2, -h / 2, -w / 2 + r, -h / 2);
  const group = new THREE.Group();
  const fillMat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide,
    uniforms: { ...depthUniforms, uA: { value: 0 } },
    vertexShader: `varying float vD; varying vec2 vUv2;
      void main(){ vec4 mv = modelViewMatrix * vec4(position,1.); vD = -mv.z; vUv2 = position.xy; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `${depthChunk} uniform float uA; varying float vD; varying vec2 vUv2;
      void main(){ float sheen = 0.5 + 0.5 * smoothstep(-1.5, 1.5, vUv2.y);
        gl_FragColor = vec4(vec3(0.75, 0.9, 1.0), 0.035 * sheen * uA * depthFade(vD, 0.4)); }`,
  });
  const fill = new THREE.Mesh(new THREE.ShapeGeometry(shape, 6), fillMat);
  const frameMat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { ...depthUniforms, uA: { value: 0 } },
    vertexShader: `varying float vD; void main(){ vec4 mv = modelViewMatrix * vec4(position,1.); vD = -mv.z; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `${depthChunk} uniform float uA; varying float vD;
      void main(){ gl_FragColor = vec4(vec3(0.7, 0.85, 0.95) * 0.16 * uA * depthFade(vD, 0.15), 1.); }`,
  });
  const frame = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(shape.getPoints(10)), frameMat);
  group.add(fill, frame);
  // shape lives in XY; turn it into the layer's YZ plane
  group.rotation.y = Math.PI / 2 + TILT;
  return { group, set: a => { fillMat.uniforms.uA.value = a; frameMat.uniforms.uA.value = a; } };
}

// ---------------------------------------------------------------- layer state + transitions
// Layers sit on a line. Removing lifts a layer up out of view; adding drops one in from above.
// Connections between neighbours stretch and dim as they lengthen and SNAP past a limit.
// A "bridge" is a set of direct connections that grows from both ends and meets in the middle
// (after a removal), or pulls back into its ends (before a new layer lands in between).
const LIFT = 13;            // height a layer leaves to / arrives from (out of view)
const SNAP = 1.9;           // stretch (× rest length) at which connections snap
const LEAVE_GONE = 2.6;     // stretch at which a lifted layer's connections have faded out completely
const DEFROST_TIME = 0.65;  // s, a leaving layer's lines let go one by one, starting with the squish
const DEFROST_PULL = 3;     // extra release speed per unit of stretch: the few left disintegrate once it's pulled up
const LAND = 1.25;          // an arriving layer starts frosting in once this close
const LIFT_TIME = 1.5;      // s, smooth glide up and out (soft start, soft finish)
const BRIDGE_TIME = 0.85;   // s, for all connections of a bridge to form (or retract)
const FROST = { spread: 0.72, jitter: 0.6 };   // share of the time over which start times spread; how random vs nearest-first
const SPRING = { drop: { k: 22, d: 7.8 } };  // arriving: slightly under-damped, soft landing

let uid = 0;
function makeLayer(kind) {
  const size = kind === 'input' ? INPUT : kind === 'output' ? OUTPUT : HIDDEN;
  const pane = paneFor(size);
  scene.add(pane.group);
  return { id: uid++, kind, size, pane, x: 0, tx: 0, y: 0, ty: 0, vy: 0, dying: false };
}
const alive = () => layers.filter(l => !l.dying);
const presence = L => 1 - THREE.MathUtils.smoothstep(L.y, LIFT * 0.4, LIFT * 0.9);

const links = new Map();    // "idA:idB" → connected 0..1 (drops to 0 on snap, rises on click-in)
const bridges = [];         // { a, b, p: 0..1 grown, dir: +1 grow / -1 retract, waitFor?: layer }
const linkKey = (A, B) => `${A.id}:${B.id}`;
const stretchOf = (A, B) => Math.hypot(B.x - A.x, B.y - A.y) / GAP;

let hidden = Math.max(MIN_HIDDEN, Math.min(MAX_HIDDEN, +new URLSearchParams(location.search).get('layers') || 3));
const layers = [makeLayer('input'), ...Array.from({ length: hidden }, () => makeLayer('hidden')), makeLayer('output')];
layout(true);

// Camera distance that frames the whole object; the camera glides there when the shape changes.
function frameDistance(width) {
  const v = THREE.MathUtils.degToRad(camera.fov) / 2;
  const h = Math.atan(Math.tan(v) * camera.aspect);
  return Math.max((width / 2 + 3.2) / Math.tan(h), 4.6 / Math.tan(v));
}

function layout(snap = false) {
  const live = alive();
  live.forEach((l, i) => { l.tx = (i - (live.length - 1) / 2) * GAP; });
  if (snap) layers.forEach(l => { l.x = l.tx; });
  floorUniforms.uWidth.value = (live.length - 1) * GAP;
  fitDist = frameDistance((live.length - 1) * GAP);
  if (snap) camera.position.sub(controls.target).setLength(fitDist).add(controls.target);
}

// nearest living layers on either side of list index i
function liveNeighbours(i) {
  let a = null; let b = null;
  for (let j = i - 1; j >= 0; j--) if (!layers[j].dying) { a = layers[j]; break; }
  for (let j = i + 1; j < layers.length; j++) if (!layers[j].dying) { b = layers[j]; break; }
  return [a, b];
}

function setHidden(n) {
  n = Math.max(MIN_HIDDEN, Math.min(MAX_HIDDEN, n));
  if (n === hidden) return;
  while (hidden < n) {
    if (layers.filter(l => l.kind === 'hidden').length >= MAX_SLOTS) break;
    const out = layers.findLastIndex(l => l.kind === 'output');
    const [prev] = liveNeighbours(out);
    const outL = layers[out];
    // the direct prev→output connections defrost to make room: whole lines melt away one by one,
    // in random order, faster as they stretch
    const growing = bridges.find(br => br.a === prev && br.b === outL);
    if (growing) Object.assign(growing, { dir: -1, waitFor: null, time: DEFROST_TIME, pulled: true, peel: true });
    else if (layers[out - 1] === prev) bridges.push({ a: prev, b: outL, p: 1, dir: -1, time: DEFROST_TIME, pulled: true, peel: true });
    const L = makeLayer('hidden');
    layers.splice(out, 0, L);
    hidden++;
    layout();
    L.x = L.tx; L.y = LIFT; L.ty = 0;   // drops in from above
  }
  while (hidden > n) {
    const i = layers.findLastIndex(l => l.kind === 'hidden' && !l.dying);
    const L = layers[i];
    const [a, b] = liveNeighbours(i);
    L.dying = true;
    L.ty = LIFT;                        // lifted up and away (smooth glide, see step)
    L.y0 = L.y; L.t = 0;
    // connections still growing from/to this layer pull back instead of being dragged along
    for (const br of bridges) if (br.a === L || br.b === L) { br.dir = -1; br.waitFor = null; }
    const back = bridges.find(br => br.a === a && br.b === b);
    if (back) Object.assign(back, { dir: 1, waitFor: L, time: undefined, pulled: false, peel: false });   // undo a retract that was still running
    else bridges.push({ a, b, p: 0, dir: 1, waitFor: L });
    hidden--;
  }
  layout();
  updateUI();
  dirty = true;
  wake();
}


// Per-frame physics. Returns true while anything is still in motion.
function step(dt) {
  const k = 1 - Math.exp(-dt * 5.5);
  let busy = false;
  for (const L of layers) {
    const dx = L.tx - L.x;
    if (Math.abs(dx) > 2e-3) { L.x += dx * k; busy = true; } else L.x = L.tx;
    if (L.dying) {                      // leaving: time-based smootherstep glide, no fling
      L.t += dt;
      const u = Math.min(1, L.t / LIFT_TIME);
      L.y = L.y0 + (LIFT - L.y0) * u * u * u * (u * (6 * u - 15) + 10);
      L.vy = 0;
      busy = true;
      continue;
    }
    const acc = (L.ty - L.y) * SPRING.drop.k - L.vy * SPRING.drop.d;
    L.vy += acc * dt; L.y += L.vy * dt;
    if (Math.abs(L.ty - L.y) < 1e-3 && Math.abs(L.vy) < 1e-3) { L.y = L.ty; L.vy = 0; } else busy = true;
  }
  // adjacent pairs. Rules: a leaving layer's connections defrost from the start (see below); connections
  // never pop in — any new neighbour pair (a landing layer, or two layers closing a gap) frosts in.
  for (let i = 0; i < layers.length - 1; i++) {
    const A = layers[i]; const B = layers[i + 1];
    const key = linkKey(A, B);
    const st = stretchOf(A, B);
    const leaving = A.dying || B.dying;
    if (!links.has(key)) links.set(key, booted || leaving ? 0 : 1);
    const cur = links.get(key);
    // a leaving layer defrosts from the moment its neighbours squish in: lines let go one by one,
    // and whatever is left when it's pulled up stretches, fades and goes quickly
    if (leaving && cur > 0) {
      links.set(key, 0);
      if (!bridges.some(br => br.a === A && br.b === B)) bridges.push({ a: A, b: B, p: cur, dir: -1, time: DEFROST_TIME, pulled: true });
      busy = true;
      continue;
    }
    const bridged = bridges.some(br => br.a === A && br.b === B && br.dir > 0);
    if (!leaving && !bridged && cur === 0 && st < LAND) bridges.push({ a: A, b: B, p: 0, dir: 1 });
    const target = leaving ? cur                          // held until faded out (above)
      : bridged ? 0                                       // the frost owns this pair until it's done
      : st < SNAP && cur > 0 ? 1 : 0;                     // stays connected unless over-stretched
    if (cur !== target) {
      const next = cur + Math.sign(target - cur) * dt * 12;
      links.set(key, target > cur ? Math.min(target, next) : Math.max(target, next));
      busy = true;
    }
  }
  // bridges grow only once every old line on either end is fully gone (stretched out or pulled
  // back), so old and new lines never share a neuron; retract immediately
  for (const br of bridges) {
    const w = br.waitFor;
    const clear = !bridges.some(o => o !== br && o.dir < 0 && o.p > 0 &&
      [o.a, o.b].some(x => x === br.a || x === br.b || (w && x === w)));
    const fading = layers.some((X, j) => {   // a lifted layer's line still visible on either end
      const Y = layers[j + 1];
      return Y && (X.dying || Y.dying) && [X, Y].some(x => x === br.a || x === br.b) &&
        (links.get(linkKey(X, Y)) ?? 0) >= 0.02;
    });
    const released = clear && !fading;
    if (br.dir > 0 && !released) { busy = true; continue; }
    const pull = br.pulled ? 1 + DEFROST_PULL * Math.max(0, stretchOf(br.a, br.b) - 1) : 1;
    br.p = Math.max(0, Math.min(1, br.p + br.dir * pull * dt / (br.time ?? BRIDGE_TIME)));
    busy = true;
  }
  // a lifted layer is removed once out of view and its bridge has closed
  for (let i = layers.length - 1; i >= 0; i--) {
    const L = layers[i];
    if (!L.dying || L.t < LIFT_TIME) continue;
    const br = bridges.find(x => x.waitFor === L);
    if (br && br.p < 1) continue;
    scene.remove(L.pane.group);
    layers.splice(i, 1);
    busy = true;
  }
  // finished bridges hand over to normal adjacency (same geometry, so no jump)
  for (let i = bridges.length - 1; i >= 0; i--) {
    const br = bridges[i];
    const adjacent = layers.indexOf(br.b) === layers.indexOf(br.a) + 1;
    if ((br.dir > 0 && br.p >= 1 && adjacent) || (br.dir < 0 && br.p <= 0) ||
        !layers.includes(br.a) || !layers.includes(br.b)) {
      if (br.dir > 0 && adjacent) links.set(linkKey(br.a, br.b), 1);
      bridges.splice(i, 1);
    }
  }
  booted = true;
  return busy;
}
let booted = false;   // first step() adopts the initial links as already connected

// local grid position → world (plane in YZ, tilted around Y)
const cosT = Math.cos(TILT);
const sinT = Math.sin(TILT);
function neuronPos(L, r, c, out, o) {
  const y = (r - (L.size.rows - 1) / 2) * SPACING;
  const z = (c - (L.size.cols - 1) / 2) * SPACING;
  out[o] = L.x + z * sinT;
  out[o + 1] = y + L.y;
  out[o + 2] = z * cosT;
}

const ease = t => t * t * (3 - 2 * t);

// Weights: every connection has one, drawn at random on load (normal, like a fresh init) and fixed
// after that. A line's brightness is |w|: strong weights glow, weak ones are barely there.
// Keyed by (layer, neuron) on both ends, so a connection keeps its weight through any animation.
const SEED = (Math.random() * 4294967296) >>> 0;
function hash01(a, i, b, j, k) {
  let h = SEED ^ Math.imul(a + 1, 0x9E3779B1) ^ Math.imul(i + 1, 0x85EBCA77) ^
    Math.imul(b + 1, 0xC2B2AE3D) ^ Math.imul(j + 1, 0x27D4EB2F) ^ Math.imul(k + 1, 0x165667B1);
  h = Math.imul(h ^ (h >>> 15), 0x2C1B3C6D); h = Math.imul(h ^ (h >>> 12), 0x297A2D39); h ^= h >>> 15;
  return ((h >>> 0) + 0.5) / 4294967296;
}
const WEIGHT = { floor: 0.06, max: 2.6 };   // dimmest line, brightest line (1 = the old uniform brightness)
function weight(a, i, b, j) {
  const z = Math.sqrt(-2 * Math.log(hash01(a, i, b, j, 0))) * Math.cos(2 * Math.PI * hash01(a, i, b, j, 1));
  return Math.min(WEIGHT.max, WEIGHT.floor + Math.abs(z) / 0.8);   // mean |z| ≈ 0.8 → average line as before
}
const bounds = new THREE.Box3();
function rebuild() {
  const np = nGeo.attributes.position.array;
  const na = nGeo.attributes.alpha.array;
  let n = 0;
  const cache = new Map();
  bounds.makeEmpty();
  for (const L of layers) {
    const pts = [];
    const pr = presence(L);
    for (let r = 0; r < L.size.rows; r++) for (let c = 0; c < L.size.cols; c++) {
      neuronPos(L, r, c, np, n * 3);
      na[n] = pr;
      if (!L.dying && L.y < 1) bounds.expandByPoint(corner.set(np[n * 3], np[n * 3 + 1], np[n * 3 + 2]));
      pts.push(n);
      n++;
    }
    cache.set(L.id, pts);
    L.pane.group.position.set(L.x, L.y, 0);
    L.pane.set(pr);
  }
  nGeo.setDrawRange(0, n);
  nGeo.attributes.position.needsUpdate = true;
  nGeo.attributes.alpha.needsUpdate = true;

  const cp = cGeo.attributes.position.array;
  const ca = cGeo.attributes.alpha.array;
  const cap = ca.length - 4;
  let v = 0;
  const put = (x, y, z, al) => { cp[v * 3] = x; cp[v * 3 + 1] = y; cp[v * 3 + 2] = z; ca[v++] = al; };

  // neighbours: dim with stretch, gone once snapped
  const tension = (A, B) => A.dying || B.dying
    ? 1 - THREE.MathUtils.smoothstep(stretchOf(A, B), 1.04, LEAVE_GONE)   // leaving: fade out fully while stretching
    : 1 - 0.82 * THREE.MathUtils.smoothstep(stretchOf(A, B), 1.04, SNAP);
  for (let i = 0; i < layers.length - 1; i++) {
    const A = layers[i]; const B = layers[i + 1];
    const st = stretchOf(A, B);
    const al = (links.get(linkKey(A, B)) ?? 0) * tension(A, B) * Math.min(presence(A), presence(B));
    if (al < 0.003) continue;
    const a0 = cache.get(A.id)[0]; const b0 = cache.get(B.id)[0];
    for (const ia of cache.get(A.id)) for (const ib of cache.get(B.id)) {
      if (v > cap) break;
      const ax = np[ia * 3]; const ay = np[ia * 3 + 1]; const az = np[ia * 3 + 2];
      const bx = np[ib * 3]; const by = np[ib * 3 + 1]; const bz = np[ib * 3 + 2];
      const mx = (ax + bx) / 2; const my = (ay + by) / 2; const mz = (az + bz) / 2;
      const aw = al * weight(A.id, ia - a0, B.id, ib - b0);
      put(ax, ay, az, aw); put(mx, my, mz, aw * 0.3);
      put(mx, my, mz, aw * 0.3); put(bx, by, bz, aw);
    }
  }
  // bridges form like frost: nearest neuron pairs first, each line growing softly from both
  // ends toward its middle and fading in; retracting runs the same film backwards.
  for (const br of bridges) {
    if (br.p < 1e-4) continue;
    const tn = br.peel ? 1 : tension(br.a, br.b);   // a peeling defrost shows only line-by-line, no overall dimming
    const A = cache.get(br.a.id); const B = cache.get(br.b.id);
    let dMin = Infinity; let dMax = 0;
    for (const ia of A) for (const ib of B) {
      const d = Math.hypot(np[ib * 3] - np[ia * 3], np[ib * 3 + 1] - np[ia * 3 + 1], np[ib * 3 + 2] - np[ia * 3 + 2]);
      if (d < dMin) dMin = d; if (d > dMax) dMax = d;
    }
    const span = Math.max(1e-6, dMax - dMin);
    const w = 1 - FROST.spread;
    const a0 = A[0]; const b0 = B[0];
    for (const ia of A) for (const ib of B) {
      if (v > cap) break;
      const ax = np[ia * 3]; const ay = np[ia * 3 + 1]; const az = np[ia * 3 + 2];
      const bx = np[ib * 3]; const by = np[ib * 3 + 1]; const bz = np[ib * 3 + 2];
      const near = (Math.hypot(bx - ax, by - ay, bz - az) - dMin) / span;
      const rnd = (((ia * 73856093) ^ (ib * 19349663)) >>> 0) % 1000 / 1000;
      const start = FROST.spread * ((1 - FROST.jitter) * near + FROST.jitter * rnd);
      const local = Math.max(0, Math.min(1, (br.p - start) / w));
      if (local <= 0) continue;
      const g = ease(local);
      const al = tn * g * weight(br.a.id, ia - a0, br.b.id, ib - b0);
      const len = br.peel ? 1 : g;       // a defrosting line stays whole and melts away in place
      const mx = (ax + bx) / 2; const my = (ay + by) / 2; const mz = (az + bz) / 2;
      const midA = al * (1 - 0.7 * len);   // bright tips while growing, soft middle once joined
      put(ax, ay, az, al); put(ax + (mx - ax) * len, ay + (my - ay) * len, az + (mz - az) * len, midA);
      put(bx, by, bz, al); put(bx + (mx - bx) * len, by + (my - by) * len, bz + (mz - bz) * len, midA);
    }
  }
  cGeo.setDrawRange(0, v);
  cGeo.attributes.position.needsUpdate = true;
  cGeo.attributes.alpha.needsUpdate = true;
}

// ---------------------------------------------------------------- UI
const $count = document.getElementById('count');
const $minus = document.getElementById('minus');
const $plus = document.getElementById('plus');
const $caption = document.getElementById('caption');
function updateUI() {
  $count.textContent = hidden;
  $minus.disabled = hidden <= MIN_HIDDEN;
  $plus.disabled = hidden >= MAX_HIDDEN;
  const live = alive();
  const neuronsN = live.reduce((s, l) => s + l.size.rows * l.size.cols, 0);
  let conn = 0;
  for (let i = 0; i < live.length - 1; i++) conn += live[i].size.rows * live[i].size.cols * live[i + 1].size.rows * live[i + 1].size.cols;
  $caption.textContent = `${live.length} layers   ·   ${neuronsN} neurons   ·   ${conn.toLocaleString('en-US')} connections`;
}
$minus.addEventListener('click', () => setHidden(hidden - 1));
$plus.addEventListener('click', () => setHidden(hidden + 1));
addEventListener('keydown', e => {
  if (e.key === '+' || e.key === '=' || e.key === 'ArrowUp') setHidden(hidden + 1);
  if (e.key === '-' || e.key === 'ArrowDown') setHidden(hidden - 1);
});
canvas.addEventListener('pointerdown', () => document.getElementById('hint').classList.add('gone'), { once: true });
updateUI();

// ---------------------------------------------------------------- loop
// (Re)allocate every buffer at ratio r. Point size and line gain follow, so the look stays the same.
function setRatio(r, force = false) {
  if (!force && Math.abs(r - ratio) < 1e-3) return;
  ratio = r;
  const w = innerWidth; const h = innerHeight;
  renderer.setPixelRatio(r);
  const bw = Math.floor(w * r); const bh = Math.floor(h * r);
  sceneRT.setSize(bw, bh); accA.setSize(bw, bh); accB.setSize(bw, bh);
  post.setSize(w, h);
  post.setPixelRatio(r);
  neurons.material.uniforms.uRatio.value = r;
  connections.material.uniforms.uGain.value = LINE_GAIN * r / LOOK_RATIO;
  samples = 0;
  settle = 6;                // skip the timing of the first frames after a realloc
}

// Moving-frame timing: below ~45 fps step the moving resolution down; at a steady 60 fps try one
// step up, but never back to a ratio that was already too slow (no ping-pong).
const MIN_MOVE_RATIO = 0.6;
let frameMs = 16.7; let settle = 0; let sinceChange = 0;
function adaptMoveRatio(dtRaw) {
  if (dtRaw > 0.1) return;   // tab was hidden or the loop slept
  if (settle > 0) { settle--; return; }
  frameMs += (dtRaw * 1000 - frameMs) * 0.15;
  sinceChange++;
  if (frameMs > 22 && moveRatio > MIN_MOVE_RATIO && sinceChange > 8) {
    moveCeil = Math.min(moveCeil, moveRatio);
    moveRatio = Math.max(MIN_MOVE_RATIO, moveRatio * 0.8);
    sinceChange = 0; frameMs = 16.7;
  } else if (frameMs < 17.5 && sinceChange > 45) {
    const up = Math.min(fullRatio, moveRatio * 1.2);
    if (up > moveRatio + 1e-3 && up < moveCeil - 1e-3) { moveRatio = up; frameMs = 16.7; }
    sinceChange = 0;
  }
}

function resize() {
  const w = innerWidth; const h = innerHeight;
  renderer.setSize(w, h, false);
  fullRatio = Math.max(0.5, Math.min(devicePixelRatio || 1, 3, Math.sqrt(MAX_PIXELS / (w * h))));
  moveRatio = ratio === 0 ? fullRatio : Math.min(moveRatio, fullRatio);   // first call: try native
  setRatio(fullRatio, true);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  if (typeof layers !== 'undefined') layout();
  neurons.material.uniforms.uSize.value = h;
  samples = 0;
  wake();
}
addEventListener('resize', resize);

const clock = new THREE.Clock();
let framesDrawn = 0;
function frame() {
  document.body.dataset.frames = ++framesDrawn; // cheap debug counter
  const dtRaw = clock.getDelta();
  const dt = Math.min(dtRaw, 0.05);
  const k = 1 - Math.exp(-dt * 5.5);
  const animating = step(dt);
  dirty ||= animating;
  if (dirty) { rebuild(); dirty = false; }

  if (fitDist !== null) {
    const off = camera.position.clone().sub(controls.target);
    const d = off.length();
    if (Math.abs(fitDist - d) < 0.01) fitDist = null;
    else camera.position.copy(controls.target).add(off.setLength(d + (fitDist - d) * k * 0.8));
  }
  const camMoved = controls.update();
  // front → back range of the object as the camera sees it
  camera.updateMatrixWorld();
  const bb = bounds;
  let dMin = Infinity; let dMax = -Infinity;
  for (let i = 0; i < 8; i++) {
    corner.set(i & 1 ? bb.max.x : bb.min.x, i & 2 ? bb.max.y : bb.min.y, i & 4 ? bb.max.z : bb.min.z)
      .applyMatrix4(camera.matrixWorldInverse);
    dMin = Math.min(dMin, -corner.z); dMax = Math.max(dMax, -corner.z);
  }
  depthUniforms.uNear.value = dMin + (dMax - dMin) * 0.05;
  depthUniforms.uFar.value = dMax;

  const moving = animating || camMoved || fitDist !== null;
  if (moving) {
    adaptMoveRatio(dtRaw);
    setRatio(moveRatio);
    renderSample(0);           // plain view at the moving resolution
    // at native resolution this frame doubles as sample 0 of the still image
    samples = ratio === fullRatio ? 1 : 0;
    requestAnimationFrame(frame);
    return;
  }
  // still: back to native resolution, add one jittered sample per frame until converged, then stop
  setRatio(fullRatio);
  renderSample(samples);
  samples++;
  if (samples < MAX_SAMPLES) requestAnimationFrame(frame);
  else running = false;
}

function wake() {
  if (running) return;
  running = true;
  clock.getDelta();          // don't jump after sleeping
  requestAnimationFrame(frame);
}
controls.addEventListener('change', wake);
controls.addEventListener('start', wake);
resize();
