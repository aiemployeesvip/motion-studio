// The 3D world: renderer, Blender-style camera, lights, floor grid, axis gizmo, background,
// and everything placed in it (characters now; environments / generated meshes later go in `world`).
import {
  Clock, Color, DirectionalLight, Group, GridHelper, HemisphereLight, LineBasicMaterial, BufferGeometry, Line,
  MOUSE, Object3D, VideoTexture, Float32BufferAttribute, UVMapping, BackSide, AlwaysStencilFunc, EqualStencilFunc, ReplaceStencilOp, KeepStencilOp, BoxGeometry, CylinderGeometry, Quaternion, WebGLRenderTarget, FloatType, UnsignedByteType, ShaderMaterial, Matrix4, Raycaster, Vector2, Texture, TextureLoader, Mesh, MeshBasicMaterial, PlaneGeometry, DoubleSide, EdgesGeometry, LineSegments, OrthographicCamera, PerspectiveCamera, Scene, SRGBColorSpace, Spherical, Vector3, WebGLRenderer, Box3,
} from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GroundedSkybox } from 'three/examples/jsm/objects/GroundedSkybox.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { ViewHelper } from 'three/examples/jsm/helpers/ViewHelper.js'
import { VRM, VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm'
import { VRMLookAtQuaternionProxy } from '@pixiv/three-vrm-animation'

export type Background = { mode: 'transparent' } | { mode: 'color', color: string }
/** Backdrop image placement: a panel standing on the floor (bottom edge always at floor level). */
export interface BackdropPlacement {
  x: number, z: number, height: number, turn: number, flat: boolean
  /** width in metres when stretched like a window; unset = the picture's own shape */
  width?: number
  /** "image floor = 3D floor": fraction of the image (from the bottom) that is floor; 0 = off.
   *  That part folds down flat in front of the wall so characters stand on the picture's floor. */
  floorLine?: number
  /** camera the fold was matched to, in the backdrop's own frame: [across, height, distance in front] */
  floorCam?: [number, number, number]
  /** "3D room": the picture rebuilt in 3D from its depth map (Depth Pro 2); x/z/turn = where its camera stood */
  depth?: boolean
  depthScale?: number
  /** a 2:1 equirectangular panorama wrapped all the way around the scene */
  pano?: boolean
  /** height the panorama was taken from (m): its floor is laid flat at ground level (characters stand on it) */
  panoHeight?: number
  /** how far the panorama's walls are (m) */
  panoRadius?: number
  /** spin the panorama around the scene (degrees) */
  panoTurn?: number
  /** 'room': projected onto a box sized from its depth (walls stay flat) · 'dome': ground-projected sphere */
  panoProjection?: 'room' | 'dome'
  /** where the 3D room's picture camera stands (its own spot, so the flat backdrop's placement is never overwritten) */
  room?: { x: number, z: number, turn: number }
}

/** Depth map from /api/depth: metres per pixel (top row first) + the floor the model found. */
export interface DepthData {
  w: number, h: number, hfov: number, vfov: number, floor: { normal: number[], d: number } | null, buf: Float32Array
  /** what's behind the foreground objects (optional back layer): its depth + image URL */
  bg?: { buf: Float32Array, image: string }
}
export type Shot = 'full' | 'upper' | 'face'
export type View = 'front' | 'back' | 'right' | 'left' | 'top' | 'bottom'

const FOV = 30

/** Average colour of the bottom strip of an image (so the floor blends into the backdrop). */
function bottomColor(t: Texture): Color {
  const img = t.image as CanvasImageSource & { width: number, height: number }
  try {
    const c = document.createElement('canvas'); c.width = 64; c.height = 64
    const g = c.getContext('2d')!; g.drawImage(img, 0, 0, 64, 64)
    const d = g.getImageData(0, 58, 64, 6).data
    let r = 0, gg = 0, b = 0
    for (let i = 0; i < d.length; i += 4) { r += d[i]; gg += d[i + 1]; b += d[i + 2] }
    const n = d.length / 4
    return new Color().setRGB(r / n / 255, gg / n / 255, b / n / 255, SRGBColorSpace)
  }
  catch { return new Color(0x444444) }
}

/** Best guess at where the floor meets the wall: the strongest horizontal edge in the lower part of the image. */
function guessFloorLine(t: Texture): number {
  const img = t.image as CanvasImageSource & { width: number, height: number }
  try {
    const W = 64, H = 160
    const c = document.createElement('canvas'); c.width = W; c.height = H
    const g = c.getContext('2d')!; g.drawImage(img, 0, 0, W, H)
    const d = g.getImageData(0, 0, W, H).data
    const row = (y: number) => { let r = 0, gg = 0, b = 0; for (let x = 0; x < W; x++) { const i = (y * W + x) * 4; r += d[i]; gg += d[i + 1]; b += d[i + 2] } return [r / W, gg / W, b / W] }
    const rows = Array.from({ length: H }, (_, y) => row(y))
    const band = (a: number, b: number) => { const m = [0, 0, 0]; for (let y = a; y < b; y++) for (let k = 0; k < 3; k++) m[k] += rows[y][k] / (b - a); return m }
    let best = 0.25, bestScore = -1
    for (let y = Math.round(H * 0.4); y <= Math.round(H * 0.95); y++) {
      // change in colour between the band above and below, plus how sharp the edge is right across the row
      const up = band(Math.max(0, y - 8), y), dn = band(y, Math.min(H, y + 8))
      let edge = 0
      for (let x = 0; x < W; x++) { const i = (y * W + x) * 4, j = ((y - 1) * W + x) * 4; edge += Math.abs(d[i] - d[j]) + Math.abs(d[i + 1] - d[j + 1]) + Math.abs(d[i + 2] - d[j + 2]) }
      const score = Math.hypot(up[0] - dn[0], up[1] - dn[1], up[2] - dn[2]) + edge / W * 0.5
      if (score > bestScore) { bestScore = score; best = 1 - y / H }
    }
    return +Math.min(0.6, Math.max(0.03, best)).toFixed(3)
  }
  catch { return 0.25 }
}

/**
 * True if a triangle faces the camera it was seen from well enough to be real surface. Triangles seen almost
 * edge-on from their source camera are "rubber sheets" stretched across depth edges — dropping them turns
 * smears into gaps, which the fill step then repaints properly.
 */
function facesSource(pos: Float32Array, a: number, b: number, c: number, ox: number, oy: number, oz: number, minCos = 0.1) {
  const ax = pos[a * 3], ay = pos[a * 3 + 1], az = pos[a * 3 + 2]
  const ux = pos[b * 3] - ax, uy = pos[b * 3 + 1] - ay, uz = pos[b * 3 + 2] - az
  const vx = pos[c * 3] - ax, vy = pos[c * 3 + 1] - ay, vz = pos[c * 3 + 2] - az
  const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
  const rx = (ax + pos[b * 3] + pos[c * 3]) / 3 - ox, ry = (ay + pos[b * 3 + 1] + pos[c * 3 + 1]) / 3 - oy, rz = (az + pos[b * 3 + 2] + pos[c * 3 + 2]) / 3 - oz
  const nl = Math.hypot(nx, ny, nz), rl = Math.hypot(rx, ry, rz)
  if (nl < 1e-12 || rl < 1e-9) return false
  return Math.abs(nx * rx + ny * ry + nz * rz) / (nl * rl) >= minCos
}

/** A camera the user dropped in the scene (a saved viewpoint). */
export interface StudioCamera { id: string, name: string, pos: [number, number, number], target: [number, number, number], fov: number }

export class Stage {
  readonly renderer: WebGLRenderer
  readonly scene = new Scene()
  /** Everything that belongs to the scene content (characters, props, environments). */
  readonly world = new Group()
  readonly persp = new PerspectiveCamera(FOV, 1, 0.02, 500)
  readonly ortho = new OrthographicCamera(-1, 1, 1, -1, -100, 500)
  camera: PerspectiveCamera | OrthographicCamera = this.persp
  readonly controls: OrbitControls
  /** The selected character — camera shots and focus frame this one. */
  vrm?: VRM
  onFrame?: (dt: number) => void
  onViewChange?: (label: string) => void
  /** Left-click on a character in the viewport. */
  onPick?: (root: Object3D | null) => void
  /** A plain click on the view (before character picking); return true if it was handled. */
  onViewClick?: (x: number, y: number) => boolean
  private bgTexture?: Texture
  private bgColor: Color | null = null
  private backdropMesh?: Mesh
  /** floor that continues the backdrop (colour sampled from the image's bottom edge) */
  private floorMesh?: Mesh
  /** the folded-down bottom of the backdrop image (when "image floor = 3D floor" is on) */
  private floorCard?: Mesh
  private floorCardKey = ''
  /** 360° panorama projected onto a dome with a flat floor (GroundedSkybox) */
  private panoSky?: Mesh
  /** 360° panorama projected onto a room-shaped box (sizes measured from its depth) */
  private panoBox?: Mesh
  private panoRoom?: { front: number, back: number, left: number, right: number, floor: number, ceiling: number }
  /** Room sizes for the current panorama (from ai/pano_room.py); null = none known. */
  setPanoRoom(r: { front: number, back: number, left: number, right: number, floor: number, ceiling: number } | null) {
    this.panoRoom = r ?? undefined
    if (this.panoBox) { this.scene.remove(this.panoBox); this.panoBox.geometry.dispose(); this.panoBox = undefined }
    this.applyBackdrop()
  }
  get hasPanoRoom() { return Boolean(this.panoRoom) }
  /** the picture rebuilt in 3D from its depth map */
  private depthRoom?: Group
  private depthInfo?: { camHeight: number, anchor: Vector3, vfov: number, level: Quaternion }
  floorOn = true
  private helpersWanted = true
  backdrop: BackdropPlacement = { x: 0, z: -2.5, height: 3.2, turn: 0, flat: false }
  /** When selected, left-drag on the backdrop moves it along the floor instead of orbiting. */
  private backdropSel = false
  private backdropOutline?: LineSegments
  onBackdropMoved?: () => void
  /** A character was dragged on the floor (done = pointer released). */
  onObjectMoved?: (root: Object3D, done?: boolean) => void
  /** Shift + two-finger swipe (dx, dy in pixels) at a screen point. */
  /** R held: two-finger swipes turn/tilt the character (Alt is taken by Firefox: history + menu bar) */
  rotateHeld = false
  onShiftWheel?: (dx: number, dy: number, x: number, y: number, mode: 'move' | 'turn') => void
  /** screen-right direction on the floor (for moving characters left/right) */
  screenRight() { const f = new Vector3(); this.camera.getWorldDirection(f); f.y = 0; f.normalize(); return new Vector3(-f.z, 0, f.x) }

  /** The world object (character root / backdrop) under a screen point. */
  objectAt(x: number, y: number): Object3D | null {
    const r = this.renderer.domElement.getBoundingClientRect()
    const ray = new Raycaster()
    ray.setFromCamera(new Vector2((x - r.left) / r.width * 2 - 1, -(y - r.top) / r.height * 2 + 1), this.camera)
    let o: Object3D | null = ray.intersectObjects(this.world.children, true)[0]?.object ?? null
    while (o && o.parent !== this.world) o = o.parent
    return o
  }
  private dragging = false
  private tween?: { t: number, dur: number, fromPos: Vector3, toPos: Vector3, fromTarget: Vector3, toTarget: Vector3 }
  private gizmo: ViewHelper
  private helpers = new Group()
  private clock = new Clock()
  readonly lookTarget = new Object3D()

  constructor(private host: HTMLElement) {
    this.renderer = new WebGLRenderer({ antialias: true, alpha: true, stencil: true, powerPreference: 'high-performance', preserveDrawingBuffer: false })
    this.renderer.outputColorSpace = SRGBColorSpace
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    this.renderer.autoClear = false
    host.appendChild(this.renderer.domElement)

    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.12
    this.controls.screenSpacePanning = true
    this.controls.zoomToCursor = true
    this.controls.mouseButtons = { LEFT: MOUSE.ROTATE, MIDDLE: MOUSE.ROTATE, RIGHT: MOUSE.PAN } // Shift+drag pans
    this.renderer.domElement.addEventListener('contextmenu', e => e.preventDefault())
    this.renderer.domElement.addEventListener('auxclick', e => e.preventDefault()) // no middle-click paste/scroll
    this.renderer.domElement.addEventListener('mousedown', (e) => { if (e.button === 1) e.preventDefault() })

    const key = new DirectionalLight(0xffffff, Math.PI * 0.9); key.position.set(1, 2, 2)
    const rim = new DirectionalLight(0xffeef8, Math.PI * 0.35); rim.position.set(-1.5, 1.5, -2)
    this.scene.add(key, rim, new HemisphereLight(0xffffff, 0x888899, 0.9), this.world, this.helpers, this.lookTarget)

    // Blender-style floor: grey grid, red X axis, green "Y" (three's -Z is Blender's +Y).
    const grid = new GridHelper(20, 40, 0x555a66, 0x353943)
    ;(grid.material as LineBasicMaterial).transparent = true
    ;(grid.material as LineBasicMaterial).opacity = 0.6
    const axis = (a: Vector3, b: Vector3, c: number) => new Line(new BufferGeometry().setFromPoints([a, b]), new LineBasicMaterial({ color: c }))
    this.helpers.add(grid, axis(new Vector3(-10, 0.001, 0), new Vector3(10, 0.001, 0), 0xd9434f), axis(new Vector3(0, 0.001, 10), new Vector3(0, 0.001, -10), 0x7fbf3f))

    // Move things on the floor: Shift+drag a character (or the backdrop), or plain drag on a selected backdrop.
    // Sideways follows the pointer; up/down pushes it away from / toward the camera.
    host.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || (e.target as HTMLElement).closest?.('.bd-h')) return // resize handles do their own thing
      const r = this.renderer.domElement.getBoundingClientRect()
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) return
      const ray = new Raycaster()
      ray.setFromCamera(new Vector2((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1), this.camera)
      let o: Object3D | null = ray.intersectObjects(this.world.children, true)[0]?.object ?? null
      while (o && o.parent !== this.world) o = o.parent
      if (!o) return
      const isBackdrop = o === this.backdropMesh
      if (!(e.shiftKey || (isBackdrop && this.backdropSel))) return
      const target = o
      e.stopPropagation(); e.preventDefault()
      ;(e.target as HTMLElement).setPointerCapture?.(e.pointerId)
      this.dragging = true
      this.killInertia()
      let lx = e.clientX, ly = e.clientY
      const move = (ev: PointerEvent) => {
        const dx = ev.clientX - lx, dy = ev.clientY - ly; lx = ev.clientX; ly = ev.clientY
        const fwd = new Vector3(); this.camera.getWorldDirection(fwd); fwd.y = 0; fwd.normalize()
        const right = new Vector3(-fwd.z, 0, fwd.x)
        // metres per pixel at the object's distance, so it tracks the pointer sideways; depth moves a bit faster
        const k = 2 * Math.tan((FOV / 2) * Math.PI / 180) * this.camera.position.distanceTo(target.position) / Math.max(1, r.height) / (this.isOrtho ? this.ortho.zoom : 1)
        const mx = (right.x * dx - fwd.x * dy * 2) * k, mz = (right.z * dx - fwd.z * dy * 2) * k
        if (isBackdrop) { this.backdrop.x += mx; this.backdrop.z += mz; this.applyBackdrop() }
        else { target.position.x += mx; target.position.z += mz; this.onObjectMoved?.(target) }
      }
      const up = () => {
        window.removeEventListener('pointermove', move, true); window.removeEventListener('pointerup', up, true)
        window.setTimeout(() => { this.dragging = false }, 0)
        if (isBackdrop) this.onBackdropMoved?.(); else this.onObjectMoved?.(target, true)
      }
      window.addEventListener('pointermove', move, true); window.addEventListener('pointerup', up, true)
    }, { capture: true })

    // Touchpad like a phone: pinch = zoom, two-finger swipe = move the view (left/right = X, up/down = Y).
    // A real mouse wheel still zooms. Captured on the parent so it runs before OrbitControls.
    host.addEventListener('wheel', (e) => {
      if ((e.shiftKey || this.rotateHeld) && !e.ctrlKey && !e.altKey) { // Shift + two fingers: move the character · Alt + two fingers: turn her
        e.preventDefault(); e.stopPropagation()
        const k = e.deltaMode === 1 ? 16 : 1
        // some systems turn Shift+vertical scroll into horizontal: trust whichever axis actually moved
        this.onShiftWheel?.(e.deltaX * k, e.deltaY * k, e.clientX, e.clientY, this.rotateHeld ? 'turn' : 'move')
        return
      }
      if (e.ctrlKey) { // pinch arrives as ctrl+wheel
        e.preventDefault(); e.stopPropagation()
        this.pinchZoom(e.deltaY, e.clientX, e.clientY)
        return
      }
      const legacy = Math.abs((e as any).wheelDeltaY || 0)
      const mouseWheel = e.deltaMode === 1 || (e.deltaX === 0 && legacy > 0 && legacy % 120 === 0)
      if (mouseWheel) return // OrbitControls zooms
      e.preventDefault(); e.stopPropagation()
      const k = e.deltaMode === 1 ? 16 : 1
      this.nav('pan', -e.deltaX * k, -e.deltaY * k)
    }, { capture: true, passive: false })

    this.gizmo = this.makeGizmo()
    let gdown = { x: 0, y: 0 }
    this.renderer.domElement.addEventListener('pointerdown', (e) => { gdown = { x: e.clientX, y: e.clientY } })
    this.renderer.domElement.addEventListener('pointerup', (e) => {
      if (e.button === 0 && Math.hypot(e.clientX - gdown.x, e.clientY - gdown.y) < 4 && this.gizmo.handleClick(e)) this.onViewChange?.('')
    })

    // click (not drag) on a character selects it
    let down: { x: number, y: number } | null = null
    this.renderer.domElement.addEventListener('pointerdown', (e) => { if (e.button === 0) down = { x: e.clientX, y: e.clientY } })
    this.renderer.domElement.addEventListener('pointerup', (e) => {
      if (e.button !== 0 || !down || this.dragging || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4 || this.gizmo.animating) return
      down = null
      if (this.onViewClick?.(e.clientX, e.clientY)) return // e.g. dropping a camera, or clicking one
      const r = this.renderer.domElement.getBoundingClientRect()
      const ray = new Raycaster()
      ray.setFromCamera(new Vector2((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1), this.camera)
      const hit = ray.intersectObjects(this.world.children, true)[0]
      let o: Object3D | null = hit?.object ?? null
      while (o && o.parent !== this.world) o = o.parent
      this.onPick?.(o)
    })

    new ResizeObserver(() => this.resize()).observe(host)
    this.persp.position.set(0, 1.2, 3.2)
    this.controls.target.set(0, 1, 0)
    this.resize()
    this.renderer.setAnimationLoop(() => this.tick())
  }

  private makeGizmo() {
    const g = new ViewHelper(this.camera, this.renderer.domElement)
    g.center = this.controls.target
    Object.assign((g as any).location, { top: 0, right: 0, bottom: null }) // top-right, like Blender
    return g
  }

  /**
   * Phone-style pinch: zoom about the point between the fingers, 1:1 with the finger spread
   * (Chrome reports a pinch as ctrl+wheel with deltaY = -100·ln(scale)).
   */
  pinchZoom(deltaY: number, x: number, y: number) {
    const s = Math.exp(Math.max(-50, Math.min(50, deltaY)) / 100) // < 1 = fingers spread = closer
    const r = this.renderer.domElement.getBoundingClientRect()
    const ndc = new Vector2((x - r.left) / r.width * 2 - 1, -(y - r.top) / r.height * 2 + 1)
    this.killInertia()
    if (this.isOrtho) {
      // keep the point under the fingers fixed while the ortho zoom changes
      const before = new Vector3(ndc.x, ndc.y, 0).unproject(this.ortho)
      this.ortho.zoom = Math.max(0.05, Math.min(80, this.ortho.zoom / s)); this.ortho.updateProjectionMatrix()
      const after = new Vector3(ndc.x, ndc.y, 0).unproject(this.ortho)
      const shift = before.sub(after)
      this.camera.position.add(shift); this.controls.target.add(shift)
    }
    else {
      // the 3D point under the fingers, on the plane through the orbit centre facing the camera
      const ray = new Raycaster(); ray.setFromCamera(ndc, this.camera)
      const n = this.camera.getWorldDirection(new Vector3())
      const denom = ray.ray.direction.dot(n)
      const dist = denom > 1e-4 ? this.controls.target.clone().sub(ray.ray.origin).dot(n) / denom : this.camera.position.distanceTo(this.controls.target)
      const p = ray.ray.origin.clone().addScaledVector(ray.ray.direction, dist)
      const nd = this.camera.position.distanceTo(this.controls.target) * s
      if (nd < 0.05 || nd > 200) return
      // scaling camera + target about that point keeps it exactly under the fingers
      this.camera.position.sub(p).multiplyScalar(s).add(p)
      this.controls.target.sub(p).multiplyScalar(s).add(p)
    }
    this.currentView = ''
    this.controls.update()
  }

  /** On-screen nav buttons / keyboard: orbit, pan or zoom by a pixel drag amount. */
  nav(kind: 'orbit' | 'pan' | 'zoom', dx: number, dy: number) {
    const c = this.controls as any
    const h = this.renderer.domElement.clientHeight || 1
    if (kind === 'orbit') { c._rotateLeft(2 * Math.PI * dx / h); c._rotateUp(2 * Math.PI * dy / h) }
    else if (kind === 'pan') c._pan(dx, dy)
    else { const f = Math.pow(0.995, -dy); if (f > 1) c._dollyIn(f); else c._dollyOut(1 / f) } // drag up = zoom in
    this.currentView = ''
    this.controls.update()
    this.onViewChange?.(this.viewLabel())
  }

  showHelpers(on: boolean) { this.helpersWanted = on; this.helpers.visible = on && !(this.depthRoom?.visible) }

  private resize() {
    const w = Math.max(1, this.host.clientWidth), h = Math.max(1, this.host.clientHeight)
    this.renderer.setSize(w, h, false)
    this.persp.aspect = w / h
    this.persp.updateProjectionMatrix()
    this.fitOrtho()
    this.fitBackground()
  }

  /** Backdrop image fills the view like CSS background-size: cover (no stretching). */
  private fitBackground() {
    if (this.videoTex) { this.fitVideo(); return }
    const t = this.bgTexture
    const img = t?.image as { width: number, height: number } | undefined
    if (!t || !img?.width) return
    if (!this.backdrop.flat) { t.repeat.set(1, 1); t.offset.set(0, 0); return } // standing panel shows the whole image
    const view = this.host.clientWidth / Math.max(1, this.host.clientHeight)
    const pic = img.width / img.height
    if (pic > view) { t.repeat.set(view / pic, 1); t.offset.set((1 - view / pic) / 2, 0) }
    else { t.repeat.set(1, pic / view); t.offset.set(0, (1 - pic / view) / 2) }
  }

  private fitOrtho() {
    const w = Math.max(1, this.host.clientWidth), h = Math.max(1, this.host.clientHeight)
    const dist = this.camera.position.distanceTo(this.controls.target)
    const halfH = dist * Math.tan((FOV / 2) * Math.PI / 180)
    Object.assign(this.ortho, { top: halfH, bottom: -halfH, left: -halfH * w / h, right: halfH * w / h })
    this.ortho.updateProjectionMatrix()
  }

  get isOrtho() { return this.camera === this.ortho }

  /** Numpad 5: swap perspective <-> orthographic, keeping the same view. */
  toggleOrtho(force?: boolean) {
    const toOrtho = force ?? !this.isOrtho
    if (toOrtho === this.isOrtho) return
    const from = this.camera
    const to = toOrtho ? this.ortho : this.persp
    if (toOrtho) { this.ortho.zoom = 1; to.position.copy(from.position); to.quaternion.copy(from.quaternion); this.camera = to; this.fitOrtho() }
    else {
      // keep the apparent size: move the perspective camera to the distance that matches ortho zoom
      const dir = from.position.clone().sub(this.controls.target)
      const dist = dir.length() / (this.ortho.zoom || 1)
      to.position.copy(this.controls.target).add(dir.setLength(dist))
      to.quaternion.copy(from.quaternion)
      this.camera = to
    }
    this.controls.object = this.camera
    this.controls.update()
    this.gizmo.dispose(); this.gizmo = this.makeGizmo()
    this.onViewChange?.(this.viewLabel())
  }

  /** Numpad 1/3/7 (+Ctrl for the opposite side). */
  setView(view: View) {
    const t = this.controls.target
    const d = this.camera.position.distanceTo(t)
    const dir = { front: [0, 0, 1], back: [0, 0, -1], right: [1, 0, 0], left: [-1, 0, 0], top: [0, 1, 0], bottom: [0, -1, 0] }[view]
    this.camera.position.set(t.x + dir[0] * d, t.y + dir[1] * d, t.z + dir[2] * d)
    if (view === 'top' || view === 'bottom') this.camera.position.z += 1e-4 * d // avoid gimbal flip
    this.camera.lookAt(t)
    this.controls.update()
    this.currentView = view
    this.onViewChange?.(this.viewLabel())
  }
  private currentView: View | '' = ''
  viewLabel() { return `${this.currentView ? this.currentView[0].toUpperCase() + this.currentView.slice(1) + ' ' : 'User '}${this.isOrtho ? 'Orthographic' : 'Perspective'}` }

  /** Numpad 9: look from the opposite side. */
  flipView() {
    const t = this.controls.target
    this.camera.position.sub(t).negate().add(t)
    this.controls.update()
    const opp: Record<string, View> = { front: 'back', back: 'front', left: 'right', right: 'left', top: 'bottom', bottom: 'top' }
    if (this.currentView) this.currentView = opp[this.currentView]
    this.onViewChange?.(this.viewLabel())
  }

  /** Numpad 2/4/6/8: orbit in 15° steps. */
  orbitStep(dTheta: number, dPhi: number) {
    const t = this.controls.target
    const s = new Spherical().setFromVector3(this.camera.position.clone().sub(t))
    s.theta += dTheta; s.phi = Math.min(Math.PI - 1e-3, Math.max(1e-3, s.phi + dPhi))
    this.camera.position.copy(new Vector3().setFromSpherical(s).add(t))
    this.controls.update()
    this.currentView = ''
    this.onViewChange?.(this.viewLabel())
  }

  /** Numpad + / -. */
  zoomStep(factor: number) {
    if (this.isOrtho) { this.ortho.zoom = Math.max(0.05, this.ortho.zoom / factor); this.ortho.updateProjectionMatrix() }
    else { const t = this.controls.target; this.camera.position.sub(t).multiplyScalar(factor).add(t) }
    this.controls.update()
  }

  /** Numpad . / Home: frame the character (or everything in the world). */
  focus(all = false) {
    const box = new Box3().setFromObject(all || !this.vrm ? this.world : this.vrm.scene)
    if (box.isEmpty()) return
    const center = box.getCenter(new Vector3())
    const size = box.getSize(new Vector3()).length()
    const dir = this.camera.position.clone().sub(this.controls.target).normalize()
    const dist = size / (2 * Math.tan((FOV / 2) * Math.PI / 180)) * 1.05
    this.controls.target.copy(center)
    this.camera.position.copy(center).add(dir.multiplyScalar(dist))
    if (this.isOrtho) { this.ortho.zoom = 1; this.fitOrtho() }
    this.controls.update()
  }

  /** Colour (or nothing) behind everything. */
  setBackground(bg: Background) {
    this.bgColor = bg.mode === 'color' ? new Color(bg.color) : null
    this.applyBackdrop()
  }

  /** Backdrop image as a set piece standing on the floor; null removes it. */
  async setBackdropImage(url: string | null) {
    const t = url ? await new TextureLoader().loadAsync(url) : undefined
    this.bgTexture?.dispose()
    this.bgTexture = t
    if (t) { t.colorSpace = SRGBColorSpace; t.anisotropy = this.renderer.capabilities.getMaxAnisotropy() }
    if (!this.backdropMesh) {
      this.backdropMesh = new Mesh(new PlaneGeometry(1, 1), new MeshBasicMaterial({ side: DoubleSide, toneMapped: false }))
      this.backdropMesh.name = 'backdrop'
      this.world.add(this.backdropMesh)
    }
    const m = this.backdropMesh.material as MeshBasicMaterial
    m.map = t ?? null; m.needsUpdate = true
    if (!this.floorMesh) {
      this.floorMesh = new Mesh(new PlaneGeometry(60, 60), new MeshBasicMaterial({ toneMapped: false }))
      this.floorMesh.rotation.x = -Math.PI / 2
      this.floorMesh.position.y = -0.002
      this.floorMesh.name = 'floor'
      this.floorMesh.raycast = () => {} // never picked or dragged
      this.scene.add(this.floorMesh)
    }
    if (t) (this.floorMesh.material as MeshBasicMaterial).color.copy(bottomColor(t))
    this.applyBackdrop()
  }

  get hasBackdrop() { return Boolean(this.bgTexture) }
  /** The point on the floor (y = 0) under a screen position, or null (for "double-click to place"). */
  floorAt(x: number, y: number): Vector3 | null {
    const r = this.renderer.domElement.getBoundingClientRect()
    const ray = new Raycaster()
    ray.setFromCamera(new Vector2((x - r.left) / r.width * 2 - 1, -(y - r.top) / r.height * 2 + 1), this.camera)
    const d = ray.ray.direction
    if (d.y >= -1e-4) return null
    return ray.ray.origin.clone().addScaledVector(d, -ray.ray.origin.y / d.y)
  }
  setFloor(on: boolean) { this.floorOn = on; this.applyBackdrop() }
  get backdropObject() { return this.backdropMesh }

  selectBackdrop(on: boolean) {
    this.backdropSel = on && Boolean(this.backdropMesh?.visible)
    if (this.backdropMesh && !this.backdropOutline) {
      this.backdropOutline = new LineSegments(new EdgesGeometry(new PlaneGeometry(1, 1)), new LineBasicMaterial({ color: 0xff7ac0, depthTest: false }))
      this.backdropOutline.renderOrder = 10
      this.backdropOutline.raycast = () => {} // visual only — never catches clicks
      this.backdropMesh.add(this.backdropOutline)
    }
    if (this.backdropOutline) this.backdropOutline.visible = this.backdropSel
  }
  get backdropSelected() { return this.backdropSel }

  // ---------- window-style handles on the selected backdrop ----------
  private handleBox?: HTMLElement
  private static HANDLES = ['tl', 't', 'tr', 'l', 'r', 'bl', 'br'] as const
  /** corners of the backdrop panel in world space: [bottom-left, bottom-right, top-right, top-left] */
  private panelCorners() {
    const m = this.backdropMesh!
    m.updateMatrixWorld()
    return [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]].map(([x, y]) => new Vector3(x, y, 0).applyMatrix4(m.matrixWorld))
  }
  private toScreen(v: Vector3) {
    const p = v.clone().project(this.camera)
    return { x: (p.x + 1) / 2 * this.host.clientWidth, y: (1 - p.y) / 2 * this.host.clientHeight, behind: p.z > 1 }
  }
  private ensureHandles() {
    if (this.handleBox) return this.handleBox
    const box = document.createElement('div')
    box.className = 'bd-handles'
    box.innerHTML = '<svg class="bd-frame"><polygon /></svg>' + Stage.HANDLES.map(h => `<i class="bd-h ${h}" data-h="${h}"></i>`).join('')
    this.host.appendChild(box)
    box.querySelectorAll<HTMLElement>('.bd-h').forEach(el => el.addEventListener('pointerdown', e => this.dragHandle(e, el.dataset.h!)))
    this.handleBox = box
    return box
  }
  private updateHandles() {
    const show = this.backdropSel && this.backdropMesh?.visible
    if (!show) { if (this.handleBox) this.handleBox.hidden = true; return }
    const box = this.ensureHandles()
    box.hidden = false
    const [bl, br, tr, tl] = this.panelCorners().map(v => this.toScreen(v))
    const mid = (a: { x: number, y: number }, b: { x: number, y: number }) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 })
    const at: Record<string, { x: number, y: number }> = { tl, tr, bl, br, t: mid(tl, tr), l: mid(tl, bl), r: mid(tr, br) }
    box.querySelector('polygon')!.setAttribute('points', [bl, br, tr, tl].map(p => `${p.x},${p.y}`).join(' '))
    box.querySelectorAll<HTMLElement>('.bd-h').forEach((el) => { const p = at[el.dataset.h!]; el.style.transform = `translate(${p.x}px, ${p.y}px)` })
  }
  /** Where the pointer hits the backdrop's own plane, in panel units (x across from centre, y up from the floor). */
  private pointerOnPanel(cx: number, cy: number) {
    const m = this.backdropMesh!
    const r = this.renderer.domElement.getBoundingClientRect()
    const ray = new Raycaster()
    ray.setFromCamera(new Vector2((cx - r.left) / r.width * 2 - 1, -(cy - r.top) / r.height * 2 + 1), this.camera)
    const normal = new Vector3(0, 0, 1).applyQuaternion(m.quaternion)
    const denom = ray.ray.direction.dot(normal)
    if (Math.abs(denom) < 1e-5) return null
    const center = new Vector3(this.backdrop.x, 0, this.backdrop.z)
    const t = center.clone().sub(ray.ray.origin).dot(normal) / denom
    if (t < 0) return null
    const hit = ray.ray.origin.clone().addScaledVector(ray.ray.direction, t)
    const across = new Vector3(1, 0, 0).applyQuaternion(m.quaternion)
    return { x: hit.clone().sub(center).dot(across), y: hit.y, across }
  }
  /**
   * Window-style resizing. Edges stretch one direction (left/right = width, top = height); corners resize both,
   * keeping the current shape unless Shift is held. The opposite edge stays put; the bottom stays on the floor.
   */
  private dragHandle(e: PointerEvent, h: string) {
    e.preventDefault(); e.stopPropagation()
    const img = this.bgTexture?.image as { width: number, height: number } | undefined
    if (!img?.width) return
    ;(e.target as HTMLElement).setPointerCapture(e.pointerId)
    this.dragging = true; this.killInertia()
    const start = this.pointerOnPanel(e.clientX, e.clientY)
    if (!start) return
    const across = start.across
    const H0 = this.backdrop.height, W0 = this.backdrop.width ?? H0 * img.width / img.height
    const shape = W0 / H0
    const left0 = -W0 / 2, right0 = W0 / 2
    const cx0 = this.backdrop.x, cz0 = this.backdrop.z
    const wallK = 1 - (this.backdrop.floorLine ?? 0) // only this share of the image stands up as wall
    const minS = 0.2
    const move = (ev: PointerEvent) => {
      const p = this.pointerOnPanel(ev.clientX, ev.clientY)
      if (!p) return
      const free = ev.shiftKey
      let left = left0, right = right0, height = H0
      const top = Math.max(minS, p.y / wallK)
      if (h === 't') height = top
      else if (h === 'l') left = Math.min(right0 - minS, p.x)
      else if (h === 'r') right = Math.max(left0 + minS, p.x)
      else {
        const isLeft = h === 'tl' || h === 'bl', isTop = h === 'tl' || h === 'tr'
        let w = isLeft ? right0 - p.x : p.x - left0
        w = Math.max(minS, w)
        if (free) { if (isTop) height = top }
        else height = Math.max(minS, isTop ? Math.max(top, w / shape) : w / shape)
        if (!free) w = height * shape
        if (isLeft) left = right0 - w; else right = left0 + w
      }
      const width = right - left
      const shift = (left + right) / 2 // keep the opposite edge where it was
      this.backdrop.height = +height.toFixed(3)
      this.backdrop.width = Math.abs(width / height - img.width / img.height) < 0.002 ? undefined : +width.toFixed(3)
      this.backdrop.x = +(cx0 + across.x * shift).toFixed(3)
      this.backdrop.z = +(cz0 + across.z * shift).toFixed(3)
      this.applyBackdrop()
    }
    const up = () => {
      window.removeEventListener('pointermove', move, true); window.removeEventListener('pointerup', up, true)
      window.setTimeout(() => { this.dragging = false }, 0)
      this.onBackdropMoved?.()
    }
    window.addEventListener('pointermove', move, true); window.addEventListener('pointerup', up, true)
  }
  /** Undo any stretching: back to the picture's own shape (same height). */
  resetBackdropShape() { delete this.backdrop.width; this.applyBackdrop(); this.onBackdropMoved?.() }

  // ---------- 3D from exactly what the camera sees ----------
  /** the camera a "3D from this view" room was made from (looking through it shows exactly what was framed) */
  private viewSource?: { pos: Vector3, target: Vector3, fov: number }
  /**
   * The flat backdrop exactly as the camera sees it right now — nothing else (no characters, grid, floor or
   * background; outside the picture stays transparent). This is what the depth is made from.
   */
  captureBackdropView(maxW = 1280) {
    // whatever shows the set: the standing picture, the 360° panorama (dome or room box) or the 3D photo room
    const keep = [this.backdropMesh, this.depthRoom, this.floorCard].filter(o => o?.visible) as Object3D[]
    if (this.isOrtho || !(keep.length || this.panoSky?.visible || this.panoBox?.visible)) return null
    const cam = this.persp
    const cw = this.renderer.domElement.width, ch = this.renderer.domElement.height
    const w = Math.min(maxW, cw), h = Math.max(16, Math.round(w * ch / cw))
    const hidden: Object3D[] = []
    for (const o of this.world.children) if (!keep.includes(o) && o.visible) { o.visible = false; hidden.push(o) }
    const others = [this.helpers, this.camGroup, this.floorMesh, this.portalMesh].filter(Boolean) as Object3D[]
    const was = others.map(o => o.visible); others.forEach(o => { o.visible = false })
    const bg = this.scene.background; this.scene.background = null
    const clear = new Color(); this.renderer.getClearColor(clear); const clearA = this.renderer.getClearAlpha()
    this.renderer.setClearColor(0x000000, 0)
    const rt = new WebGLRenderTarget(w, h, { type: UnsignedByteType, stencilBuffer: true }); rt.texture.colorSpace = SRGBColorSpace
    const px = new Uint8Array(w * h * 4)
    try { this.renderer.setRenderTarget(rt); this.renderer.clear(); this.renderer.render(this.scene, cam); this.renderer.readRenderTargetPixels(rt, 0, 0, w, h, px) }
    finally {
      this.renderer.setRenderTarget(null); rt.dispose(); this.renderer.setClearColor(clear, clearA)
      hidden.forEach(o => { o.visible = true }); others.forEach((o, i) => { o.visible = was[i] }); this.scene.background = bg
    }
    const c = document.createElement('canvas'); c.width = w; c.height = h
    const g = c.getContext('2d')!, im = g.createImageData(w, h)
    for (let y = 0; y < h; y++) im.data.set(px.subarray((h - 1 - y) * w * 4, (h - y) * w * 4), y * w * 4) // WebGL rows are bottom-up
    g.putImageData(im, 0, 0)
    cam.updateMatrixWorld(true)
    const t = this.controls.target
    return {
      image: c.toDataURL('image/png'), w, h, fov: cam.fov, focal: h / 2 / Math.tan(cam.fov * Math.PI / 360),
      cam: cam.matrixWorld.toArray(), target: [t.x, t.y, t.z] as [number, number, number],
    }
  }
  /**
   * Build the 3D room from a captured view: every pixel goes back out along its own camera ray to its depth, so from
   * that camera the room looks exactly like what was framed. A back layer (objects removed, filled in) sits behind.
   */
  async buildViewRoom(v: { crop: string, depth: Float32Array, box: number[], W: number, H: number, gw: number, gh: number, focal: number, cam: number[], fov: number, target: number[] }) {
    await this.setDepth(null)
    if (!this.backdropMesh) return
    const camM = new Matrix4().fromArray(v.cam)
    const [x0, y0, x1, y1] = v.box, cw = x1 - x0, ch = y1 - y0
    const { gw, gh, focal, W, H } = v
    const build = (buf: Float32Array, cut: number, push = 1) => {
      const pos = new Float32Array(gw * gh * 3), uv = new Float32Array(gw * gh * 2), p = new Vector3()
      for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++) {
        const i = gy * gw + gx, D = buf[i] * push
        const px = x0 + (gx + 0.5) / gw * cw, py = y0 + (gy + 0.5) / gh * ch
        p.set((px - W / 2) / focal * D, -(py - H / 2) / focal * D, -D).applyMatrix4(camM)
        pos[i * 3] = p.x; pos[i * 3 + 1] = p.y; pos[i * 3 + 2] = p.z
        uv[i * 2] = (gx + 0.5) / gw; uv[i * 2 + 1] = 1 - (gy + 0.5) / gh
      }
      const idx: number[] = [], cutIdx: number[] = []
      const ok = (a: number, b: number, c: number) => { const lo = Math.min(buf[a], buf[b], buf[c]), hi = Math.max(buf[a], buf[b], buf[c]); return lo > 0 && hi / lo < cut }
      for (let gy = 0; gy < gh - 1; gy++) for (let gx = 0; gx < gw - 1; gx++) {
        const a = gy * gw + gx, b = a + 1, c = a + gw, d = c + 1
        ;(ok(a, c, b) ? idx : cutIdx).push(a, c, b)
        ;(ok(b, c, d) ? idx : cutIdx).push(b, c, d)
      }
      const geo = (ix: number[]) => { const g = new BufferGeometry(); g.setAttribute('position', new Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new Float32BufferAttribute(uv, 2)); g.setIndex(ix); return g }
      return { g: geo(idx), gc: geo(cutIdx) }
    }
    const load = async (url: string) => { const t = await new TextureLoader().loadAsync(url); t.colorSpace = SRGBColorSpace; t.anisotropy = this.renderer.capabilities.getMaxAnisotropy(); return t }
    const ftex = await load(v.crop)
    const group = new Group(); group.name = 'backdrop-room'; group.userData.viewRoom = true
    // no AI back layer (no LaMa): small depth steps stretch, so moving the camera a little never opens holes
    const front = build(v.depth, 1.35)
    const fm = new Mesh(front.g, new MeshBasicMaterial({ map: ftex, side: DoubleSide, toneMapped: false, transparent: true, alphaTest: 0.5 }))
    fm.material.userData.roomRole = 'surface'; fm.userData.ownMaterial = true; fm.raycast = () => {}
    const cm = new Mesh(front.gc, new MeshBasicMaterial({ map: ftex, side: DoubleSide, toneMapped: false, transparent: true, alphaTest: 0.5 }))
    cm.material.userData.roomRole = 'crack'; cm.renderOrder = 5; cm.userData.ownMaterial = true; cm.userData.keepMap = true; cm.raycast = () => {}
    group.add(fm, cm)
    this.world.add(group)
    this.depthRoom = group
    const camPos = new Vector3().setFromMatrixPosition(camM)
    this.viewSource = { pos: camPos, target: new Vector3(...(v.target as [number, number, number])), fov: v.fov }
    this.depthInfo = undefined
    this.applyBackdrop()
  }

  // ---------- the backdrop as a window into the 3D room ----------
  /** True when the 3D room was made from a framed view (Shift+Space goes back to that camera). */
  get isViewRoom() { return Boolean(this.viewSource && this.depthRoom) }
  /** Put the camera exactly here (no glide): used to bring back the view you had before a reload. */
  putCamera(pos: number[], target: number[], fov: number) {
    if (this.isOrtho) this.toggleOrtho(false)
    this.killInertia(); this.tween = undefined
    this.setLens(fov)
    this.camera.position.set(pos[0], pos[1], pos[2]); this.controls.target.set(target[0], target[1], target[2]); this.controls.update()
  }
  /** Show the 3D room only through the backdrop's rectangle (like looking through a window). */
  portalOn = true
  private portalMesh?: Mesh
  setPortal(on: boolean) { this.portalOn = on; this.applyRoomStencil() }
  /**
   * Stencil bits: 2 = inside the backdrop's frame (drawn first by an invisible copy of the backdrop rectangle),
   * 1 = a real room surface covers this pixel. Surfaces only draw inside the frame; the edge-crack filler only
   * draws inside the frame where no surface did.
   */
  private applyRoomStencil() {
    const room = this.depthRoom
    const active = Boolean(this.portalOn && room?.visible)
    if (!this.portalMesh) {
      this.portalMesh = new Mesh(new PlaneGeometry(1, 1), new MeshBasicMaterial({
        colorWrite: false, depthWrite: false, depthTest: false, side: DoubleSide,
        stencilWrite: true, stencilFunc: AlwaysStencilFunc, stencilRef: 2, stencilWriteMask: 2, stencilZPass: ReplaceStencilOp,
      }))
      this.portalMesh.name = 'backdrop-window'
      this.portalMesh.renderOrder = -10
      this.portalMesh.raycast = () => {}
      this.scene.add(this.portalMesh)
    }
    const img = this.bgTexture?.image as { width: number, height: number } | undefined
    const b = this.backdrop
    this.portalMesh.visible = active && Boolean(img?.width)
    if (img?.width) {
      const W = b.width ?? b.height * img.width / img.height
      this.portalMesh.scale.set(W, b.height, 1)
      this.portalMesh.position.set(b.x, b.height / 2, b.z)
      this.portalMesh.rotation.set(0, b.turn * Math.PI / 180, 0)
    }
    const setup = (m: MeshBasicMaterial) => {
      if (m.userData.roomRole === 'surface') {
        m.stencilWrite = true; m.stencilFunc = EqualStencilFunc; m.stencilZPass = ReplaceStencilOp; m.stencilWriteMask = 1
        m.stencilRef = active ? 3 : 1; m.stencilFuncMask = active ? 2 : 0
      }
      else if (m.userData.roomRole === 'crack') {
        m.stencilWrite = true; m.stencilFunc = EqualStencilFunc; m.stencilZPass = KeepStencilOp; m.stencilWriteMask = 0
        m.stencilRef = active ? 2 : 0; m.stencilFuncMask = active ? 3 : 1
      }
    }
    room?.traverse(o => { if (o instanceof Mesh) setup(o.material as MeshBasicMaterial) })
    if (this.backdropMesh) setup(this.backdropMesh.material as MeshBasicMaterial)
  }

  // ---------- 3D room from a depth map ----------
  /** The room's picture-camera spot on the floor (falls back to the backdrop's, for rooms saved before it had its own). */
  private get roomPose() { const b = this.backdrop; return b.room ?? { x: b.x, z: b.z, turn: b.turn } }
  /**
   * Line the 3D room up with the flat backdrop exactly as it's placed and sized: the picture's camera goes where its
   * frame covers the backdrop rectangle, the room is scaled so its floor is the stage floor, and from that camera
   * the room looks the same as the flat picture did.
   */
  alignRoomToPanel() {
    const di = this.depthInfo, b = this.backdrop
    if (!di) return
    const tanH = Math.tan(di.vfov * Math.PI / 360)
    const fwd = new Vector3(0, 0, -1).applyQuaternion(di.level)
    const pitch = Math.asin(Math.max(-1, Math.min(1, -fwd.y))) // how far the picture's camera looked down
    const H = b.height
    const D = H / (2 * tanH)                                   // distance at which the picture's frame is H tall
    const th = b.turn * Math.PI / 180
    const normal = new Vector3(Math.sin(th), 0, Math.cos(th))  // the side of the backdrop facing the stage
    const foot = new Vector3(b.x, 0, b.z).addScaledVector(normal, D * Math.cos(pitch))
    const camY = H / 2 + D * Math.sin(pitch)
    b.room = { x: +foot.x.toFixed(3), z: +foot.z.toFixed(3), turn: b.turn }
    b.depthScale = +(camY / di.camHeight).toFixed(4)
    this.applyBackdrop()
  }
  get hasDepthRoom() { return Boolean(this.depthRoom) }
  /** Build (or clear) the 3D room. Geometry is levelled so the floor is y = 0 and the photo's camera sits at (0, camHeight, 0) looking down -z. */
  async setDepth(dd: DepthData | null) {
    if (this.depthRoom) {
      this.world.remove(this.depthRoom)
      this.depthRoom.traverse((o) => { if (o instanceof Mesh) { o.geometry.dispose(); if (o.userData.ownMaterial) { if (!o.userData.keepMap) (o.material as MeshBasicMaterial).map?.dispose(); (o.material as MeshBasicMaterial).dispose() } } })
      this.depthRoom = undefined; this.depthInfo = undefined; this.viewSource = undefined
    }
    if (!dd || !this.backdropMesh) { this.applyBackdrop(); return }
    const { w, h } = dd
    const tx = Math.tan(dd.hfov * Math.PI / 360), ty = Math.tan(dd.vfov * Math.PI / 360)
    // level the room by the camera's forward/back tilt only — a sideways lean in the floor estimate would roll the whole room
    const n0 = dd.floor ? new Vector3(...(dd.floor.normal as [number, number, number])) : new Vector3(0, 1, 0)
    const n = new Vector3(0, n0.y, n0.z).normalize()
    const camH = dd.floor?.d ?? 1.4
    const level = new Quaternion().setFromUnitVectors(n.normalize(), new Vector3(0, 1, 0))
    /** depth map → levelled mesh; triangles across depth jumps bigger than `cut` are dropped */
    const build = (buf: Float32Array, cut: number, push = 1) => {
      const pos = new Float32Array(w * h * 3), uv = new Float32Array(w * h * 2)
      const p = new Vector3()
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = y * w + x, D = buf[i] * push
        const u = (x + 0.5) / w * 2 - 1, v = 1 - (y + 0.5) / h * 2
        p.set(u * tx * D, v * ty * D, -D).applyQuaternion(level)
        pos[i * 3] = p.x; pos[i * 3 + 1] = p.y + camH; pos[i * 3 + 2] = p.z
        uv[i * 2] = (x + 0.5) / w; uv[i * 2 + 1] = 1 - (y + 0.5) / h
      }
      const idx: number[] = [], cutIdx: number[] = []
      const ok = (a: number, b: number, c: number) => { const lo = Math.min(buf[a], buf[b], buf[c]), hi = Math.max(buf[a], buf[b], buf[c]); return hi / lo < cut }
      for (let y = 0; y < h - 1; y++) for (let x = 0; x < w - 1; x++) {
        const a = y * w + x, b = a + 1, c = a + w, d = c + 1
        ;(ok(a, c, b) ? idx : cutIdx).push(a, c, b)
        ;(ok(b, c, d) ? idx : cutIdx).push(b, c, d)
      }
      const g = new BufferGeometry()
      g.setAttribute('position', new Float32BufferAttribute(pos, 3))
      g.setAttribute('uv', new Float32BufferAttribute(uv, 2))
      g.setIndex(idx)
      const gc = new BufferGeometry()
      gc.setAttribute('position', g.getAttribute('position')); gc.setAttribute('uv', g.getAttribute('uv'))
      gc.setIndex(cutIdx)
      return { g, pos, gc }
    }
    const group = new Group()
    group.name = 'backdrop-room'
    // front layer: the picture itself. With a filled-in back layer we can cut cleanly at object edges;
    // without one, small jumps stretch so camera moves don't open holes.
    const front = build(dd.buf, dd.bg ? 1.08 : 1.35)
    // real surfaces mark the pixels they cover (stencil = 1)...
    const mark = (m: MeshBasicMaterial) => { m.userData.roomRole = 'surface'; return m }
    mark(this.backdropMesh.material as MeshBasicMaterial)
    const fm = new Mesh(front.g, this.backdropMesh.material)
    fm.raycast = () => {} // she walks in it; clicks go to the floor
    group.add(fm)
    // ...and the pieces cut at object edges only fill pixels nothing else covered: no cracks from the picture's
    // own viewpoint, and when the camera moves the real surfaces (and the filled-in back layer) still win
    const crackMat = new MeshBasicMaterial({ map: (this.backdropMesh.material as MeshBasicMaterial).map, side: DoubleSide, toneMapped: false })
    crackMat.userData.roomRole = 'crack'
    const cm = new Mesh(front.gc, crackMat)
    cm.renderOrder = 5; cm.userData.ownMaterial = true; cm.userData.keepMap = true; cm.raycast = () => {}
    group.add(cm)
    if (dd.bg) { // back layer: objects removed, the wall/floor behind them filled in — shows through when the camera moves
      const tex = await new TextureLoader().loadAsync(dd.bg.image)
      tex.colorSpace = SRGBColorSpace; tex.anisotropy = this.renderer.capabilities.getMaxAnisotropy()
      const back = build(dd.bg.buf, 1.6, 1.003)
      const bm = new Mesh(back.g, mark(new MeshBasicMaterial({ map: tex, side: DoubleSide, toneMapped: false })))
      bm.userData.ownMaterial = true
      bm.raycast = () => {}
      group.add(bm)
    }
    this.world.add(group)
    this.depthRoom = group
    this.applyRoomStencil()
    const pos = front.pos
    // a good spot to stand: the floor a little in from the bottom-centre of the picture
    // a good spot to stand: on the floor 2.6 m straight ahead of the picture's camera (close enough to fill a shot)
    const ahead = new Vector3(0, 0, -1).applyQuaternion(level).setY(0).normalize()
    const ai = Math.round(h * 0.8) * w + Math.round(w / 2)
    const back = Math.hypot(pos[ai * 3], pos[ai * 3 + 2]) // don't put her past the floor the picture shows
    const anchor = ahead.multiplyScalar(Math.min(2.6, Math.max(1.2, back)))
    this.depthInfo = { camHeight: camH, anchor, vfov: dd.vfov, level: level.clone() }
    this.applyBackdrop()
  }
  /**
   * Put the room around a spot (her feet) and look at it through the picture's own camera.
   * yawDeg = which way the camera faces (0 = looking down -z); default keeps the current turn.
   */
  fitDepthRoom(feet: Vector3, yawDeg = this.roomPose.turn) {
    if (!this.depthInfo) return
    const k = this.backdrop.depthScale ?? 1, th = yawDeg * Math.PI / 180
    const a = this.depthInfo.anchor.clone().multiplyScalar(k).applyAxisAngle(new Vector3(0, 1, 0), th)
    this.backdrop.room = { x: +(feet.x - a.x).toFixed(3), z: +(feet.z - a.z).toFixed(3), turn: Math.round(yawDeg) }
    this.applyBackdrop()
    this.lookThroughPhoto(feet)
  }
  /**
   * Frame a character from the picture's own camera position: aim at her and zoom the lens so she fills the shot.
   * Zooming from the same spot can't reveal anything the picture didn't show, so there are no artifacts.
   */
  frameFromPhoto(feet: Vector3, height = 1.6) {
    if (!this.depthInfo) return
    const k = this.backdrop.depthScale ?? 1
    const rp = this.roomPose
    const cam = new Vector3(rp.x, this.depthInfo.camHeight * k, rp.z)
    const target = feet.clone().setY(height * 0.52)
    const dist = cam.distanceTo(target)
    const fov = 2 * Math.atan(height * 0.62 / dist) * 180 / Math.PI // head-to-toe plus a little room
    if (this.isOrtho) this.toggleOrtho(false)
    this.killInertia()
    this.setLens(Math.min(fov, this.depthInfo.vfov))
    this.tween = { t: 0, dur: 0.6, fromPos: this.camera.position.clone(), toPos: cam, fromTarget: this.controls.target.clone(), toTarget: target }
  }
  /** 360° panorama: stand where it was taken (its centre, at its camera height) and look around with a wide lens. */
  lookFromPanoCentre() {
    const h = this.panoRoom && this.backdrop.panoProjection !== 'dome' ? this.panoRoom.floor : (this.backdrop.panoHeight ?? 1.2)
    if (this.isOrtho) this.toggleOrtho(false)
    this.killInertia(); this.setLens(60)   // tested best of 5: wide 60°, eye at camera height, looking slightly down at the cast 1.6 m ahead
    this.tween = { t: 0, dur: 0.6, fromPos: this.camera.position.clone(), toPos: new Vector3(0, h, 0.05), fromTarget: this.controls.target.clone(), toTarget: new Vector3(0, h - 0.17, -1.6) }
  }
  /** Move the view to where the picture was taken from (that's where the 3D room looks perfect). */
  lookThroughPhoto(at?: Vector3) {
    if (this.viewSource) {
      const v = this.viewSource
      if (this.isOrtho) this.toggleOrtho(false)
      this.killInertia(); this.setLens(v.fov)
      this.tween = { t: 0, dur: 0.6, fromPos: this.camera.position.clone(), toPos: v.pos.clone(), fromTarget: this.controls.target.clone(), toTarget: v.target.clone() }
      return
    }
    if (!this.depthInfo) return
    const rp = this.roomPose
    const k = this.backdrop.depthScale ?? 1, th = rp.turn * Math.PI / 180
    const cam = new Vector3(rp.x, this.depthInfo.camHeight * k, rp.z)
    // exactly the direction the picture's camera looked (including its tilt), so this view lines up with the picture
    const fwd = new Vector3(0, 0, -1).applyQuaternion(this.depthInfo.level).applyAxisAngle(new Vector3(0, 1, 0), th)
    const dist = at ? Math.max(1, cam.clone().setY(0).distanceTo(at.clone().setY(0))) : 3
    const target = cam.clone().addScaledVector(fwd, dist)
    if (this.isOrtho) this.toggleOrtho(false)
    this.killInertia()
    this.setLens(this.depthInfo.vfov) // the picture's own lens, so this view IS the whole picture
    this.tween = { t: 0, dur: 0.6, fromPos: this.camera.position.clone(), toPos: cam, fromTarget: this.controls.target.clone(), toTarget: target }
  }
  private updateDepthRoom() {
    const b = this.backdrop, room = this.depthRoom
    const on = Boolean(room && b.depth && this.bgTexture && !b.flat)
    if (room) {
      room.visible = on
      const k = b.depthScale ?? 1
      if (!room.userData.viewRoom) {
        const rp = this.roomPose
        room.position.set(rp.x, 0, rp.z); room.rotation.set(0, rp.turn * Math.PI / 180, 0); room.scale.setScalar(k)
      }
    }
    this.helpers.visible = this.helpersWanted && !on // the grid would draw over the room's own floor
    if (on) { this.backdropMesh!.visible = false; if (this.floorCard) this.floorCard.visible = false; if (this.backdropSel) this.selectBackdrop(false) }
  }

  // ---------- cameras dropped in the scene ----------
  private camGroup = new Group()
  private camSelected = ''
  /** Show the dropped cameras as little camera shapes with their viewing cone. */
  setCameraMarkers(list: StudioCamera[], selected = this.camSelected) {
    this.camSelected = selected
    if (!this.camGroup.parent) { this.camGroup.name = 'studio-cameras'; this.scene.add(this.camGroup) }
    for (const o of [...this.camGroup.children]) { this.camGroup.remove(o); o.traverse(m => { if ((m as Mesh).geometry) (m as Mesh).geometry.dispose() }) }
    for (const c of list) {
      const on = c.id === selected
      const col = on ? 0xffd34d : 0xff7ac0
      const g = new Group()
      const body = new Mesh(new BoxGeometry(0.16, 0.11, 0.2), new MeshBasicMaterial({ color: col }))
      const lens = new Mesh(new CylinderGeometry(0.035, 0.045, 0.07, 16), new MeshBasicMaterial({ color: 0x2b2140 }))
      lens.rotation.x = Math.PI / 2; lens.position.z = -0.13
      // viewing cone: 0.6 m long, the camera's own field of view (16:9-ish)
      const L = 0.6, th = Math.tan(c.fov * Math.PI / 360) * L, tw = th * 16 / 9
      const pts = [0, 0, 0, -tw, th, -L, 0, 0, 0, tw, th, -L, 0, 0, 0, -tw, -th, -L, 0, 0, 0, tw, -th, -L,
        -tw, th, -L, tw, th, -L, tw, th, -L, tw, -th, -L, tw, -th, -L, -tw, -th, -L, -tw, -th, -L, -tw, th, -L]
      const cone = new LineSegments(new BufferGeometry().setAttribute('position', new Float32BufferAttribute(pts, 3)), new LineBasicMaterial({ color: col }))
      g.add(body, lens, cone)
      g.position.set(...c.pos)
      g.lookAt(new Vector3(...c.target))
      g.userData.cameraId = c.id
      g.traverse(o => { o.userData.cameraId = c.id })
      this.camGroup.add(g)
    }
  }
  /** The dropped camera under a screen point, if any. */
  cameraAt(x: number, y: number): string | null {
    const r = this.renderer.domElement.getBoundingClientRect()
    const ray = new Raycaster()
    ray.setFromCamera(new Vector2((x - r.left) / r.width * 2 - 1, -(y - r.top) / r.height * 2 + 1), this.camera)
    const hit = ray.intersectObjects(this.camGroup.children, true).find(h => h.object.userData.cameraId)
    return hit ? hit.object.userData.cameraId : null
  }
  /** Fly to a dropped camera and look through it. */
  /** Vertical field of view of the studio camera (degrees). */
  setLens(fov: number) { this.persp.fov = Math.max(10, Math.min(100, fov)); this.persp.updateProjectionMatrix() }
  lookThroughCamera(c: StudioCamera) {
    if (this.isOrtho) this.toggleOrtho(false)
    this.killInertia()
    this.setLens(c.fov)
    this.tween = { t: 0, dur: 0.6, fromPos: this.camera.position.clone(), toPos: new Vector3(...c.pos), fromTarget: this.controls.target.clone(), toTarget: new Vector3(...c.target) }
  }
  /** The view you're looking through right now, as a camera. */
  viewAsCamera(): { pos: [number, number, number], target: [number, number, number], fov: number } {
    const p = this.camera.position, t = this.controls.target
    return { pos: [+p.x.toFixed(3), +p.y.toFixed(3), +p.z.toFixed(3)], target: [+t.x.toFixed(3), +t.y.toFixed(3), +t.z.toFixed(3)], fov: this.persp.fov }
  }
  showCameraMarkers(on: boolean) { this.camGroup.visible = on }

  // ---------- growing the room as you pan ----------
  /** shader that writes each pixel's distance along the camera axis (metres) instead of its colour */
  private viewDepthMat = new ShaderMaterial({
    side: DoubleSide,
    vertexShader: 'varying float vZ; void main(){ vec4 mv = modelViewMatrix * vec4(position, 1.0); vZ = -mv.z; gl_Position = projectionMatrix * mv; }',
    fragmentShader: 'varying float vZ; void main(){ gl_FragColor = vec4(vZ, 0.0, 0.0, 1.0); }',
  })
  /**
   * What the camera sees of the 3D room alone (no characters, no floor, no grid): colour, per-pixel depth,
   * and where the holes are (pixels the room doesn't cover yet). Camera pose is given in the room's own frame
   * so a saved piece stays put if the room is moved later.
   */
  captureRoomView(maxW = 960) {
    const room = this.depthRoom
    if (!room || !room.visible || this.isOrtho) return null
    const cam = this.persp
    const cw = this.renderer.domElement.width, ch = this.renderer.domElement.height
    const w = Math.min(maxW, cw), h = Math.max(16, Math.round(w * ch / cw))
    const hidden: Object3D[] = []
    for (const o of this.world.children) if (o !== room && o.visible) { o.visible = false; hidden.push(o) }
    const portal = this.portalOn; this.portalOn = false; this.applyRoomStencil()
    const helpers = this.helpers.visible, floor = this.floorMesh?.visible, bg = this.scene.background, cams = this.camGroup.visible
    this.camGroup.visible = false
    this.helpers.visible = false; if (this.floorMesh) this.floorMesh.visible = false; this.scene.background = null
    const clear = new Color(); this.renderer.getClearColor(clear); const clearA = this.renderer.getClearAlpha()
    this.renderer.setClearColor(0x000000, 0)
    const rtC = new WebGLRenderTarget(w, h, { type: UnsignedByteType, stencilBuffer: true }); rtC.texture.colorSpace = SRGBColorSpace
    const rtD = new WebGLRenderTarget(w, h, { type: FloatType, stencilBuffer: true })
    const rgba = new Uint8Array(w * h * 4), dep = new Float32Array(w * h * 4)
    try {
      this.renderer.setRenderTarget(rtC); this.renderer.clear(); this.renderer.render(this.scene, cam)
      this.renderer.readRenderTargetPixels(rtC, 0, 0, w, h, rgba)
      this.scene.overrideMaterial = this.viewDepthMat
      this.renderer.setRenderTarget(rtD); this.renderer.clear(); this.renderer.render(this.scene, cam)
      this.renderer.readRenderTargetPixels(rtD, 0, 0, w, h, dep)
    }
    finally {
      this.scene.overrideMaterial = null
      this.renderer.setRenderTarget(null); rtC.dispose(); rtD.dispose()
      this.renderer.setClearColor(clear, clearA)
      for (const o of hidden) o.visible = true
      this.helpers.visible = helpers; if (this.floorMesh && floor !== undefined) this.floorMesh.visible = floor; this.scene.background = bg; this.camGroup.visible = cams
      this.portalOn = portal; this.applyRoomStencil()
    }
    // WebGL rows come bottom-up: flip, and collect holes
    const canvas = document.createElement('canvas'); canvas.width = w; canvas.height = h
    const g = canvas.getContext('2d')!, im = g.createImageData(w, h)
    const depth = new Float32Array(w * h), mask = document.createElement('canvas'); mask.width = w; mask.height = h
    const mg = mask.getContext('2d')!, mm = mg.createImageData(w, h)
    let holes = 0
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const src = (h - 1 - y) * w + x, dst = y * w + x
      const a = rgba[src * 4 + 3]
      const hole = a < 250
      im.data[dst * 4] = rgba[src * 4]; im.data[dst * 4 + 1] = rgba[src * 4 + 1]; im.data[dst * 4 + 2] = rgba[src * 4 + 2]; im.data[dst * 4 + 3] = 255
      depth[dst] = hole ? 0 : dep[src * 4]
      const v = hole ? 255 : 0; mm.data[dst * 4] = v; mm.data[dst * 4 + 1] = v; mm.data[dst * 4 + 2] = v; mm.data[dst * 4 + 3] = 255
      if (hole) holes++
    }
    g.putImageData(im, 0, 0); mg.putImageData(mm, 0, 0)
    room.updateMatrixWorld(true); cam.updateMatrixWorld(true)
    const camLocal = new Matrix4().copy(room.matrixWorld).invert().multiply(cam.matrixWorld)
    const focal = h / 2 / Math.tan(cam.fov * Math.PI / 360)
    return { w, h, focal, cam: camLocal.toArray(), holes: holes / (w * h), image: canvas.toDataURL('image/jpeg', 0.92), mask: mask.toDataURL('image/png'), depth }
  }

  /** Add (or replace) a piece of the room made from a filled view: only the parts that were holes become new geometry. */
  async addRoomPatch(id: number, p: { image: string, depth: Float32Array, mask: Uint8Array, w: number, h: number, focal: number, cam: number[] }) {
    const room = this.depthRoom
    if (!room) return
    const tex = await new TextureLoader().loadAsync(p.image)
    tex.colorSpace = SRGBColorSpace; tex.anisotropy = this.renderer.capabilities.getMaxAnisotropy()
    const { w, h, focal, depth, mask } = p
    const camM = new Matrix4().fromArray(p.cam)
    const S = 2 // one vertex every 2 pixels
    const gw = Math.floor((w - 1) / S) + 1, gh = Math.floor((h - 1) / S) + 1
    const pos = new Float32Array(gw * gh * 3), uv = new Float32Array(gw * gh * 2), dv = new Float32Array(gw * gh), hv = new Uint8Array(gw * gh)
    const v = new Vector3()
    for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++) {
      const x = Math.min(w - 1, gx * S), y = Math.min(h - 1, gy * S), i = gy * gw + gx, k = y * w + x
      const D = depth[k]
      v.set((x + 0.5 - w / 2) / focal * D, -(y + 0.5 - h / 2) / focal * D, -D).applyMatrix4(camM)
      pos[i * 3] = v.x; pos[i * 3 + 1] = v.y; pos[i * 3 + 2] = v.z
      uv[i * 2] = (x + 0.5) / w; uv[i * 2 + 1] = 1 - (y + 0.5) / h
      dv[i] = D; hv[i] = mask[k] > 127 ? 1 : 0
    }
    // Seam fix: the new piece reaches a few pixels further than the holes (so it tucks in behind the old edges),
    // and along that rim its points are pushed back to the farthest depth nearby, so it sits BEHIND objects whose
    // outline borders the hole instead of leaving a gap between them and the wall.
    const R = 4
    const near = new Uint8Array(gw * gh), farD = new Float32Array(dv)
    for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++) {
      let any = 0, mx = dv[gy * gw + gx]
      for (let yy = Math.max(0, gy - R); yy <= Math.min(gh - 1, gy + R); yy++) for (let xx = Math.max(0, gx - R); xx <= Math.min(gw - 1, gx + R); xx++) {
        const j = yy * gw + xx; if (hv[j]) any = 1; if (dv[j] > mx) mx = dv[j]
      }
      const i = gy * gw + gx; near[i] = any
      if (any && !hv[i] && mx > dv[i]) { // rim point that isn't a hole: move it back along its own ray
        const x = Math.min(w - 1, gx * S), y = Math.min(h - 1, gy * S)
        v.set((x + 0.5 - w / 2) / focal * mx, -(y + 0.5 - h / 2) / focal * mx, -mx).applyMatrix4(camM)
        pos[i * 3] = v.x; pos[i * 3 + 1] = v.y; pos[i * 3 + 2] = v.z; farD[i] = mx
      }
    }
    dv.set(farD)
    const idx: number[] = []
    for (let gy = 0; gy < gh - 1; gy++) for (let gx = 0; gx < gw - 1; gx++) {
      const a = gy * gw + gx, b = a + 1, c = a + gw, d = c + 1
      if (!(near[a] || near[b] || near[c] || near[d])) continue // only where the room had nothing (plus a rim)
      const lo = Math.min(dv[a], dv[b], dv[c], dv[d]), hi = Math.max(dv[a], dv[b], dv[c], dv[d])
      if (lo <= 0 || hi / lo > 1.2) continue // don't bridge depth jumps
      const o = p.cam // the camera this piece was seen from (translation part of its matrix)
      if (facesSource(pos, a, c, b, o[12], o[13], o[14])) idx.push(a, c, b)
      if (facesSource(pos, b, c, d, o[12], o[13], o[14])) idx.push(b, c, d)
    }
    const geo = new BufferGeometry()
    geo.setAttribute('position', new Float32BufferAttribute(pos, 3))
    geo.setAttribute('uv', new Float32BufferAttribute(uv, 2))
    geo.setIndex(idx)
    const mesh = new Mesh(geo, new MeshBasicMaterial({ map: tex, side: DoubleSide, toneMapped: false, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 4, }))
    ;(mesh.material as MeshBasicMaterial).userData.roomRole = 'surface'
    mesh.name = `room-patch-${id}`
    mesh.userData.ownMaterial = true
    mesh.raycast = () => {}
    const old = room.getObjectByName(mesh.name)
    if (old instanceof Mesh) { room.remove(old); old.geometry.dispose(); (old.material as MeshBasicMaterial).map?.dispose(); (old.material as MeshBasicMaterial).dispose() }
    room.add(mesh)
    this.applyRoomStencil()
  }
  clearRoomPatches() {
    const room = this.depthRoom; if (!room) return
    for (const o of [...room.children]) if (o.name.startsWith('room-patch-') && o instanceof Mesh) {
      room.remove(o); o.geometry.dispose(); (o.material as MeshBasicMaterial).map?.dispose(); (o.material as MeshBasicMaterial).dispose()
    }
  }

  /** Guess where the floor meets the wall in the current image (fraction from the bottom). */
  guessFloorLine() { return this.bgTexture ? guessFloorLine(this.bgTexture) : 0.25 }
  /** Line the folded image floor up with a camera position (default: the camera you're looking through). */
  syncFloor(camPos = this.camera.position) {
    const b = this.backdrop, th = b.turn * Math.PI / 180
    const v = camPos.clone().sub(new Vector3(b.x, 0, b.z))
    const across = v.x * Math.cos(th) - v.z * Math.sin(th)
    const front = v.x * Math.sin(th) + v.z * Math.cos(th)
    b.floorCam = [+across.toFixed(3), +camPos.y.toFixed(3), +front.toFixed(3)]
    this.applyBackdrop()
  }

  /**
   * The bottom of the image, laid flat on the floor in front of the wall. Each point is placed where the
   * matched camera's line of sight through the flat picture would hit the floor, so from that camera
   * the picture looks exactly as before, but now characters stand on its floor and walk into it.
   */
  private updateFloorCard() {
    const t = this.bgTexture, img = t?.image as { width: number, height: number } | undefined
    const b = this.backdrop, f = b.floorLine ?? 0
    const on = Boolean(t && img?.width && !b.flat && f > 0 && this.backdropMesh?.visible)
    if (!on) { if (this.floorCard) this.floorCard.visible = false; return }
    if (!this.floorCard) {
      this.floorCard = new Mesh(new BufferGeometry(), this.backdropMesh!.material)
      this.floorCard.name = 'backdrop-floor'
      this.floorCard.raycast = () => {} // characters stand on it; clicks go to the floor underneath
      this.world.add(this.floorCard)
    }
    const card = this.floorCard
    card.visible = true
    card.position.set(b.x, 0.002, b.z)
    card.rotation.set(0, b.turn * Math.PI / 180, 0)
    const h = b.height, W = b.width ?? h * img!.width / img!.height, S = f * h
    const key = [h, W, f, ...(b.floorCam ?? [])].join(',')
    if (key === this.floorCardKey) return
    this.floorCardKey = key
    let [cx, yc, L] = b.floorCam ?? [0, 1.2, 4]
    const projective = yc > 0.05 && L > 0.2
    if (projective) L = Math.max(L, 0.3)
    const R = 48, C = 16
    const pos: number[] = [], uvs: number[] = [], idx: number[] = []
    for (let i = 0; i <= R; i++) {
      const s = S * i / R // how far below the floor line, in the flat picture
      const d = projective ? s * L / (yc + s) : s
      for (let j = 0; j <= C; j++) {
        const xp = -W / 2 + W * j / C
        const x = projective ? cx + (xp - cx) * (L - d) / L : xp
        pos.push(x, 0, d)
        uvs.push(j / C, f - s / h)
      }
    }
    for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) {
      const a = i * (C + 1) + j, b2 = a + 1, c = a + C + 1, d2 = c + 1
      idx.push(a, c, b2, b2, c, d2)
    }
    const g = new BufferGeometry()
    g.setAttribute('position', new Float32BufferAttribute(pos, 3))
    g.setAttribute('uv', new Float32BufferAttribute(uvs, 2))
    g.setIndex(idx)
    card.geometry.dispose()
    card.geometry = g
  }

  /** Move / size / turn the backdrop. The bottom edge stays on the floor. */
  placeBackdrop(p: Partial<BackdropPlacement>) {
    Object.assign(this.backdrop, p)
    this.applyBackdrop()
  }

  /** ✈ keyboard flying: don't re-aim the camera at the orbit target every frame. */
  freeFly = false
  private videoTex: VideoTexture | null = null
  /** A video (a camera move from the sequencer) filling the view behind the characters; null puts the backdrop back. */
  setVideoBackground(el: HTMLVideoElement | null) {
    if (el && this.videoTex?.image === el) return
    this.videoTex?.dispose(); this.videoTex = null
    if (el) { const t = new VideoTexture(el); t.colorSpace = SRGBColorSpace; this.videoTex = t }
    this.applyBackdrop()
  }
  /** The video's current frame changed while paused (a seek): show it. */
  videoFrameChanged() { if (this.videoTex) this.videoTex.needsUpdate = true }
  get videoBackground() { return this.videoTex?.image as HTMLVideoElement | undefined }
  private applyVideo() {
    const t = this.videoTex!
    for (const o of [this.backdropMesh, this.floorMesh, this.panoSky, this.panoBox, this.depthRoom, this.floorCard]) if (o) o.visible = false
    this.helpers.visible = false
    this.scene.background = t
    this.fitVideo()
  }
  private fitVideo() {
    const t = this.videoTex, el = t?.image as HTMLVideoElement | undefined
    if (!t || !el?.videoWidth) return
    const view = this.host.clientWidth / Math.max(1, this.host.clientHeight), pic = el.videoWidth / el.videoHeight
    if (pic > view) { t.repeat.set(view / pic, 1); t.offset.set((1 - view / pic) / 2, 0) }   // cover: fill the view, crop the rest
    else { t.repeat.set(1, pic / view); t.offset.set(0, (1 - pic / view) / 2) }
  }

  private applyBackdrop() {
    if (this.videoTex) { this.applyVideo(); return }
    const t = this.bgTexture
    const img = t?.image as { width: number, height: number } | undefined
    const flat = this.backdrop.flat && t
    if (this.backdropMesh) {
      this.backdropMesh.visible = Boolean(t && !this.backdrop.flat)
      if (this.floorMesh) this.floorMesh.visible = this.backdropMesh.visible && this.floorOn
      if (!this.backdropMesh.visible && this.backdropSel) this.selectBackdrop(false)
      if (img?.width) {
        const h = this.backdrop.height
        const f = this.backdrop.floorLine ?? 0
        const wallH = h * (1 - f)
        this.backdropMesh.scale.set(this.backdrop.width ?? h * img.width / img.height, wallH, 1)
        this.backdropMesh.position.set(this.backdrop.x, wallH / 2, this.backdrop.z) // bottom edge (or the floor line) on the floor
        this.backdropMesh.rotation.set(0, this.backdrop.turn * Math.PI / 180, 0)
        // the wall shows only the part of the image above the floor line
        const uv = this.backdropMesh.geometry.getAttribute('uv')
        if (uv.getY(2) !== f) { uv.setY(0, 1); uv.setY(1, 1); uv.setY(2, f); uv.setY(3, f); uv.needsUpdate = true }
      }
    }
    this.updateFloorCard()
    this.updateDepthRoom()
    this.applyRoomStencil()
    this.fitBackground()
    const pano = Boolean(this.backdrop.pano && t)
    if (t) {
      const want = UVMapping // the projected dome samples the picture by its own UVs (reflection mapping warped it)
      if (t.mapping !== want) { t.mapping = want; t.needsUpdate = true }
    }
    if (this.panoSky) this.panoSky.visible = pano
    if (this.panoBox) this.panoBox.visible = false
    if (pano && this.panoRoom && this.backdrop.panoProjection !== 'dome') { // room box: every point looks straight back at the panorama's centre
      if (this.backdropMesh) this.backdropMesh.visible = false
      if (this.floorMesh) this.floorMesh.visible = false
      if (this.depthRoom) this.depthRoom.visible = false
      if (this.floorCard) this.floorCard.visible = false
      if (this.panoSky) this.panoSky.visible = false
      const r = this.panoRoom
      if (!this.panoBox || this.panoBox.userData.tex !== t!.uuid) {
        if (this.panoBox) { this.scene.remove(this.panoBox); this.panoBox.geometry.dispose() }
        const w = r.left + r.right, hgt = r.floor + r.ceiling, d = r.front + r.back
        const geo = new BoxGeometry(w, hgt, d, 24, 24, 24)
        geo.translate((r.right - r.left) / 2, hgt / 2, (r.back - r.front) / 2) // camera centre at (0, floor, 0), floor at y = 0
        const mat = new ShaderMaterial({
          side: BackSide,
          uniforms: { uMap: { value: t }, uCenter: { value: new Vector3(0, r.floor, 0) }, uTurn: { value: 0 } },
          vertexShader: 'varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }',
          fragmentShader: `uniform sampler2D uMap; uniform vec3 uCenter; uniform float uTurn; varying vec3 vW;
            void main(){
              vec3 d = normalize(vW - uCenter);
              float c = cos(uTurn), s = sin(uTurn);
              d = vec3(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
              vec2 uv = vec2(atan(d.x, -d.z) / 6.2831853 + 0.5, asin(clamp(d.y, -1.0, 1.0)) / 3.1415927 + 0.5);
              gl_FragColor = texture2D(uMap, uv);
              #include <colorspace_fragment>
            }`,
        })
        this.panoBox = new Mesh(geo, mat)
        this.panoBox.userData.tex = t!.uuid
        this.panoBox.raycast = () => {}
        this.scene.add(this.panoBox)
      }
      ;(this.panoBox.material as ShaderMaterial).uniforms.uTurn.value = (this.backdrop.panoTurn ?? 0) * Math.PI / 180
      this.panoBox.visible = true
      this.helpers.visible = false
      this.scene.background = this.bgColor
      return
    }
    if (pano) {  // 360° panorama, ground-projected: its floor lies flat at y = 0, so characters stand on it
      if (this.backdropMesh) this.backdropMesh.visible = false
      if (this.floorMesh) this.floorMesh.visible = false
      if (this.depthRoom) this.depthRoom.visible = false
      if (this.floorCard) this.floorCard.visible = false
      const h = this.backdrop.panoHeight ?? 1.2, r = this.backdrop.panoRadius ?? 8
      const key = `${t!.uuid}:${h}:${r}`
      if (!this.panoSky || this.panoSky.userData.key !== key) {
        if (this.panoSky) { this.scene.remove(this.panoSky); this.panoSky.geometry.dispose(); (this.panoSky.material as MeshBasicMaterial).dispose() }
        this.panoSky = new GroundedSkybox(t!, h, r, 512) // fine dome: straight lines stay straight
        this.panoSky.position.y = h // camera height above its flat floor -> floor at y = 0
        this.panoSky.userData.key = key
        this.panoSky.raycast = () => {}
        this.scene.add(this.panoSky)
      }
      this.panoSky.visible = true
      this.panoSky.rotation.y = (this.backdrop.panoTurn ?? 0) * Math.PI / 180
      this.helpers.visible = false // the grid would draw over the panorama's floor
      this.scene.background = this.bgColor
      return
    }
    this.helpers.visible = this.helpersWanted && !(this.depthRoom?.visible)
    this.scene.background = flat ? t! : this.bgColor
  }


  /** Load a VRM into the world (other characters stay). */
  async loadVRM(url: string, onProgress?: (pct: number) => void): Promise<VRM> {
    const loader = new GLTFLoader()
    loader.register(parser => new VRMLoaderPlugin(parser))
    const gltf = await loader.loadAsync(url, e => e.total && onProgress?.(Math.round(e.loaded / e.total * 100)))
    const vrm = gltf.userData.vrm as VRM | undefined
    if (!vrm) throw new Error('That file is not a VRM model.')
    VRMUtils.removeUnnecessaryVertices(gltf.scene)
    VRMUtils.combineSkeletons(gltf.scene)
    VRMUtils.rotateVRM0(vrm)
    vrm.scene.traverse(o => { o.frustumCulled = false })
    if (vrm.lookAt) {
      const proxy = new VRMLookAtQuaternionProxy(vrm.lookAt) // lets .vrma eye tracks drive the eyes
      proxy.name = 'lookAtQuaternionProxy'
      vrm.scene.add(proxy)
      vrm.lookAt.target = this.lookTarget
    }
    this.world.add(vrm.scene)
    vrm.update(0)
    return vrm
  }

  removeVRM(vrm: VRM) {
    this.world.remove(vrm.scene)
    VRMUtils.deepDispose(vrm.scene)
    if (this.vrm === vrm) this.vrm = undefined
  }

  /** Quick shots framed on the model's own bones, so any size of character fits. */
  /**
   * "Set up for recording": front view framing every character head-to-toe, then the backdrop
   * centred behind them, sized to fill the shot. `aspect` = width/height of the shot (9:16 → 0.5625).
   */
  arrangeForRecording(roots: Object3D[], aspect?: number) {
    const view = this.host.clientWidth / Math.max(1, this.host.clientHeight)
    const shot = Math.min(view, aspect ?? view) // the area that ends up in the video
    // everyone's outline
    const box = new Box3()
    for (const r of roots) { r.updateMatrixWorld(true); box.union(new Box3().setFromObject(r)) }
    if (box.isEmpty()) box.set(new Vector3(-0.3, 0, -0.2), new Vector3(0.3, 1.6, 0.2))
    const height = box.max.y * 1.12           // head-to-toe plus headroom
    const width = (box.max.x - box.min.x) * 1.25
    this.setLens(FOV) // recording framing is worked out for the studio's standard lens
    const tan = Math.tan((FOV / 2) * Math.PI / 180)
    const distH = height / 2 / tan
    const distW = width / 2 / (tan * shot)
    const dist = Math.max(distH, distW) + (box.max.z - box.min.z) / 2
    const target = new Vector3((box.min.x + box.max.x) / 2, height / 2 * 0.98, (box.min.z + box.max.z) / 2)
    const fromPos = this.camera.position.clone(), fromTarget = this.controls.target.clone()
    if (this.isOrtho) this.toggleOrtho(false)
    this.killInertia()
    const toPos = new Vector3(target.x, target.y, target.z + dist)
    this.tween = { t: 0, dur: 0.6, fromPos, toPos, fromTarget, toTarget: target.clone() }
    this.currentView = 'front'
    this.onViewChange?.(this.viewLabel())

    // backdrop: centred behind, bottom on the floor, big enough to cover the whole shot
    if (this.bgTexture) {
      const img = this.bgTexture.image as { width: number, height: number }
      const imgAspect = this.backdrop.width ? this.backdrop.width / this.backdrop.height : img?.width ? img.width / img.height : 1
      const bz = box.min.z - 0.1 // right behind her back
      const L = toPos.z - bz                          // camera → backdrop distance
      const halfH = L * tan, halfW = halfH * shot
      const top = toPos.y + halfH                     // highest point the camera sees at that distance
      const needH = top * 1.04
      const needW = halfW * 2 * 1.04
      const f = this.backdrop.floorLine ?? 0
      let h = Math.max(needH / (1 - f), needW / imgAspect)
      // with the image floor folded down, make it reach the bottom of the shot too (unless that would blow it up)
      if (f > 0) { const reach = (halfH - toPos.y) * 1.04 / f; if (reach > h && reach < h * 2) h = reach }
      this.placeBackdrop({ x: target.x, z: +bz.toFixed(2), height: +h.toFixed(2), turn: 0, flat: false, ...(this.backdrop.width ? { width: +(h * imgAspect).toFixed(3) } : {}) })
      if (f > 0) this.syncFloor(toPos)
      this.onBackdropMoved?.()
    }
  }

  /** What the camera sees right now, as a JPEG data URL (for the character's "eyes"). */
  snapshot(maxW = 768): string {
    this.renderer.render(this.scene, this.camera) // the drawing buffer is only valid right after a render
    const src = this.renderer.domElement
    const c = document.createElement('canvas')
    const k = Math.min(1, maxW / src.width); c.width = Math.round(src.width * k); c.height = Math.round(src.height * k)
    c.getContext('2d')!.drawImage(src, 0, 0, c.width, c.height)
    return c.toDataURL('image/jpeg', 0.85)
  }

  /** Stop any leftover orbit/pan glide (OrbitControls damping) so the camera lands exactly. */
  private killInertia() {
    const c = this.controls as any
    c._sphericalDelta?.set(0, 0, 0); c._panOffset?.set(0, 0, 0); c._scale = 1
  }

  frame(shot: Shot, smooth = false) {
    this.killInertia()
    const fromPos = this.camera.position.clone(), fromTarget = this.controls.target.clone()
    const h = this.vrm?.humanoid
    const at = (b: string, fb: number) => {
      const n = h?.getNormalizedBoneNode(b as any)
      return n ? n.getWorldPosition(new Vector3()) : new Vector3(0, fb, 0)
    }
    this.vrm?.scene.updateMatrixWorld(true)
    const head = at('head', 1.4), hips = at('hips', 0.9), chest = at('upperChest', 1.2)
    const ground = this.vrm?.scene.position.y ?? 0
    // real outline (ears, hats, hair) — not just the head bone
    const box = this.vrm ? new Box3().setFromObject(this.vrm.scene) : null
    const height = Math.max(head.y + 0.15, box && !box.isEmpty() ? box.max.y : 0) - ground
    let target: Vector3, dist: number
    if (shot === 'face') { target = head.clone().add(new Vector3(0, 0.05, 0)); dist = height * 0.4 }
    else if (shot === 'upper') { target = chest.clone().lerp(head, 0.35); dist = height * 0.95 }
    else { target = new Vector3(hips.x, ground + height / 2, hips.z); dist = height * 2.35 }
    this.controls.target.copy(target)
    // look at the character from the front, whichever way it is turned
    const facing = new Vector3(0, 0, 1).applyQuaternion(this.vrm?.scene.quaternion ?? new Object3D().quaternion)
    this.camera.position.copy(target).addScaledVector(facing, dist).add(new Vector3(0, dist * 0.04, 0))
    if (this.isOrtho) { this.ortho.zoom = 1; this.fitOrtho() }
    if (smooth) { // glide there instead of jumping
      this.tween = { t: 0, dur: 0.5, fromPos, toPos: this.camera.position.clone(), fromTarget, toTarget: target.clone() }
      this.camera.position.copy(fromPos); this.controls.target.copy(fromTarget)
    }
    this.controls.update()
    this.currentView = 'front'
    this.onViewChange?.(this.viewLabel())
  }

  private tick() {
    this.updateHandles()
    const dt = Math.min(this.clock.getDelta(), 0.1)
    this.onFrame?.(dt)
    if (this.tween) {
      const tw = this.tween
      tw.t = Math.min(tw.dur, tw.t + dt)
      const k = 1 - Math.pow(1 - tw.t / tw.dur, 3) // ease out
      this.camera.position.lerpVectors(tw.fromPos, tw.toPos, k)
      this.controls.target.lerpVectors(tw.fromTarget, tw.toTarget, k)
      this.killInertia()
      if (tw.t >= tw.dur) this.tween = undefined
    }
    if (this.gizmo.animating) { this.gizmo.update(dt); this.currentView = '' }
    else if (!this.freeFly) this.controls.update()   // free fly (✈): the camera points wherever it was turned
    this.lookTarget.position.copy(this.camera.position) // eyes follow whichever camera is active
    this.renderer.clear()
    this.renderer.render(this.scene, this.camera)
    this.gizmo.render(this.renderer)
  }
}
