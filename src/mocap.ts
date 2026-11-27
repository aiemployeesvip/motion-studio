// Webcam motion capture: MediaPipe (face / body / hands, runs locally) -> Kalidokit -> VRM bones + expressions.
// One click starts it on a character; a small preview window shows the camera with a Stop button.
import { FaceLandmarker, FilesetResolver, HandLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision'
import * as Kalidokit from 'kalidokit'
import { Euler, Quaternion } from 'three'
import type { Character } from './character'

export interface MocapOptions { face: boolean, body: boolean, hands: boolean, legs: boolean, mirror: boolean, smooth: number, camera?: string }

/** What a character should look like right now (set by mocap, eased in by the character every frame). */
export interface MocapPose { bones: Map<string, Quaternion>, expressions: Record<string, number>, face: boolean }

const BASE = '/mediapipe'
type Vec = { x: number, y: number, z: number }

export class Mocap {
  private video = document.createElement('video')
  private stream?: MediaStream
  private face?: FaceLandmarker
  private pose?: PoseLandmarker
  private hand?: HandLandmarker
  private running = false
  private target?: Character
  private panel?: HTMLElement
  private lastT = -1
  private fpsN = 0
  private fpsT = 0
  opts: MocapOptions = { face: true, body: true, hands: true, legs: false, mirror: true, smooth: 0.5 }
  onState?: (on: boolean, who?: Character) => void

  get active() { return this.running }
  get who() { return this.target }

  constructor(private layer: HTMLElement, private note: (t: string, k?: '' | 'ok' | 'err') => void) {
    this.video.playsInline = true; this.video.muted = true
  }

  async cameras() {
    try { return (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput') }
    catch { return [] }
  }

  private async loadModels() {
    const files = await FilesetResolver.forVisionTasks(`${BASE}/wasm`)
    const make = async <T>(fn: (delegate: 'GPU' | 'CPU') => Promise<T>) => { try { return await fn('GPU') } catch { return fn('CPU') } }
    if (this.opts.face && !this.face) {
      this.face = await make(d => FaceLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: `${BASE}/face_landmarker.task`, delegate: d }, runningMode: 'VIDEO', numFaces: 1, outputFaceBlendshapes: false }))
    }
    if ((this.opts.body || this.opts.legs) && !this.pose) {
      this.pose = await make(d => PoseLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: `${BASE}/pose_landmarker_full.task`, delegate: d }, runningMode: 'VIDEO', numPoses: 1 }))
    }
    if (this.opts.hands && !this.hand) {
      this.hand = await make(d => HandLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: `${BASE}/hand_landmarker.task`, delegate: d }, runningMode: 'VIDEO', numHands: 2 }))
    }
  }

  /** The live camera picture (the Animation Studio shows it in its own window). */
  get videoEl() { return this.video }
  embedded = false

  async start(ch: Character) {
    if (this.running) this.stop()
    this.target = ch
    if (!this.embedded) this.showPanel('Starting camera…')
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, ...(this.opts.camera ? { deviceId: { exact: this.opts.camera } } : {}) }, audio: false })
    }
    catch { this.stop(); return this.note('No camera — allow camera access for this window, or check another app isn’t using it', 'err') }
    this.video.srcObject = this.stream
    await this.video.play()
    this.setStatus('Loading trackers… (first time takes a few seconds)')
    try { await this.loadModels() }
    catch (e) { this.stop(); return this.note(`Motion capture couldn't start: ${(e as Error).message}`, 'err') }
    ch.mocap = { bones: new Map(), expressions: {}, face: this.opts.face }
    this.running = true
    this.setStatus('')
    this.onState?.(true, ch)
    this.note(`Motion capture on ${ch.cfg.name} — move and she follows`, 'ok')
    this.loop()
  }

  stop() {
    this.running = false
    this.stream?.getTracks().forEach(t => t.stop()); this.stream = undefined
    if (this.target) this.target.mocap = undefined
    this.panel?.remove(); this.panel = undefined
    this.onState?.(false, this.target)
    this.target = undefined
  }

  private loop = () => {
    if (!this.running || !this.target) return
    const v = this.video
    if (v.readyState >= 2 && v.currentTime !== this.lastT) {
      this.lastT = v.currentTime
      const now = performance.now()
      try { this.track(now) }
      catch (e) { console.warn('mocap frame', e) }
      this.fpsN++
      if (now - this.fpsT > 1000) { this.setStatus(`${this.fpsN} fps`); this.fpsN = 0; this.fpsT = now }
    }
    requestAnimationFrame(this.loop)
  }

  private track(now: number) {
    const m = this.target!.mocap!
    const r = this.solve(this.video, now)
    for (const [k, v] of r.bones) m.bones.set(k, v)
    Object.assign(m.expressions, r.expressions)
  }

  /** Make sure the trackers for the current options are loaded (for offline video capture too). */
  async ready() { await this.loadModels() }

  /** One video frame -> VRM bone rotations + face values (works for the webcam or a video file). */
  private lastTs = 0
  solve(video: HTMLVideoElement, now: number): { bones: Map<string, Quaternion>, expressions: Record<string, number> } {
    now = Math.max(now, this.lastTs + 1); this.lastTs = now // MediaPipe needs ever-increasing timestamps
    const m = { bones: new Map<string, Quaternion>(), expressions: {} as Record<string, number> }
    const size = { width: video.videoWidth, height: video.videoHeight }
    const damp = this.opts.mirror ? 1 : -1 // mirror = she copies you like a mirror
    const set = (bone: string, r: Vec | undefined, k = 1) => {
      if (!r) return
      // un-mirrored: flip the sideways rotations so your right is her right
      m.bones.set(bone, new Quaternion().setFromEuler(new Euler(r.x * k, r.y * k * damp, r.z * k * damp, 'XYZ')))
    }
    const side = (s: 'Left' | 'Right') => (this.opts.mirror ? s : (s === 'Left' ? 'Right' : 'Left'))
    const low = (s: string) => s[0].toLowerCase() + s.slice(1)

    // body
    let poseRig: any
    if (this.pose && (this.opts.body || this.opts.legs)) {
      const r = this.pose.detectForVideo(video, now)
      const lm = r.landmarks?.[0], wl = r.worldLandmarks?.[0]
      if (lm && wl) {
        poseRig = Kalidokit.Pose.solve(wl as any, lm as any, { runtime: 'mediapipe', video, imageSize: size, enableLegs: this.opts.legs } as any)
        if (poseRig) {
          set('hips', poseRig.Hips.rotation, 0.7)
          set('chest', poseRig.Spine, 0.25); set('spine', poseRig.Spine, 0.45)
          for (const s of ['Left', 'Right'] as const) {
            const to = low(side(s))
            set(`${to}UpperArm`, poseRig[`${s}UpperArm`]); set(`${to}LowerArm`, poseRig[`${s}LowerArm`])
            if (this.opts.legs) { set(`${to}UpperLeg`, poseRig[`${s}UpperLeg`]); set(`${to}LowerLeg`, poseRig[`${s}LowerLeg`]) }
          }
        }
      }
    }

    // face: head turn + blinks + mouth
    if (this.face && this.opts.face) {
      const r = this.face.detectForVideo(video, now)
      const lm = r.faceLandmarks?.[0]
      if (lm) {
        const f: any = Kalidokit.Face.solve(lm as any, { runtime: 'mediapipe', video, imageSize: size, smoothBlink: true, blinkSettings: [0.25, 0.75] } as any)
        if (f) {
          set('neck', f.head, 0.7)
          const e = m.expressions
          const blinkL = Math.max(0, Math.min(1, 1 - f.eye.l)) // eye 1 = open, 0 = shut
          const blinkR = Math.max(0, Math.min(1, 1 - f.eye.r))
          const both = Math.min(blinkL, blinkR) > 0.6
          e.blink = both ? 1 : 0
          e.blinkLeft = both ? 0 : (this.opts.mirror ? blinkR : blinkL)
          e.blinkRight = both ? 0 : (this.opts.mirror ? blinkL : blinkR)
          e.aa = f.mouth.shape.A; e.ee = f.mouth.shape.E; e.ih = f.mouth.shape.I; e.oh = f.mouth.shape.O; e.ou = f.mouth.shape.U
        }
      }
    }

    // hands: fingers + wrist (wrist twist from the hand, bend from the body)
    if (this.hand && this.opts.hands) {
      const r = this.hand.detectForVideo(video, now)
      r.landmarks?.forEach((lm, i) => {
        const label = r.handedness?.[i]?.[0]?.categoryName as 'Left' | 'Right' | undefined
        if (!label) return
        // MediaPipe labels hands as if the image were mirrored, which is exactly the mirror-mode side
        const rigSide = label
        const rig: any = Kalidokit.Hand.solve(lm as any, rigSide)
        if (!rig) return
        const to = low(this.opts.mirror ? rigSide : (rigSide === 'Left' ? 'Right' : 'Left'))
        const wrist = rig[`${rigSide}Wrist`]
        set(`${to}Hand`, { x: wrist.x, y: wrist.y, z: poseRig?.[`${rigSide}Hand`]?.z ?? wrist.z })
        for (const finger of ['Thumb', 'Index', 'Middle', 'Ring', 'Little']) {
          const names = finger === 'Thumb' ? [['Proximal', 'Metacarpal'], ['Intermediate', 'Proximal'], ['Distal', 'Distal']] : [['Proximal', 'Proximal'], ['Intermediate', 'Intermediate'], ['Distal', 'Distal']]
          for (const [from, vrmName] of names) set(`${to}${finger}${vrmName}`, rig[`${rigSide}${finger}${from}`])
        }
      })
    }
    return m
  }

  // ---------- small preview window ----------
  private showPanel(status: string) {
    this.panel?.remove()
    const p = document.createElement('section')
    p.className = 'mocap-panel'
    p.innerHTML = `<header class="chat-head"><b>🎥 Motion capture</b><span class="chat-state mc-status"></span><button class="icon mc-stop" title="Stop">■ Stop</button></header>`
    this.video.className = 'mc-video'
    this.video.style.transform = 'scaleX(-1)' // show it like a mirror
    p.append(this.video)
    p.querySelector<HTMLElement>('.mc-stop')!.onclick = () => this.stop()
    p.addEventListener('pointerdown', (e) => {
      if ((e.target as HTMLElement).closest('button')) return
      const sx = e.clientX - p.offsetLeft, sy = e.clientY - p.offsetTop
      const move = (ev: PointerEvent) => { p.style.left = `${ev.clientX - sx}px`; p.style.top = `${ev.clientY - sy}px`; p.style.right = 'auto'; p.style.bottom = 'auto' }
      const up = () => { window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up) }
      window.addEventListener('pointermove', move); window.addEventListener('pointerup', up)
    })
    this.layer.append(p)
    this.panel = p
    this.setStatus(status)
  }

  private setStatus(s: string) {
    const el = this.panel?.querySelector('.mc-status')
    if (el) el.textContent = `${this.target ? `${this.target.cfg.name} · ` : ''}${s}`
  }
}
