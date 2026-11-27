// One performer on stage: its VRM, animation player, base pose, face (blink / expression / mouth),
// voice + cue settings, and the "perform this message" pipeline used by its chat window.
import type { AnimationClip } from 'three'
import { Quaternion } from 'three'
import type { MocapPose } from './mocap'
import type { VRM } from '@pixiv/three-vrm'
import { Player } from './player'
import { loadBVHClip, loadMixamoClip, loadMotionClip, loadVRMAClip, lockInPlace, upperBodyOnly, type MotionFile } from './retarget'
import { EMOTION_FACE, parseScript, type Cue, type Line, type SoundCueMode } from './cues'
import { cueLibrary, faceKeys, type FaceKey } from './cuelib'
import { audio } from './voice'
import { play, synthesizeRaw } from './voice'

export interface AnimRef { id: string, type: 'vrma' | 'fbx' | 'motion' | 'bvh' }
export interface CueAnim extends AnimRef { label: string, upperOnly?: boolean, from?: number, start?: number, dur?: number }

export interface CharacterConfig {
  id: string
  name: string
  model: string
  color: string
  x: number
  z: number
  rotY: number
  /** tilt forward/back in degrees */
  rotX?: number
  /** taken off the stage for now (kept, just not shown) */
  hidden?: boolean
  /** size multiplier (1 = the model's own size) */
  scale?: number
  /** height above the floor in metres (Shift + two-finger up/down) */
  y?: number
  base: 'idle' | 'hip' | 'none' | 'custom'
  customBase?: AnimRef & { holdAt: number, label: string }
  voice: string
  /** qwen = local Qwen3-TTS · chatterbox = Chatterbox Turbo (real laughs/sighs in the cloned voice) */
  engine?: 'qwen' | 'chatterbox'
  ttsUrl: string
  mode: 'script' | 'ai'
  /** animate the face from the voice with Audio2Face-3D (lips, jaw, cheeks, brows) */
  a2f?: boolean
  /** how [laugh]/[sigh] reach the voice: Qwen tag (AIRI way), spoken "Ha ha ha!", or off */
  soundCues?: SoundCueMode
  llmUrl: string
  llmModel: string
  llmKey: string
  persona: string
  /** cue word (or emotion name) -> animation it plays */
  cues: Record<string, CueAnim>
}

export const DEFAULT_CUES: Record<string, CueAnim> = {
  greet: { id: 'bundled/VRMA_02.vrma', type: 'vrma', label: 'Greet / wave' },
  peace: { id: 'bundled/VRMA_03.vrma', type: 'vrma', label: 'Peace sign' },
  point: { id: 'bundled/VRMA_04.vrma', type: 'vrma', label: 'Shoot / point up' },
}

const BASES = {
  idle: { id: 'bundled/idle_loop.vrma', type: 'vrma' as const, holdAt: null as number | null },
  hip: { id: 'bundled/VRMA_06.vrma', type: 'vrma' as const, holdAt: 2.1 },
}

export const animUrl = (id: string) => `/api/anim/${id.split('/').map(encodeURIComponent).join('/')}`

/** What the sequencer needs to replay an item. */
/** Audio2Face output: ARKit-52 weights per frame. */
export interface FaceTrack { fps: number, names: string[], weights: number[][] }
export type TrackData = { buf: AudioBuffer, text: string, clip?: boolean, face?: FaceTrack } | { anim: CueAnim } | { face: string }

/** ARKit-52 frame -> VRM expressions: perfect-sync models get the 52 shapes as-is, others get them blended onto the standard set. */
function arkitToVrm(names: string[], w: number[], has: Set<string>): Record<string, number> {
  const g = (n: string) => w[names.indexOf(n)] ?? 0
  const out: Record<string, number> = {}
  if (has.has('jawOpen') || has.has('JawOpen')) { names.forEach((n, i) => { const key = has.has(n) ? n : n[0].toUpperCase() + n.slice(1); if (has.has(key)) out[key] = w[i] }); return out }
  const avg = (a: string, b: string) => (g(a) + g(b)) / 2
  out.aa = Math.min(1, g('jawOpen') * 1.6 + avg('mouthLowerDownLeft', 'mouthLowerDownRight') * 0.6)
  out.oh = Math.min(1, g('mouthFunnel') * 1.4)
  out.ou = Math.min(1, g('mouthPucker') * 1.3)
  out.ee = Math.min(1, avg('mouthStretchLeft', 'mouthStretchRight') * 1.2 + avg('mouthSmileLeft', 'mouthSmileRight') * 0.4)
  out.ih = Math.min(1, avg('mouthUpperUpLeft', 'mouthUpperUpRight') * 1.0 + g('mouthClose') * 0.3)
  const smile = avg('mouthSmileLeft', 'mouthSmileRight')
  if (smile > 0.25) out.happy = Math.min(0.6, (smile - 0.25) * 1.5)
  if (g('eyeBlinkLeft') > 0.1) out.blinkLeft = g('eyeBlinkLeft')
  if (g('eyeBlinkRight') > 0.1) out.blinkRight = g('eyeBlinkRight')
  return out
}

const clipCache = new Map<string, Promise<AudioBuffer>>()
/** A cue's sound clip (uploaded or recorded in the Cue Designer). */
export function loadSoundClip(file: string) {
  if (!clipCache.has(file)) {
    const p = fetch(`/api/sound/${encodeURIComponent(file)}`).then(r => { if (!r.ok) throw new Error('sound missing'); return r.arrayBuffer() }).then(b => audio().decodeAudioData(b))
    p.catch(() => clipCache.delete(file))
    clipCache.set(file, p)
  }
  return clipCache.get(file)!
}

export type ChatEvent =
  | { kind: 'status', text: string }
  | { kind: 'line', caption: string }
  | { kind: 'error', text: string }
  | { kind: 'done' }

export class Character {
  readonly player: Player
  holdLastFrame = false
  blinking = true
  speaking = false
  private raw = new Map<string, Promise<AnimationClip>>()
  private variants = new Map<string, AnimationClip>()
  private blinkIn = 1 + Math.random() * 3
  private blinkT = -1
  /** active face layers (expression, strength, when it starts/ends on this character's clock) */
  private faceLayers: { name: string, weight: number, t0: number, t1: number }[] = []
  private touched = new Set<string>()
  private mouth = 0
  private level: () => number = () => 0
  private abort?: AbortController
  private stopAudio?: () => void
  private timers: number[] = []
  private clock = 0
  history: { role: 'user' | 'assistant', content: string }[] = []
  /** Live webcam pose (set by motion capture); eased in on top of the animation every frame. */
  mocap?: MocapPose
  mocapSmooth = 0.5
  private mocapCur = new Map<string, Quaternion>()
  private mocapExpr: Record<string, number> = {}
  /** Audio2Face face animation for the line being spoken */
  private faceTrack?: FaceTrack & { start: number }
  private a2fTouched = new Set<string>()
  /** live Audio2Face from the microphone: newest frame + when it arrived */
  private liveFace?: { names: string[], w: number[], at: number }
  setLiveFace(names: string[], w: number[]) { this.liveFace = { names, w, at: this.clock } }
  /** Reports what this character starts doing (for the sequencer). */
  onTrack?: (track: 'words' | 'motion' | 'face', label: string, dur: number, data: TrackData) => void

  constructor(public cfg: CharacterConfig, public vrm: VRM) {
    this.player = new Player(vrm)
    this.player.onFinished = () => this.onClipFinished?.()
    this.place()
  }
  onClipFinished?: () => void

  place() {
    this.vrm.scene.position.set(this.cfg.x, this.cfg.y ?? 0, this.cfg.z)
    this.vrm.scene.scale.setScalar(this.cfg.scale ?? 1)
    this.vrm.scene.visible = !this.cfg.hidden
    this.vrm.scene.rotation.set((this.cfg.rotX ?? 0) * Math.PI / 180, this.cfg.rotY * Math.PI / 180, 0, 'YXZ')
  }

  // ---------- animation ----------
  private loadRaw(a: AnimRef) {
    if (!this.raw.has(a.id)) {
      const p = a.type === 'fbx' ? loadMixamoClip(animUrl(a.id), this.vrm) : a.type === 'bvh' ? loadBVHClip(animUrl(a.id), this.vrm) : a.type === 'motion' ? loadMotionClip(animUrl(a.id), this.vrm) : loadVRMAClip(animUrl(a.id), this.vrm)
      p.catch(() => this.raw.delete(a.id))
      this.raw.set(a.id, p)
    }
    return this.raw.get(a.id)!
  }

  async clipFor(a: AnimRef, lock = true, upper = false) {
    const key = `${a.id}|${lock}|${upper}`
    const hit = this.variants.get(key)
    if (hit) return hit
    const clip = (await this.loadRaw(a)).clone()
    clip.name = key
    clip.userData = (await this.loadRaw(a)).userData // keep recorded face curves
    if (lock) lockInPlace(clip)
    if (upper) upperBodyOnly(clip, this.vrm)
    this.variants.set(key, clip)
    return clip
  }

  async applyBase() {
    const c = this.cfg
    if (c.base === 'none') return this.player.setBase(null)
    const b = c.base === 'custom' && c.customBase ? c.customBase : BASES[c.base === 'custom' ? 'idle' : c.base]
    this.player.setBase(await this.clipFor(b, true, false), b.holdAt)
  }

  private gestureToken = 0
  /** Play a body animation: trimmed start (from), optional length (dur), then back to the base pose. */
  async gesture(anim: CueAnim) {
    const clip = await this.clipFor(anim, true, Boolean(anim.upperOnly))
    const from = Math.max(0, Math.min(anim.from ?? 0, clip.duration - 0.05))
    const len = anim.dur ? Math.min(anim.dur, clip.duration - from) : clip.duration - from
    const token = ++this.gestureToken
    this.player.play(clip, { loop: false, from })
    if (anim.dur) window.setTimeout(() => { if (token === this.gestureToken) this.player.stop() }, len * 1000)
    this.onTrack?.('motion', anim.label, len, { anim })
  }

  /** Names of the expressions this model actually has. */
  expressionNames(): string[] {
    const em = this.vrm.expressionManager as any
    return em ? Object.keys(em.expressionMap ?? {}) : []
  }

  // ---------- face ----------
  /** Hold one expression (fades in and out). */
  setFace(name: string | null, holdSec = 2.5, weight = 1, delay = 0) {
    if (!name || name === 'neutral') return
    const t0 = this.clock + delay
    this.faceLayers.push({ name, weight, t0, t1: t0 + holdSec })
  }

  /** Play a face animation: every key starts at its own time. */
  playFace(keys: FaceKey[], label = '') {
    for (const k of keys) {
      this.setFace(k.name, k.dur, k.weight, k.start)
      window.setTimeout(() => this.onTrack?.('face', `${k.name}${label ? ` [${label}]` : ''}`, k.dur, { face: k.name }), k.start * 1000)
    }
  }

  private updateFace(dt: number) {
    const em = this.vrm.expressionManager
    if (!em) return
    // each expression = strongest active layer, with a short fade at both ends
    const FADE = 0.18
    const w = new Map<string, number>()
    this.faceLayers = this.faceLayers.filter(l => this.clock < l.t1 + FADE)
    for (const l of this.faceLayers) {
      if (this.clock < l.t0) continue
      const env = Math.min(1, (this.clock - l.t0) / FADE, Math.max(0, (l.t1 + FADE - this.clock) / FADE))
      w.set(l.name, Math.max(w.get(l.name) ?? 0, env * l.weight))
    }
    for (const n of this.touched) if (!w.has(n)) em.setValue(n, 0)
    this.touched = new Set(w.keys())
    // automatic blink, unless the face animation is driving the eyes or a strong expression is on
    // a recorded clip with face curves drives the face while it plays
    const cur = this.player.current
    const curves = cur?.clip.userData?.expressions as MotionFile['expressions'] | undefined
    if (curves && cur) {
      for (const [n, c] of Object.entries(curves)) {
        const i = c.times.findIndex(t => t >= cur.time)
        const v = i === 0 ? (c.values[0] ?? 0) : i < 0 ? (c.values[c.values.length - 1] ?? 0) : c.values[i - 1] + (c.values[i] - c.values[i - 1]) * ((cur.time - c.times[i - 1]) / Math.max(1e-6, c.times[i] - c.times[i - 1]))
        w.set(n, Math.max(w.get(n) ?? 0, v * cur.weight))
      }
    }
    const mc = this.mocap?.face ? this.mocapExpr : (curves && cur ? Object.fromEntries([...w].filter(([n]) => /^(blink|aa|ee|ih|oh|ou)/.test(n))) : null)
    if (mc) for (const n of ['blink', 'blinkLeft', 'blinkRight']) w.set(n, Math.max(w.get(n) ?? 0, mc[n] ?? 0))
    const eyesBusy = Boolean(mc) || [...w].some(([n, v]) => (n.startsWith('blink') && v > 0) || (['happy', 'relaxed', 'angry', 'sad', 'surprised'].includes(n) && v > 0.5))
    if (this.blinking && !eyesBusy) {
      if (this.blinkT < 0) { this.blinkIn -= dt; if (this.blinkIn <= 0) this.blinkT = 0 }
      else {
        this.blinkT += dt
        em.setValue('blink', Math.sin(Math.min(this.blinkT / 0.16, 1) * Math.PI))
        if (this.blinkT >= 0.16) { em.setValue('blink', 0); this.blinkT = -1; this.blinkIn = 2 + Math.random() * 4 }
      }
    }
    else if (!w.has('blink')) em.setValue('blink', 0)
    for (const [n, v] of w) if (!['aa', 'ih', 'ou', 'ee', 'oh'].includes(n)) em.setValue(n, v * (n.startsWith('blink') || n.startsWith('look') ? 1 : 0.85))
    // mouth from voice loudness, with a little shape variation so it isn't one flat flap
    const lv = this.speaking ? this.level() : 0
    this.mouth += (lv - this.mouth) * Math.min(1, dt * 18)
    const wob = 0.5 + 0.5 * Math.sin(this.clock * 13)
    // Audio2Face: the voice drives the whole lower face (replaces the simple loudness lip-flap)
    const ft = this.faceTrack
    const fi = ft ? Math.floor((this.clock - ft.start) * ft.fps) : -1
    const lf = this.liveFace && this.clock - this.liveFace.at < 0.5 ? this.liveFace : null
    if ((ft && fi >= 0 && fi < ft.weights.length && this.speaking) || lf) {
      const has = new Set(this.expressionNames())
      const ex = lf && !(ft && this.speaking) ? arkitToVrm(lf.names, lf.w, has) : arkitToVrm(ft!.names, ft!.weights[fi], has)
      for (const n of this.a2fTouched) if (!(n in ex)) em.setValue(n, 0)
      this.a2fTouched = new Set(Object.keys(ex))
      for (const [n, v] of Object.entries(ex)) em.setValue(n, Math.max(v, w.get(n) ?? 0))
      return
    }
    if (this.a2fTouched.size) { for (const n of this.a2fTouched) em.setValue(n, 0); this.a2fTouched.clear() }
    // speech mouth, combined with any mouth shapes the face animation asks for
    const mouth = { aa: this.mouth * (0.6 + 0.4 * wob), oh: this.mouth * 0.35 * (1 - wob), ih: this.mouth * 0.2 * wob, ou: 0, ee: 0 }
    for (const n of Object.keys(mouth) as (keyof typeof mouth)[]) em.setValue(n, Math.max(mouth[n], w.get(n) ?? 0, mc ? (mc[n] ?? 0) * 0.9 : 0))
    if (mc) for (const n of ['blink', 'blinkLeft', 'blinkRight']) em.setValue(n, w.get(n) ?? 0)
  }

  update(dt: number) {
    this.clock += dt
    this.player.update(dt)
    this.applyMocap(dt)
    this.updateFace(dt)
    this.captureFrame()
    this.vrm.update(dt)
  }

  // ---------- recording what the character does (mocap takes) ----------
  private rec?: { t0: number, last: number, fps: number, bones: MotionFile['bones'], expressions: NonNullable<MotionFile['expressions']> }
  get recording() { return Boolean(this.rec) }
  startRecording(fps = 30) { this.rec = { t0: this.clock, last: -1, fps, bones: {}, expressions: {} } }
  stopRecording(name: string): MotionFile | null {
    const r = this.rec; this.rec = undefined
    if (!r) return null
    const duration = Math.max(0, ...Object.values(r.bones).map(b => b.times[b.times.length - 1] ?? 0))
    if (duration < 0.2) return null
    return { format: 'motion-studio/1', name, fps: r.fps, duration, bones: r.bones, expressions: r.expressions }
  }
  private static BONES = ['hips', 'spine', 'chest', 'upperChest', 'neck', 'head', 'leftShoulder', 'leftUpperArm', 'leftLowerArm', 'leftHand', 'rightShoulder', 'rightUpperArm', 'rightLowerArm', 'rightHand',
    'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot',
    ...['left', 'right'].flatMap(s => ['Thumb', 'Index', 'Middle', 'Ring', 'Little'].flatMap(f => (f === 'Thumb' ? ['Metacarpal', 'Proximal', 'Distal'] : ['Proximal', 'Intermediate', 'Distal']).map(j => `${s}${f}${j}`)))]
  private captureFrame() {
    const r = this.rec
    if (!r) return
    const t = +(this.clock - r.t0).toFixed(4)
    if (r.last >= 0 && t - r.last < 1 / r.fps - 1e-4) return
    r.last = t
    for (const b of Character.BONES) {
      const n = this.vrm.humanoid.getNormalizedBoneNode(b as any)
      if (!n) continue
      const tr = (r.bones[b] ??= { times: [], quats: [] })
      tr.times.push(t); tr.quats.push(+n.quaternion.x.toFixed(5), +n.quaternion.y.toFixed(5), +n.quaternion.z.toFixed(5), +n.quaternion.w.toFixed(5))
    }
    const em = this.vrm.expressionManager
    if (em) for (const e of ['blink', 'blinkLeft', 'blinkRight', 'aa', 'ee', 'ih', 'oh', 'ou', 'happy', 'sad', 'angry', 'surprised', 'relaxed']) {
      const v = em.getValue(e) ?? 0
      const tr = (r.expressions[e] ??= { times: [], values: [] })
      tr.times.push(t); tr.values.push(+v.toFixed(3))
    }
  }

  /** Bones the webcam drives follow it (smoothed); every other bone keeps its animation. */
  private applyMocap(dt: number) {
    if (!this.mocap) { this.mocapCur.clear(); this.mocapExpr = {}; return }
    const k = 1 - Math.pow(Math.min(0.95, this.mocapSmooth), dt * 30) // smoothing that doesn't depend on frame rate
    for (const [bone, target] of this.mocap.bones) {
      const node = this.vrm.humanoid.getNormalizedBoneNode(bone as any)
      if (!node) continue
      let cur = this.mocapCur.get(bone)
      if (!cur) { cur = node.quaternion.clone(); this.mocapCur.set(bone, cur) }
      cur.slerp(target, k)
      node.quaternion.copy(cur)
    }
    for (const [n, v] of Object.entries(this.mocap.expressions)) this.mocapExpr[n] = (this.mocapExpr[n] ?? 0) + (v - (this.mocapExpr[n] ?? 0)) * Math.min(1, k * 1.6)
  }

  // ---------- performing a message ----------
  get voiceBase() { return this.cfg.ttsUrl || (this.cfg.engine === 'chatterbox' ? '/tts2' : '/tts') }

  /** One cue firing: this character's override, else the Cue Designer's settings, else the built-in emotion. */
  private act(cue: Cue) {
    const def = cue.def
    const anim = this.cfg.cues[cue.word] ?? def?.anim ?? (cue.emotion ? this.cfg.cues[cue.emotion] : undefined)
    if (anim) window.setTimeout(() => this.gesture(anim).catch(() => {}), (anim.start ?? 0) * 1000)
    let keys = faceKeys(def)
    if (!def?.faceAnim && !def?.face && cue.emotion && EMOTION_FACE[cue.emotion]) keys = [{ name: EMOTION_FACE[cue.emotion]!, start: 0, dur: 3, weight: 1 }]
    if (keys.length) this.playFace(keys, cue.word)
    const snd = def?.sound
    if (snd?.kind === 'clip' && snd.file && this.cfg.soundCues !== 'off') window.setTimeout(() => this.playClip(snd.file, cue.word, snd.trimIn ?? 0, snd.dur).catch(() => {}), (snd.start ?? 0) * 1000)
  }

  /** Play a cue's sound clip on top of the speech (mouth follows it when she isn't talking). */
  async playClip(file: string, word = '', trimIn = 0, dur?: number) {
    const buf = await loadSoundClip(file)
    const p = play(buf, trimIn)
    if (dur) window.setTimeout(() => p.stop(), dur * 1000)
    if (!this.speaking) { this.level = p.level; this.speaking = true; p.done.then(() => { if (this.level === p.level) this.speaking = false }) }
    this.onTrack?.('words', `♪ ${word}`, dur ?? buf.duration - trimIn, { buf, text: '', clip: true })
  }

  stop() {
    this.abort?.abort()
    this.stopAudio?.()
    this.timers.forEach(clearTimeout); this.timers = []
    this.speaking = false
  }

  /** Speak + act a script. Lines are synthesized one ahead of playback so there are no gaps. */
  async perform(text: string, on: (e: ChatEvent) => void) {
    this.stop()
    const lines = parseScript(text, { lib: cueLibrary(), voiceTags: this.cfg.engine === 'chatterbox', sounds: this.cfg.soundCues ?? 'auto', owner: this.cfg.id })
    if (!lines.length) return on({ kind: 'done' })
    const abort = new AbortController(); this.abort = abort
    const base = this.voiceBase
    const useA2f = Boolean(this.cfg.a2f)
    const synth = async (l: Line) => {
      if (!l.speak) return null
      const { buf, wav } = await synthesizeRaw(base, this.cfg.voice, l.speak, abort.signal)
      let face: FaceTrack | undefined
      if (useA2f) face = await fetch('/api/a2f', { method: 'POST', body: wav, signal: abort.signal }).then(r => (r.ok ? r.json() : undefined)).catch(() => undefined)
      return { buf, face }
    }
    const pending = lines.map(() => null as Promise<{ buf: AudioBuffer, face?: FaceTrack } | null> | null)
    const get = (i: number) => (pending[i] ??= synth(lines[i]))
    try {
      on({ kind: 'status', text: 'Voicing…' })
      for (let i = 0; i < lines.length; i++) {
        const line = lines[i]
        const got = await get(i)
        if (i + 1 < lines.length) get(i + 1).catch(() => {}) // prefetch the next line
        if (abort.signal.aborted) return
        if (!got) { line.cues.forEach(c => this.act(c)); continue }
        const buf = got.buf
        on({ kind: 'line', caption: line.caption })
        this.onTrack?.('words', line.caption, buf.duration, { buf, text: line.caption, face: got.face })
        const p = play(buf)
        this.level = p.level; this.stopAudio = p.stop; this.speaking = true
        this.faceTrack = got.face ? { ...got.face, start: this.clock } : undefined
        for (const c of line.cues) this.timers.push(window.setTimeout(() => this.act(c), c.at * buf.duration * 1000))
        await p.done
        this.speaking = false
      }
      on({ kind: 'done' })
    }
    catch (e) {
      if (!abort.signal.aborted) on({ kind: 'error', text: (e as Error).message.includes('fetch') || (e as Error).message.includes('HTTP 5') ? (this.cfg.engine === 'chatterbox' ? 'Chatterbox voice server is not running (:8089).' : 'Voice server is not running (Qwen TTS on :8085 / proxy :8087).') : (e as Error).message })
    }
    finally { this.speaking = false }
  }

  /** Studio-wide Brain / Eyes servers (Settings); a character's own server wins. */
  static brain?: () => { url: string, model: string, key: string }
  static eyes?: () => { url: string, model: string, key: string, source: string }
  static see?: (source: string) => Promise<string | null>

  /** AI mode: ask the character's brain (any OpenAI-compatible server) for a reply — with a picture if Eyes are on. */
  async reply(userText: string): Promise<string> {
    const c = this.cfg
    const brain = c.llmUrl ? { url: c.llmUrl, model: c.llmModel, key: c.llmKey } : Character.brain?.()
    if (!brain?.url) throw new Error('No AI brain yet — set one in ⚙ Settings → Brain (or in this chat’s ⚙).')
    const sys = `${c.persona || `You are ${c.name}.`}\nReply in 1-3 short spoken sentences. You may add stage cues in square brackets like [laugh], [wave], [happy], [surprised], [think], [sigh], [peace]${Object.keys(c.cues).length ? ` or ${Object.keys(c.cues).map(k => `[${k}]`).join(', ')}` : ''}. No emojis, no markdown.`
    const eyes = Character.eyes?.()
    const picture = eyes && eyes.source !== 'off' ? await Character.see?.(eyes.source) : null
    const server = picture && eyes?.url ? eyes : brain
    const { chat } = await import('./settings')
    const last = picture ? { role: 'user', content: [{ type: 'text', text: userText }, { type: 'image_url', image_url: { url: picture } }] } : { role: 'user', content: userText }
    const text = await chat(server, [{ role: 'system', content: sys }, ...this.history.slice(-12), last])
    this.history.push({ role: 'user', content: userText }, { role: 'assistant', content: text })
    return text
  }

  // ---------- sequencer playback ----------
  /** Play recorded speech from `offset` seconds in, with lip sync. */
  playVoice(buf: AudioBuffer, offset = 0, face?: FaceTrack) {
    this.stopAudio?.()
    this.faceTrack = face ? { ...face, start: this.clock - offset } : undefined
    const p = play(buf, offset)
    this.level = p.level; this.stopAudio = p.stop; this.speaking = true
    p.done.then(() => { if (this.stopAudio === p.stop) this.speaking = false })
  }

  /** Play a cue animation starting `from` seconds in (no sequencer echo). */
  async gestureFrom(anim: CueAnim, from = 0) {
    const clip = await this.clipFor(anim, true, Boolean(anim.upperOnly))
    this.player.play(clip, { loop: false, from })
  }

  /** Everything off: voice, pending cues, preview clip, expression. */
  stopAll() {
    this.stop()
    this.player.stop()
    this.faceLayers = []
  }

  dispose() { this.stop(); this.player.dispose() }
}
