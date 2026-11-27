// Animation playback on one VRM: a base pose (idle loop, or a single held frame) underneath,
// and a preview clip crossfaded on top that can loop, play once, pause, scrub and change speed.
import type { AnimationAction, AnimationClip } from 'three'
import { AnimationMixer, LoopOnce, LoopRepeat } from 'three'
import type { VRM } from '@pixiv/three-vrm'

const FADE = 0.25

export interface PlayerStatus { playing: boolean, paused: boolean, loop: boolean, time: number, duration: number, speed: number }

export class Player {
  readonly mixer: AnimationMixer
  private base?: AnimationAction
  private baseHoldAt: number | null = null
  private cur?: AnimationAction
  private loop = false
  private speed = 1
  holdLastFrame = false
  onFinished?: () => void

  constructor(vrm: VRM) {
    this.mixer = new AnimationMixer(vrm.scene)
    this.mixer.addEventListener('finished', (e) => {
      if (e.action !== this.cur) return
      if (!this.holdLastFrame) this.stop()
      this.onFinished?.()
    })
  }

  /** Base pose. holdAt = freeze that frame (e.g. hand-on-hip at 2.1s); null = loop the clip. */
  setBase(clip: AnimationClip | null, holdAt: number | null = null) {
    const old = this.base
    this.baseHoldAt = holdAt
    this.base = clip ? this.mixer.clipAction(clip) : undefined
    if (old && old !== this.base) old.fadeOut(FADE)
    if (this.base) {
      this.startBase(old ? FADE : 0)
      if (this.cur) this.base.fadeOut(0.01) // a preview is on top — base waits underneath
    }
  }

  private startBase(fade: number) {
    const b = this.base
    if (!b) return
    b.reset()
    b.setEffectiveWeight(1)
    b.setLoop(this.baseHoldAt == null ? LoopRepeat : LoopOnce, Infinity)
    b.clampWhenFinished = true
    b.play()
    if (this.baseHoldAt != null) { b.time = Math.min(this.baseHoldAt, b.getClip().duration); b.paused = true }
    if (fade > 0) b.fadeIn(fade)
  }

  play(clip: AnimationClip, opts: { loop?: boolean, speed?: number, from?: number } = {}) {
    const next = this.mixer.clipAction(clip)
    const prev = this.cur
    this.loop = Boolean(opts.loop)
    this.speed = opts.speed ?? this.speed
    next.reset()
    next.setLoop(this.loop ? LoopRepeat : LoopOnce, Infinity)
    next.clampWhenFinished = true
    next.timeScale = this.speed
    next.play()
    if (opts.from) next.time = opts.from
    if (prev && prev !== next) prev.fadeOut(FADE)
    else if (this.base) this.base.fadeOut(FADE)
    next.fadeIn(FADE)
    this.cur = next
  }

  pause() { if (this.cur) this.cur.paused = true }
  resume() {
    if (!this.cur) return
    const d = this.cur.getClip().duration
    if (!this.loop && this.cur.time >= d - 1e-3) this.cur.time = 0 // finished -> replay from start
    this.cur.paused = false
    this.cur.enabled = true
  }
  toggle() { this.cur && (this.cur.paused ? this.resume() : this.pause()) }

  /** Freeze the preview at t seconds (shows that exact frame). */
  scrub(t: number) {
    if (!this.cur) return
    this.cur.enabled = true
    this.cur.paused = true
    this.cur.time = Math.max(0, Math.min(t, this.cur.getClip().duration))
  }
  step(dt: number) { if (this.cur) this.scrub(this.cur.time + dt) }

  setSpeed(s: number) { this.speed = s; if (this.cur) this.cur.timeScale = s }
  setLoop(on: boolean) {
    this.loop = on
    if (this.cur) { this.cur.setLoop(on ? LoopRepeat : LoopOnce, Infinity); if (on) this.cur.enabled = true }
  }

  /** Fade the preview out and go back to the base pose. */
  stop() {
    if (this.cur) this.cur.fadeOut(FADE)
    this.cur = undefined
    if (this.base) this.startBase(FADE)
  }

  /** The preview clip playing right now (and where it is). */
  get current() { return this.cur ? { clip: this.cur.getClip(), time: this.cur.time, weight: this.cur.getEffectiveWeight() } : null }

  status(): PlayerStatus {
    const a = this.cur
    return a
      ? { playing: true, paused: a.paused, loop: this.loop, time: a.time, duration: a.getClip().duration, speed: this.speed }
      : { playing: false, paused: false, loop: this.loop, time: 0, duration: 0, speed: this.speed }
  }

  update(dt: number) { this.mixer.update(dt) }

  dispose() { this.mixer.stopAllAction(); this.mixer.uncacheRoot(this.mixer.getRoot()) }
}
