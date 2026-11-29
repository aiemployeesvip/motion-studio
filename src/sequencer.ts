// Bottom sequencer: every character gets lanes for the words they speak, the motions they play and
// the face they make, on one shared time axis.
//   • Performances are RECORDED as they happen (with the real audio), starting at the playhead.
//   • ▶ Play replays from the playhead · ■ Stop silences everyone and freezes the playhead.
//   • Click / drag anywhere on the ruler or lanes to move the playhead there (while playing it jumps).
//   • 🎬 Video row: drop a camera-move clip (or any video file) on the timeline. It plays behind the characters,
//     in step with everything else, and ⏮ / ⏭ (or , and .) step through it one frame at a time.

export type Track = 'words' | 'motion' | 'face' | 'video'
export interface Who { id: string, name: string, color: string }

export interface SeqItem {
  who: Who
  track: Track
  label: string
  t: number      // start (s)
  d: number      // duration (s)
  data: unknown  // whatever the app needs to replay it (audio buffer, animation, face)
}

const TRACKS: Track[] = ['words', 'motion', 'face']
export const VIDEO_ROW: Who = { id: '__video', name: '🎬 Video', color: '#7ac7ff' }
type Mode = 'idle' | 'rec' | 'play'

export class Sequencer {
  readonly el: HTMLElement
  private labels: HTMLElement
  private scroller: HTMLElement
  private lanes: HTMLElement
  private ruler: HTMLElement
  private headEl: HTMLElement
  private timeEl: HTMLElement
  private playBtn: HTMLButtonElement
  private rows = new Map<string, { label: HTMLElement, lanes: Partial<Record<Track, HTMLElement>> }>()
  private items: SeqItem[] = []
  private mode: Mode = 'idle'
  private head = 0            // playhead (s) while idle
  private origin = 0          // performance.now()/1000 at timeline 0, while rec/play
  private recLastAt = 0
  private timers: number[] = []
  private pps = 80            // pixels per second
  private follow = true
  private selected: SeqItem | null = null
  private delBtn!: HTMLButtonElement

  /** Replay one item, `offset` seconds into it. */
  onPlayItem?: (item: SeqItem, offset: number) => void
  /** Stop everything that is sounding / moving. */
  onStopAll?: () => void
  /** Double-click on a motion block. */
  onSeekLabel?: (label: string) => void
  /** An animation was dragged in from the library: at time t, onto a character's row (or none = selected). */
  onDropAnim?: (anim: { id: string, type: string, label: string }, t: number, whoId?: string) => void
  /** A video was dropped on the timeline at time t: a clip from the studio ({url, name}) or a file from the computer. */
  onDropVideo?: (v: { url: string, name: string } | File, t: number) => void
  /** The playhead moved while stopped (scrubbing, frame steps). */
  onSeek?: (t: number) => void
  /** The video under the playhead, if any: its frame rate and where it starts (for frame stepping). */
  frameAt?: (t: number) => { fps: number, start: number } | undefined

  constructor(host: HTMLElement) {
    this.el = host
    host.innerHTML = `
      <div class="seq-bar">
        <button class="seq-play primary" title="Play from the playhead">▶</button>
        <button class="seq-stop" title="Stop everything">■</button>
        <button class="icon seq-fprev" title="Back one frame ( , )">⏮</button><button class="icon seq-fnext" title="Forward one frame ( . )">⏭</button>
        <span class="seq-time">0.00s</span>
        <b>Sequencer</b><span class="seq-hint">click or drag on the timeline to move the playhead · new lines record at the playhead</span>
        <button class="icon seq-zoom-out" title="Zoom out (Ctrl+wheel)">−</button><button class="icon seq-zoom-in" title="Zoom in (Ctrl+wheel)">+</button>
        <button class="icon seq-del" title="Delete the selected block (Delete key)" disabled>🗑</button>
        <button class="icon seq-clear" title="Clear the sequencer">Clear</button></div>
      <div class="seq-body"><div class="seq-labels"><div class="seq-ruler-pad"></div></div>
        <div class="seq-scroll"><div class="seq-ruler"></div><div class="seq-lanes"></div><div class="seq-head"></div></div></div>`
    const q = <T extends HTMLElement = HTMLElement>(s: string) => host.querySelector(s) as T
    this.labels = q('.seq-labels'); this.scroller = q('.seq-scroll'); this.lanes = q('.seq-lanes'); this.ruler = q('.seq-ruler')
    this.headEl = q('.seq-head'); this.timeEl = q('.seq-time'); this.playBtn = q<HTMLButtonElement>('.seq-play')
    this.playBtn.onclick = () => (this.mode === 'play' ? this.stop() : this.play())
    q('.seq-stop').onclick = () => this.stop()
    q('.seq-clear').onclick = () => this.clear()
    this.delBtn = q<HTMLButtonElement>('.seq-del')
    this.delBtn.onclick = () => this.deleteSelected()
    q('.seq-zoom-in').onclick = () => this.zoom(1.25)
    q('.seq-zoom-out').onclick = () => this.zoom(0.8)
    q('.seq-fprev').onclick = () => this.stepFrame(-1)
    q('.seq-fnext').onclick = () => this.stepFrame(1)

    // pinch = zoom the timeline · two-finger left/right = scroll time · up/down = scroll through characters
    host.querySelector('.seq-body')!.addEventListener('wheel', (e) => {
      const ev = e as WheelEvent
      if (ev.ctrlKey) { ev.preventDefault(); this.zoom(Math.pow(0.99, ev.deltaY)) }
      else if (Math.abs(ev.deltaX) > Math.abs(ev.deltaY)) { this.scroller.scrollLeft += ev.deltaX; ev.preventDefault() }
      this.pauseFollow()
    }, { passive: false })

    // drag an animation from the library straight onto the timeline
    const marker = document.createElement('div'); marker.className = 'seq-drop'; marker.hidden = true
    this.scroller.append(marker)
    const timeAt = (x: number) => { const r = this.scroller.getBoundingClientRect(); return Math.max(0, Math.round((x - r.left + this.scroller.scrollLeft) / this.pps / 0.05) * 0.05) }
    const whoAt = (y: number) => {
      for (const [id, r] of this.rows) { const b = r.label.getBoundingClientRect(); if (y >= b.top && y <= b.bottom) return id }
      return undefined
    }
    const isVideo = (e: DragEvent) => !!e.dataTransfer && (e.dataTransfer.types.includes('application/x-motion-video') || e.dataTransfer.types.includes('Files'))
    this.scroller.addEventListener('dragover', (e) => {
      if (!e.dataTransfer?.types.includes('application/x-motion-anim') && !isVideo(e)) return
      e.preventDefault(); if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy'
      marker.hidden = false; marker.style.transform = `translateX(${timeAt(e.clientX) * this.pps}px)`
    })
    this.scroller.addEventListener('dragleave', () => { marker.hidden = true })
    this.scroller.addEventListener('drop', (e) => {
      marker.hidden = true
      const vid = e.dataTransfer?.getData('application/x-motion-video')
      const file = [...(e.dataTransfer?.files ?? [])].find(f => f.type.startsWith('video/'))
      if (vid || file) {
        e.preventDefault(); e.stopPropagation()
        try { this.onDropVideo?.(file ?? JSON.parse(vid!), timeAt(e.clientX)) } catch {}
        return
      }
      const raw = e.dataTransfer?.getData('application/x-motion-anim')
      if (!raw) return
      e.preventDefault(); e.stopPropagation()
      try { this.onDropAnim?.(JSON.parse(raw), timeAt(e.clientX), whoAt(e.clientY)) } catch {}
    })

    // click / drag to place the playhead
    this.scroller.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || (e.target as HTMLElement).closest('.seq-block.motion') && e.detail > 1) return
      const blockEl = (e.target as HTMLElement).closest<HTMLElement>('.seq-block')
      const hit = blockEl ? this.items[Number(blockEl.dataset.item)] : undefined
      if (hit) return this.dragItem(e, hit)
      this.select(null)
      e.preventDefault()
      this.scroller.setPointerCapture(e.pointerId)
      const wasPlaying = this.mode === 'play'
      if (this.mode !== 'idle') this.halt()
      const at = (ev: PointerEvent) => {
        const r = this.scroller.getBoundingClientRect()
        return Math.max(0, (ev.clientX - r.left + this.scroller.scrollLeft) / this.pps)
      }
      this.seek(at(e))
      const move = (ev: PointerEvent) => this.seek(at(ev))
      const up = () => {
        this.scroller.removeEventListener('pointermove', move); this.scroller.removeEventListener('pointerup', up)
        if (wasPlaying) this.play()
      }
      this.scroller.addEventListener('pointermove', move); this.scroller.addEventListener('pointerup', up)
    })
    this.clear()
  }

  private now() { return performance.now() / 1000 }
  /** Current playhead time. */
  get time() { return this.mode === 'idle' ? this.head : this.now() - this.origin }
  get playing() { return this.mode === 'play' }
  private get end() { return this.items.reduce((m, i) => Math.max(m, i.t + i.d), 0) }

  private pauseFollow() {
    this.follow = false
    window.clearTimeout((this as any)._ft); (this as any)._ft = window.setTimeout(() => { this.follow = true }, 4000)
  }

  private row(who: Who) {
    const video = who.id === VIDEO_ROW.id
    const tracks: Track[] = video ? ['video'] : TRACKS
    let r = this.rows.get(who.id)
    if (!r) {
      const label = document.createElement('div')
      label.className = `seq-who${video ? ' video' : ''}`
      const lanes: Partial<Record<Track, HTMLElement>> = {}
      const els = tracks.map(t => { const l = document.createElement('div'); l.className = `seq-lane ${t}`; lanes[t] = l; return l })
      if (video) { this.lanes.prepend(...els); this.labels.querySelector('.seq-ruler-pad')!.after(label) }   // the video row sits on top
      else { this.lanes.append(...els); this.labels.append(label) }
      r = { label, lanes }
      this.rows.set(who.id, r)
    }
    r.label.style.setProperty('--c', who.color)
    r.label.innerHTML = `<span class="dot"></span><span class="nm"></span><small>${video ? 'frames' : 'words<br>motion<br>face'}</small>`
    r.label.querySelector('.nm')!.textContent = who.name
    for (const t of tracks) r.lanes[t]!.style.setProperty('--c', who.color)
    return r
  }

  /** Put something on the timeline by hand (e.g. an animation dropped from the library). */
  insert(who: Who, track: Track, label: string, t: number, dur: number, data: unknown) {
    if (this.mode !== 'idle') this.stop()
    const item: SeqItem = { who, track, label, t, d: dur, data }
    this.items.push(item)
    this.redraw()
    this.select(item)
  }

  /** A character just started something (live). Recorded at the playhead. Ignored during playback. */
  add(who: Who, track: Track, label: string, dur: number, data: unknown) {
    if (this.mode === 'play') return
    if (this.mode === 'idle') { this.mode = 'rec'; this.origin = this.now() - this.head }
    const item: SeqItem = { who, track, label, t: this.now() - this.origin, d: dur, data }
    this.items.push(item)
    this.recLastAt = Math.max(this.recLastAt, item.t + item.d)
    this.draw(item)
    this.layout()
  }

  private draw(item: SeqItem) {
    const lane = this.row(item.who).lanes[item.track]!
    const idx = this.items.indexOf(item)
    const sel = item === this.selected
    if (item.track === 'words') {
      const words = item.label.split(/\s+/).filter(Boolean)
      const total = words.reduce((n, w) => n + w.length + 1, 0) || 1
      let t = item.t
      for (const w of words) {
        const d = item.d * (w.length + 1) / total
        lane.append(this.block(w, t, d, 'word', idx, sel))
        t += d
      }
    }
    else lane.append(this.block(item.label, item.t, item.d, item.track, idx, sel))
  }

  /** Redraw every block (after a move / delete). */
  private redraw() {
    this.lanes.querySelectorAll('.seq-block').forEach(b => b.remove())
    for (const it of this.items) this.draw(it)
    this.layout()
  }

  private select(item: SeqItem | null) {
    this.selected = item
    this.delBtn.disabled = !item
    this.lanes.querySelectorAll<HTMLElement>('.seq-block').forEach(b => b.classList.toggle('sel', item != null && Number(b.dataset.item) === this.items.indexOf(item)))
  }

  /** Click a block to select it; drag to move it (a whole spoken line moves together). */
  private dragItem(e: PointerEvent, item: SeqItem) {
    e.preventDefault(); e.stopPropagation()
    if (this.mode !== 'idle') this.stop()
    this.select(item)
    this.scroller.setPointerCapture(e.pointerId)
    const x0 = e.clientX, t0 = item.t
    let moved = false
    const move = (ev: PointerEvent) => {
      const dt = (ev.clientX - x0) / this.pps
      if (!moved && Math.abs(ev.clientX - x0) < 3) return
      moved = true
      item.t = Math.max(0, Math.round((t0 + dt) / 0.05) * 0.05)
      this.redraw(); this.select(item)
      this.timeEl.textContent = `${item.t.toFixed(2)}s`
    }
    const up = () => { this.scroller.removeEventListener('pointermove', move); this.scroller.removeEventListener('pointerup', up); this.drawHead() }
    this.scroller.addEventListener('pointermove', move); this.scroller.addEventListener('pointerup', up)
  }

  get hasSelection() { return this.selected != null }
  /** Everything on the timeline (read only). */
  get all(): readonly SeqItem[] { return this.items }

  /** Remove the selected block from the take. */
  deleteSelected() {
    if (!this.selected) return
    if (this.mode !== 'idle') this.stop()
    this.items = this.items.filter(i => i !== this.selected)
    this.select(null)
    this.redraw()
  }

  private block(text: string, t: number, d: number, kind: string, item = -1, sel = false) {
    const b = document.createElement('div')
    b.className = `seq-block ${kind}${sel ? ' sel' : ''}`
    b.dataset.item = String(item)
    b.dataset.t = String(t); b.dataset.d = String(d)
    b.textContent = text
    b.title = `${text} · ${t.toFixed(2)}s → ${(t + d).toFixed(2)}s${kind === 'motion' ? ' · double-click to find it in the library' : ''}`
    if (kind === 'motion') b.ondblclick = () => this.onSeekLabel?.(text)
    return b
  }

  private layout() {
    const w = Math.max(this.scroller.clientWidth, (Math.max(this.end, this.time) + 4) * this.pps)
    this.lanes.style.width = `${w}px`
    this.ruler.style.width = `${w}px`
    for (const b of this.lanes.querySelectorAll<HTMLElement>('.seq-block')) {
      b.style.left = `${Number(b.dataset.t) * this.pps}px`
      b.style.width = `${Math.max(3, Number(b.dataset.d) * this.pps - 2)}px`
    }
    const every = this.pps >= 60 ? 1 : this.pps >= 25 ? 2 : 5
    const n = Math.ceil(w / this.pps)
    let html = ''
    for (let s = 0; s <= n; s++) html += `<span class="${s % every ? 'minor' : ''}" style="left:${s * this.pps}px">${s % every ? '' : `${s}s`}</span>`
    this.ruler.innerHTML = html
  }

  private zoom(f: number) {
    // keep the playhead where it is on screen while zooming
    const sx = this.time * this.pps - this.scroller.scrollLeft
    this.pps = Math.max(10, Math.min(400, this.pps * f))
    this.layout()
    this.scroller.scrollLeft = Math.max(0, this.time * this.pps - sx)
    this.drawHead()
  }

  /** Move the playhead (idle). */
  seek(t: number) {
    this.head = Math.max(0, t)
    this.drawHead()
    if (this.mode === 'idle') this.onSeek?.(this.head)
  }

  /** ⏮ / ⏭: one frame of the video under the playhead (1/24 s when there's no video there). */
  stepFrame(dir: number) {
    if (this.mode !== 'idle') this.stop()
    const f = this.frameAt?.(this.head + (dir < 0 ? -1e-3 : 1e-3)) ?? this.frameAt?.(this.head) ?? { fps: 24, start: 0 }
    const n = Math.round((this.head - f.start) * f.fps) + dir
    this.seek(f.start + n / f.fps)
    const x = this.head * this.pps
    if (x < this.scroller.scrollLeft || x > this.scroller.scrollLeft + this.scroller.clientWidth - 40) this.scroller.scrollLeft = Math.max(0, x - this.scroller.clientWidth / 2)
  }

  /** Stop recording / playback timers without touching the characters. */
  private halt() {
    if (this.mode !== 'idle') this.head = this.time
    this.mode = 'idle'
    this.timers.forEach(clearTimeout); this.timers = []
    this.playBtn.textContent = '▶'
  }

  /** ■ — everyone stops, playhead stays where it is. */
  stop() {
    this.halt()
    this.onStopAll?.()
    this.drawHead()
  }

  /** ▶ — replay everything from the playhead. */
  play() {
    if (!this.items.length) return
    this.onStopAll?.()
    this.halt()
    if (this.head >= this.end - 0.05) this.head = 0 // at the end: start over
    const from = this.head
    this.mode = 'play'
    this.origin = this.now() - from
    this.playBtn.textContent = '❚❚'
    for (const it of this.items) {
      if (it.t + it.d <= from) continue
      const delay = Math.max(0, it.t - from)
      const offset = Math.max(0, from - it.t)
      this.timers.push(window.setTimeout(() => this.onPlayItem?.(it, offset), delay * 1000))
    }
    this.timers.push(window.setTimeout(() => { if (this.mode === 'play') { this.halt(); this.head = this.end; this.drawHead() } }, (this.end - from) * 1000 + 50))
  }

  clear() {
    this.halt()
    this.selected = null
    if (this.delBtn) this.delBtn.disabled = true
    this.head = 0
    this.items = []
    this.rows.clear()
    this.labels.querySelectorAll('.seq-who').forEach(e => e.remove())
    this.lanes.replaceChildren()
    this.scroller.scrollLeft = 0
    this.layout()
    this.drawHead()
  }

  private drawHead() {
    const t = this.time
    const x = t * this.pps
    this.headEl.style.transform = `translateX(${x}px)`
    const f = this.frameAt?.(t)
    this.timeEl.textContent = f ? `${t.toFixed(2)}s · frame ${Math.round((t - f.start) * f.fps) + 1}` : `${t.toFixed(2)}s`
    if (x > this.lanes.offsetWidth - 100) this.layout()
    if (this.follow && this.mode !== 'idle' && (x < this.scroller.scrollLeft || x > this.scroller.scrollLeft + this.scroller.clientWidth - 60)) {
      this.scroller.scrollLeft = Math.max(0, x - this.scroller.clientWidth * 0.25)
    }
  }

  /** Call every frame. */
  tick() {
    if (this.mode === 'rec' && this.time > this.recLastAt + 1.5) { this.halt(); this.head = this.recLastAt } // take finished
    if (this.mode !== 'idle') this.drawHead()
  }
}
