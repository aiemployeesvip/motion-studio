// A small sequencer for one cue: Audio / Body / Face lanes. Drag a block to move it, drag its
// edges to trim. Times are seconds from the moment the cue fires.

export type Lane = 'audio' | 'body' | 'face'
export interface TLBlock {
  id: string
  lane: Lane
  row: number          // sub-row inside the lane (face keys stack)
  start: number        // when it begins (s, from the cue)
  dur: number          // how long it plays (s)
  trimIn?: number      // seconds cut off the source's beginning (audio / body)
  srcLen?: number      // full length of the source, to stop trimming past its end
  label: string
  locked?: boolean     // e.g. a voice tag: timed by the speech itself
}

const LANES: { lane: Lane, title: string }[] = [
  { lane: 'audio', title: '🔊 Audio' },
  { lane: 'body', title: '🕺 Body' },
  { lane: 'face', title: '🙂 Face' },
]
const SNAP = 0.05
const snap = (t: number) => Math.round(t / SNAP) * SNAP

export class CueTimeline {
  readonly el: HTMLElement
  private blocks: TLBlock[] = []
  private pps = 100
  private headX: HTMLElement
  private body: HTMLElement
  private ruler: HTMLElement
  private tip: HTMLElement
  private playT0 = 0
  private playing = false

  private selId = ''
  private delBtn!: HTMLButtonElement

  constructor(host: HTMLElement, private onChange: (b: TLBlock) => void, private onPlay: () => void, private onDelete: (b: TLBlock) => void = () => {}) {
    this.el = host
    host.classList.add('ctl')
    host.innerHTML = `<div class="ctl-top"><button class="primary ctl-play" title="Preview the whole cue">▶ Play cue</button>
      <span class="hint">click to select · drag to move · drag edges to trim · Delete removes</span>
      <button class="icon ctl-del" title="Delete the selected block (Delete key)" disabled>🗑</button><span class="ctl-total"></span></div>
      <div class="ctl-grid"><div class="ctl-labels"></div><div class="ctl-scroll"><div class="ctl-ruler"></div><div class="ctl-body"></div><div class="ctl-head"></div></div></div>
      <div class="ctl-tip" hidden></div>`
    this.body = host.querySelector('.ctl-body')!
    this.ruler = host.querySelector('.ctl-ruler')!
    this.headX = host.querySelector('.ctl-head')!
    this.tip = host.querySelector('.ctl-tip')!
    host.querySelector<HTMLElement>('.ctl-play')!.onclick = () => { this.onPlay(); this.playT0 = performance.now(); this.playing = true; this.tick() }
    this.delBtn = host.querySelector<HTMLButtonElement>('.ctl-del')!
    this.delBtn.onclick = () => this.deleteSelected()
    host.tabIndex = -1
    host.addEventListener('keydown', (e) => { if ((e.key === 'Delete' || e.key === 'Backspace') && this.selId && !(e.target instanceof HTMLInputElement)) { e.preventDefault(); this.deleteSelected() } })
    host.querySelector('.ctl-body')!.addEventListener('pointerdown', (e) => { if (!(e.target as HTMLElement).closest('.ctl-block')) this.select('') })
    host.querySelector('.ctl-scroll')!.addEventListener('wheel', (e) => {
      const ev = e as WheelEvent
      if (!ev.ctrlKey) return
      ev.preventDefault(); this.pps = Math.max(30, Math.min(400, this.pps * Math.pow(0.99, ev.deltaY))); this.draw()
    }, { passive: false })
  }

  private fitted = false
  set(blocks: TLBlock[]) {
    this.blocks = blocks.map(b => ({ ...b }))
    // zoom so the whole cue fits on screen (Ctrl/pinch on the timeline zooms afterwards)
    const w = this.el.querySelector<HTMLElement>('.ctl-scroll')!.clientWidth
    if (w > 50 && (!this.fitted || this.total * this.pps > w)) { this.pps = Math.max(30, Math.min(220, (w - 8) / this.total)); this.fitted = true }
    this.draw()
  }

  private get total() { return Math.max(3, ...this.blocks.map(b => b.start + b.dur)) + 0.5 }

  private rowsOf(lane: Lane) { return Math.max(1, ...this.blocks.filter(b => b.lane === lane).map(b => b.row + 1)) }

  private draw() {
    const labels = this.el.querySelector<HTMLElement>('.ctl-labels')!
    const w = this.total * this.pps
    this.body.style.width = `${w}px`; this.ruler.style.width = `${w}px`
    labels.innerHTML = '<div class="ctl-rpad"></div>' + LANES.map(l => `<div class="ctl-lab" style="height:${this.rowsOf(l.lane) * 24 + 4}px">${l.title}</div>`).join('')
    this.body.innerHTML = LANES.map(l => `<div class="ctl-lane ${l.lane}" data-lane="${l.lane}" style="height:${this.rowsOf(l.lane) * 24 + 4}px"></div>`).join('')
    let html = ''
    for (let s = 0; s <= Math.ceil(this.total * 10); s++) {
      const t = s / 10
      const major = s % 10 === 0, half = s % 5 === 0
      if (!half && this.pps < 120) continue
      html += `<span class="${major ? '' : 'minor'}" style="left:${t * this.pps}px">${major ? `${t}s` : ''}</span>`
    }
    this.ruler.innerHTML = html
    this.el.querySelector<HTMLElement>('.ctl-total')!.textContent = `${(this.total - 0.5).toFixed(2)}s`
    for (const b of this.blocks) {
      const lane = this.body.querySelector<HTMLElement>(`.ctl-lane.${b.lane}`)!
      const d = document.createElement('div')
      d.className = `ctl-block ${b.lane}${b.locked ? ' locked' : ''}${b.id === this.selId ? ' sel' : ''}`
      d.dataset.id = b.id
      d.style.left = `${b.start * this.pps}px`; d.style.width = `${Math.max(6, b.dur * this.pps)}px`; d.style.top = `${2 + b.row * 24}px`
      d.innerHTML = `${b.locked ? '' : '<i class="l"></i>'}<span></span>${b.locked ? '' : '<i class="r"></i>'}`
      d.querySelector('span')!.textContent = b.label
      d.title = `${b.label} · ${b.start.toFixed(2)}s → ${(b.start + b.dur).toFixed(2)}s${b.trimIn ? ` · trimmed ${b.trimIn.toFixed(2)}s off the start` : ''}`
      d.addEventListener('pointerdown', (e) => { this.select(b.id); this.el.focus({ preventScroll: true }); if (!b.locked) this.drag(e, b, d) })
      lane.append(d)
    }
  }

  private select(id: string) {
    this.selId = id
    this.delBtn.disabled = !id
    this.body.querySelectorAll<HTMLElement>('.ctl-block').forEach(el => el.classList.toggle('sel', el.dataset.id === id))
  }

  private deleteSelected() {
    const b = this.blocks.find(x => x.id === this.selId)
    if (!b) return
    this.select('')
    this.onDelete(b)
  }

  private drag(e: PointerEvent, b: TLBlock, el: HTMLElement) {
    e.preventDefault(); e.stopPropagation()
    el.setPointerCapture(e.pointerId)
    const mode = (e.target as HTMLElement).classList.contains('l') ? 'in' : (e.target as HTMLElement).classList.contains('r') ? 'out' : 'move'
    const x0 = e.clientX
    const o = { start: b.start, dur: b.dur, trimIn: b.trimIn ?? 0 }
    let moved = false
    const move = (ev: PointerEvent) => {
      if (!moved && Math.abs(ev.clientX - x0) < 3) return // a click only selects
      moved = true
      const dt = (ev.clientX - x0) / this.pps
      if (mode === 'move') b.start = Math.max(0, snap(o.start + dt))
      else if (mode === 'out') {
        const max = b.srcLen != null ? b.srcLen - (b.trimIn ?? 0) : 60
        b.dur = Math.min(max, Math.max(SNAP, snap(o.dur + dt)))
      }
      else { // trim the beginning: the block starts later and the source skips ahead by the same amount
        let d = snap(dt)
        d = Math.max(d, -o.start, b.trimIn != null || b.srcLen != null ? -o.trimIn : -o.start)
        d = Math.min(d, o.dur - SNAP)
        b.start = o.start + d; b.dur = o.dur - d
        if (b.lane !== 'face') b.trimIn = Math.max(0, o.trimIn + d)
      }
      el.style.left = `${b.start * this.pps}px`; el.style.width = `${Math.max(6, b.dur * this.pps)}px`
      this.tip.hidden = false
      this.tip.textContent = `${b.label}: ${b.start.toFixed(2)}s → ${(b.start + b.dur).toFixed(2)}s${b.trimIn ? ` (trim ${b.trimIn.toFixed(2)}s)` : ''}`
    }
    const up = () => {
      el.removeEventListener('pointermove', move); el.removeEventListener('pointerup', up)
      this.tip.hidden = true
      if (moved) this.onChange(b)
    }
    el.addEventListener('pointermove', move); el.addEventListener('pointerup', up)
  }

  private tick = () => {
    if (!this.playing || !this.el.isConnected) { this.headX.style.display = 'none'; return }
    const t = (performance.now() - this.playT0) / 1000
    this.headX.style.display = ''
    this.headX.style.transform = `translateX(${t * this.pps}px)`
    if (t > this.total) { this.playing = false; this.headX.style.display = 'none'; return }
    requestAnimationFrame(this.tick)
  }
}
