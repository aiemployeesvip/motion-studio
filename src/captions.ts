// Read-along captions: the line being spoken, word by word, lit up in the speaker's colour as it is said.
// Used on the stage overlay and in the pop-out window (which listens on a BroadcastChannel).

export interface SayMsg { type: 'say', id: string, name: string, color: string, text: string, dur: number, at: number }
export interface StyleMsg { type: 'style', size: number, names: boolean }
export type CaptionMsg = SayMsg | StyleMsg | { type: 'clear' }

export const CAPTION_CHANNEL = 'motion-studio-captions'

interface Live { msg: SayMsg, el: HTMLElement, words: HTMLElement[], ends: number[] }

/** Rough spoken weight of a word: longer words and punctuation pauses take more time. */
function weight(w: string) {
  const core = w.replace(/[^\p{L}\p{N}']/gu, '')
  let n = Math.max(1, core.length) + 1.5
  if (/[,;:]$/.test(w)) n += 3
  if (/[.!?…]$/.test(w)) n += 5
  return n
}

export class ReadAlong {
  private live = new Map<string, Live>()
  names = true

  constructor(private box: HTMLElement) {}

  setStyle(size: number, names: boolean) {
    this.box.style.setProperty('--ra-size', `${size}px`)
    this.names = names
    this.box.classList.toggle('no-names', !names)
  }

  say(m: SayMsg) {
    this.live.get(m.id)?.el.remove()
    const el = document.createElement('div')
    el.className = 'ra-line'
    el.style.setProperty('--c', m.color)
    const name = document.createElement('div'); name.className = 'ra-name'; name.textContent = m.name
    const text = document.createElement('div'); text.className = 'ra-text'
    const parts = m.text.split(/\s+/).filter(Boolean)
    const total = parts.reduce((s, w) => s + weight(w), 0) || 1
    let acc = 0
    const words: HTMLElement[] = [], ends: number[] = []
    for (const w of parts) {
      const s = document.createElement('span'); s.className = 'ra-w'; s.textContent = w
      text.append(s, ' ')
      acc += weight(w); words.push(s); ends.push(m.dur * acc / total)
    }
    el.append(name, text)
    this.box.append(el)
    this.live.set(m.id, { msg: m, el, words, ends })
  }

  clear() { this.box.replaceChildren(); this.live.clear() }

  /** Call every frame. */
  tick(now = performance.now()) {
    for (const [id, l] of this.live) {
      const t = (now - l.msg.at) / 1000
      let cur = l.ends.findIndex(e => t < e)
      if (cur < 0) cur = l.words.length
      l.words.forEach((w, i) => { w.classList.toggle('ra-said', i < cur); w.classList.toggle('ra-now', i === cur) })
      if (t > l.msg.dur + 1.6) { l.el.classList.add('gone'); if (t > l.msg.dur + 2.1) { l.el.remove(); this.live.delete(id) } }
    }
  }
}
