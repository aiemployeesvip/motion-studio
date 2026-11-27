// A floating chat window for one character: type a line (with [cues]) and the character performs it,
// or switch to AI mode and the character answers with its own brain + voice.
import type { Character } from './character'
import { listVoices } from './voice'
import { codesFor, cueLibrary } from './cuelib'

const esc = (s: string) => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]!))

export class ChatWindow {
  /** speech -> text (set from Settings → Hearing) */
  static hear?: (b: Blob) => Promise<string>
  static autoSend?: () => boolean
  readonly el: HTMLElement
  private log: HTMLElement
  private input: HTMLTextAreaElement
  private status: HTMLElement
  private busy = false

  constructor(public ch: Character, private layer: HTMLElement, private onChange: () => void, private onFocus: () => void, pos?: { x: number, y: number, w: number, h: number }) {
    const c = ch.cfg
    this.el = document.createElement('section')
    this.el.className = 'chat'
    this.el.style.setProperty('--c', c.color)
    const p = pos ?? { x: 330, y: 90, w: 400, h: 480 }
    // never open smaller than a comfortable size (old saved sizes could have shrunk)
    const w = Math.max(380, Math.min(p.w || 400, window.innerWidth - 40)), h = Math.max(460, Math.min(p.h || 480, window.innerHeight - 80))
    const x = Math.max(0, Math.min(p.x, window.innerWidth - w - 10)), y = Math.max(0, Math.min(p.y, window.innerHeight - h - 10))
    Object.assign(this.el.style, { left: `${x}px`, top: `${y}px`, width: `${w}px`, height: `${h}px` })
    this.el.innerHTML = `
      <header class="chat-head"><span class="dot"></span><b class="chat-name"></b>
        <span class="chat-state"></span>
        <button class="icon set" title="Voice & brain settings">⚙</button>
        <button class="icon min" title="Minimize">–</button>
        <button class="icon close" title="Close (the character stays on stage)">×</button></header>
      <div class="chat-settings" hidden>
        <label>Voice engine <select class="engine">
          <option value="qwen">Qwen3-TTS (local)</option>
          <option value="chatterbox">Chatterbox Turbo (local · real laughs & sighs)</option></select></label>
        <label>Voice <span class="row"><select class="voice"></select><button class="icon refresh" title="Reload voices">⟳</button></span></label>
        <details class="clone"><summary>🎙 Clone a new voice for this character</summary>
          <p class="hint">10–20 seconds of clear speech, one person, no music. Upload a clip or record yourself.</p>
          <div class="row gap"><button class="cl-file">Upload audio…</button><button class="cl-rec">● Record</button><span class="cl-len hint"></span></div>
          <input class="cl-audio" type="file" hidden />
          <input class="cl-name" type="text" placeholder="voice name" />
          <textarea class="cl-text" rows="2" placeholder="what the clip says (optional — helps Qwen)"></textarea>
          <div class="row gap"><button class="primary cl-go" disabled>Clone & use it</button><span class="cl-state hint"></span></div>
        </details>
        <label class="check" style="flex-direction:row"><input class="a2f" type="checkbox" /> Face from voice — Audio2Face-3D (lips, jaw, cheeks; runs on the CPU)</label>
        <label>Cue sounds <select class="soundCues">
          <option value="auto">Automatic — real sound if the engine can, else words</option>
          <option value="spoken">Always words (“Ha ha ha!”)</option>
          <option value="off">Silent (face + animation only)</option></select></label>
        <label>Mode <select class="mode">
          <option value="script">Script — says exactly what I type</option>
          <option value="ai">AI — answers in character</option></select></label>
        <div class="ai" hidden>
          <label>AI server (OpenAI-compatible) <input class="llmUrl" placeholder="http://127.0.0.1:8080/v1" /></label>
          <label>Model <input class="llmModel" placeholder="model name" /></label>
          <label>API key (optional) <input class="llmKey" type="password" placeholder="only for cloud servers" /></label>
          <label>Personality <textarea class="persona" rows="3" placeholder="You are Pinkie, a cheerful bunny-girl VTuber who…"></textarea></label>
        </div>
      </div>
      <div class="chat-log"></div>
      <footer class="chat-foot">
        <ul class="cue-suggest" hidden></ul>
        <textarea class="chat-input" rows="2" placeholder="Say something… use [wave] [laugh] [peace] cues. Enter sends."></textarea>
        <div class="chat-btns"><button class="primary send">Send</button><div class="row" style="gap:4px"><button class="mic" title="Talk instead of typing (⚙ Settings → Hearing)">🎤</button><button class="liveface" title="Live face: your microphone drives this character's mouth (Audio2Face)">👄</button><button class="stop" title="Stop talking">■</button></div></div>
      </footer>`
    layer.append(this.el)
    const q = <T extends HTMLElement>(s: string) => this.el.querySelector(s) as T
    this.log = q('.chat-log'); this.input = q('.chat-input'); this.status = q('.chat-state')
    this.rename()

    // settings
    const settings = q('.chat-settings'), voice = q<HTMLSelectElement>('.voice'), mode = q<HTMLSelectElement>('.mode'), ai = q('.ai')
    const fields = ['llmUrl', 'llmModel', 'llmKey', 'persona'] as const
    q('.set').onclick = () => { settings.hidden = !settings.hidden; if (!settings.hidden) this.loadVoices(voice) }
    mode.value = c.mode; ai.hidden = c.mode !== 'ai'
    mode.onchange = () => { c.mode = mode.value as 'script' | 'ai'; ai.hidden = c.mode !== 'ai'; onChange() }
    voice.onchange = () => { c.voice = voice.value; onChange() }
    const a2f = q<HTMLInputElement>('.a2f')
    a2f.checked = Boolean(c.a2f)
    a2f.onchange = () => { c.a2f = a2f.checked; onChange() }
    const sc = q<HTMLSelectElement>('.soundCues')
    sc.value = c.soundCues === 'tag' || !c.soundCues ? 'auto' : c.soundCues
    sc.onchange = () => { c.soundCues = sc.value as 'auto' | 'spoken' | 'off'; onChange() }
    const eng = q<HTMLSelectElement>('.engine')
    eng.value = c.engine ?? 'qwen'
    eng.onchange = () => { c.engine = eng.value as 'qwen' | 'chatterbox'; onChange(); this.loadVoices(voice) }
    q('.refresh').onclick = () => this.loadVoices(voice)
    for (const f of fields) {
      const inp = q<HTMLInputElement>(`.${f}`)
      inp.value = c[f] || ''
      inp.onchange = () => { c[f] = inp.value.trim(); onChange() }
    }
    voice.add(new Option(c.voice || '(default)', c.voice))

    // 🎙 clone a new voice right here
    let clip: { wav: Blob, seconds: number } | null = null
    let clRec: MediaRecorder | null = null
    const clName = q<HTMLInputElement>('.cl-name'), clGo = q<HTMLButtonElement>('.cl-go'), clState = q('.cl-state'), clLen = q('.cl-len')
    clName.value = c.name.toLowerCase().replace(/[^a-z0-9]+/g, '-')
    const setClip = async (b: Blob, label: string) => {
      const { toWav } = await import('./creator')
      try {
        clip = await toWav(b)
        clLen.textContent = `${label} · ${clip.seconds.toFixed(1)}s${clip.seconds < 5.5 ? ' — too short (need 6s+)' : ''}`
        clGo.disabled = clip.seconds < 5.5
      }
      catch { clState.textContent = 'couldn’t read that audio' }
    }
    const clIn = q<HTMLInputElement>('.cl-audio')
    q('.cl-file').onclick = () => clIn.click()
    clIn.onchange = () => { const f = clIn.files?.[0]; clIn.value = ''; if (f) setClip(f, f.name) }
    q('.cl-rec').onclick = async () => {
      const btn = q('.cl-rec')
      if (clRec?.state === 'recording') { clRec.stop(); return }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
        const chunks: Blob[] = []
        clRec = new MediaRecorder(stream)
        clRec.ondataavailable = e => chunks.push(e.data)
        clRec.onstop = () => { stream.getTracks().forEach(t => t.stop()); btn.textContent = '● Record'; setClip(new Blob(chunks, { type: clRec!.mimeType }), 'recording') }
        clRec.start(); btn.textContent = '■ Stop'
        const t0 = Date.now(); const tick = setInterval(() => { if (clRec?.state !== 'recording') return clearInterval(tick); const sec = (Date.now() - t0) / 1000; clLen.textContent = `recording… ${sec.toFixed(0)}s`; if (sec >= 20) clRec.stop() }, 300)
      }
      catch { clState.textContent = 'microphone not available' }
    }
    clGo.onclick = async () => {
      if (!clip) return
      const name = clName.value.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, '-')
      if (!name) { clState.textContent = 'give the voice a name'; return }
      clGo.disabled = true; clState.textContent = 'cloning…'
      const { b64 } = await import('./creator')
      const r = await fetch('/api/voices', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ name, ref_text: q<HTMLTextAreaElement>('.cl-text').value.trim(), wav_b64: await b64(clip.wav) }) }).then(r => r.json()).catch(() => null)
      clGo.disabled = false
      if (!r?.ok) { clState.textContent = `✗ ${r?.error ?? 'failed'}`; return }
      c.voice = r.name; onChange()
      await this.loadVoices(voice)
      voice.value = r.name
      clState.textContent = c.engine === 'chatterbox' || r.qwen ? `✓ ${c.name} now speaks with “${r.name}”` : `✓ saved — start Qwen (⚙ Settings → Voice) or switch to Chatterbox to hear it`
    }

    // sending
    q('.send').onclick = () => this.send()
    // 👄 live face from the microphone (Audio2Face streaming)
    let liveStop: (() => void) | null = null
    const lf = q('.liveface')
    lf.onclick = async () => {
      if (liveStop) { liveStop(); liveStop = null; lf.classList.remove('on'); this.setState(''); return }
      try {
        const { startLiveFace } = await import('./livefaces')
        liveStop = await startLiveFace(this.ch, (s2) => this.setState(s2))
        lf.classList.add('on')
      }
      catch (e) { this.add('sys', `Live face couldn't start: ${(e as Error).message}`) }
    }
    let rec: { stop: () => void } | null = null
    const mic = q('.mic')
    mic.onclick = async () => {
      if (rec) { rec.stop(); return }
      if (!ChatWindow.hear) return this.add('sys', 'Hearing is not set up — ⚙ Settings → Hearing.')
      try {
        const { recordMic } = await import('./settings')
        const r = recordMic(20); rec = r
        mic.classList.add('on'); mic.textContent = '■'; this.setState('listening… (click 🎤 again to stop)')
        const blob = await r.done
        rec = null; mic.classList.remove('on'); mic.textContent = '🎤'; this.setState('hearing…')
        const text = await ChatWindow.hear(blob)
        this.setState('')
        if (!text) return
        this.input.value = (this.input.value ? `${this.input.value} ` : '') + text
        if (ChatWindow.autoSend?.()) this.send(); else this.input.focus()
      }
      catch (e) { rec = null; mic.classList.remove('on'); mic.textContent = '🎤'; this.setState(''); this.add('sys', `Couldn't hear you: ${(e as Error).message}`) }
    }
    q('.stop').onclick = () => { ch.stop(); this.setState('') ; this.busy = false }
    // typing "[" suggests your cue codes
    const sug = q<HTMLUListElement>('.cue-suggest')
    let picks: string[] = [], pi = 0
    const partial = () => /\[([^\]\[\n]{0,30})$/.exec(this.input.value.slice(0, this.input.selectionStart ?? 0))
    const closeSug = () => { sug.hidden = true; picks = [] }
    const drawSug = () => {
      sug.innerHTML = picks.map((w, i) => `<li class="${i === pi ? 'on' : ''}">[${w}]</li>`).join('')
      sug.querySelectorAll('li').forEach((li, i) => li.addEventListener('mousedown', (e) => { e.preventDefault(); pi = i; insert() }))
    }
    const insert = () => {
      const m = partial(); if (!m || !picks[pi]) return closeSug()
      const at = (this.input.selectionStart ?? 0) - m[0].length
      const after = this.input.value.slice(this.input.selectionStart ?? 0).replace(/^[^\]\s]*\]?/, '')
      this.input.value = `${this.input.value.slice(0, at)}[${picks[pi]}] ${after.replace(/^\s+/, '')}`
      const caret = at + picks[pi].length + 3
      this.input.setSelectionRange(caret, caret)
      closeSug()
    }
    this.input.addEventListener('input', () => {
      const m = partial()
      if (!m) return closeSug()
      const t = m[1].trim().toLowerCase()
      const words = codesFor(cueLibrary(), this.ch.cfg.id).map(c => c.word)
      picks = [...words.filter(w => w.startsWith(t)), ...words.filter(w => !w.startsWith(t) && w.includes(t))].slice(0, 8)
      pi = 0
      sug.hidden = !picks.length
      drawSug()
    })
    this.input.addEventListener('blur', () => setTimeout(closeSug, 100))
    this.input.addEventListener('keydown', (e) => {
      e.stopPropagation() // typing here never triggers studio shortcuts
      if (!sug.hidden && picks.length) {
        if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); pi = (pi + (e.key === 'ArrowDown' ? 1 : picks.length - 1)) % picks.length; drawSug(); return }
        if (e.key === 'Tab' || e.key === 'Enter') { e.preventDefault(); insert(); return }
        if (e.key === 'Escape') { e.preventDefault(); closeSug(); return }
      }
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); this.send() }
    })
    this.el.addEventListener('keydown', e => e.stopPropagation())

    // window chrome: drag by header, focus brings to front, minimize, close
    const head = q('.chat-head')
    head.addEventListener('pointerdown', (e) => {
      if ((e.target as HTMLElement).closest('button')) return
      const sx = e.clientX - this.el.offsetLeft, sy = e.clientY - this.el.offsetTop
      const move = (ev: PointerEvent) => {
        this.el.style.left = `${Math.max(0, Math.min(window.innerWidth - 80, ev.clientX - sx))}px`
        this.el.style.top = `${Math.max(0, Math.min(window.innerHeight - 30, ev.clientY - sy))}px`
      }
      const up = () => { window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up); onChange() }
      window.addEventListener('pointermove', move); window.addEventListener('pointerup', up)
    })
    this.el.addEventListener('pointerdown', () => { this.front(); onFocus() })
    new ResizeObserver(() => onChange()).observe(this.el)
    q('.min').onclick = () => { this.el.classList.toggle('min'); onChange() }
    q('.close').onclick = () => this.close()
    this.front()
  }

  rename() {
    this.el.querySelector('.chat-name')!.textContent = this.ch.cfg.name
    this.el.style.setProperty('--c', this.ch.cfg.color)
  }

  front() {
    let z = 10
    this.layer.querySelectorAll<HTMLElement>('.chat').forEach(w => { z = Math.max(z, Number(w.style.zIndex) || 10) })
    this.el.style.zIndex = String(z + 1)
  }

  get pos() { return { x: this.el.offsetLeft, y: this.el.offsetTop, w: this.el.offsetWidth, h: this.el.offsetHeight } }
  get open() { return this.el.isConnected }
  show() { if (!this.open) this.layer.append(this.el); this.el.classList.remove('min'); this.front(); this.input.focus() }
  close() { this.el.remove(); this.onChange() }

  private async loadVoices(sel: HTMLSelectElement) {
    try {
      const voices = await listVoices(this.ch.voiceBase)
      sel.innerHTML = ''
      for (const v of voices) sel.add(new Option(v.name, v.name))
      if (this.ch.cfg.voice && !voices.some(v => v.name === this.ch.cfg.voice)) sel.add(new Option(`${this.ch.cfg.voice} (not loaded)`, this.ch.cfg.voice))
      sel.value = this.ch.cfg.voice
    }
    catch { this.add('sys', this.ch.cfg.engine === 'chatterbox' ? 'Chatterbox voice server is not running yet.' : 'Voice server is not running — start the Pinkie voice (Qwen TTS) to list voices.') }
  }

  private setState(s: string) { this.status.textContent = s }

  add(who: 'you' | 'char' | 'sys', text: string) {
    const d = document.createElement('div')
    d.className = `msg ${who}`
    d.innerHTML = who === 'sys' ? esc(text) : `<b>${esc(who === 'you' ? 'You' : this.ch.cfg.name)}</b> ${esc(text).replace(/\[([^\]]{1,40})\]/g, '<span class="cue">[$1]</span>')}`
    this.log.append(d)
    this.log.scrollTop = this.log.scrollHeight
  }

  async send(text = this.input.value.trim()) {
    if (!text) return
    this.input.value = ''
    const c = this.ch.cfg
    let line = text
    if (c.mode === 'ai') {
      this.add('you', text)
      this.setState('thinking…')
      try { line = await this.ch.reply(text) }
      catch (e) { this.add('sys', (e as Error).message); this.setState(''); return }
    }
    this.add('char', line)
    this.busy = true
    await this.ch.perform(line, (ev) => {
      if (ev.kind === 'status') this.setState(ev.text)
      else if (ev.kind === 'line') this.setState('speaking…')
      else if (ev.kind === 'error') { this.add('sys', ev.text); this.setState('') }
      else if (ev.kind === 'done') this.setState('')
    })
    this.busy = false
  }
}
