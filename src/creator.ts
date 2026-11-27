// Character Creator: name + model + voice (pick one, or clone a new one from a clip / the mic) + personality.
import { audio, listVoices, play, synthesize } from './voice'

export interface NewCharacter {
  name: string
  color: string
  model: string
  engine: 'qwen' | 'chatterbox'
  voice: string
  persona: string
}

export interface CreatorHost {
  models: () => { name: string }[]
  uploadModel: (f: File) => Promise<string | null>
  create: (c: NewCharacter) => void
  note: (text: string, kind?: '' | 'ok' | 'err') => void
}

const COLORS = ['#7ac8ff', '#ffc857', '#8be38b', '#c79bff', '#ff9a6b', '#ff7ac0']
const READ_ALOUD = 'Hi everyone! I am so happy to be here today. Let me tell you about something amazing I found. It made me laugh, it surprised me, and honestly, I think you are going to love it too.'
const esc = (s: string) => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]!))
const base = (engine: string) => (engine === 'chatterbox' ? '/tts2' : '/tts')

/** Any audio (mp3, webm recording, m4a…) -> 24 kHz mono 16-bit WAV, trimmed to `maxSec`. */
export async function toWav(blob: Blob, maxSec = 20): Promise<{ wav: Blob, seconds: number }> {
  const src = await audio().decodeAudioData(await blob.arrayBuffer())
  const sr = 24000
  const len = Math.min(src.duration, maxSec)
  const off = new OfflineAudioContext(1, Math.ceil(len * sr), sr)
  const node = off.createBufferSource(); node.buffer = src; node.connect(off.destination); node.start()
  const out = (await off.startRendering()).getChannelData(0)
  const buf = new ArrayBuffer(44 + out.length * 2), v = new DataView(buf)
  const w = (o: number, s: string) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)) }
  w(0, 'RIFF'); v.setUint32(4, 36 + out.length * 2, true); w(8, 'WAVE'); w(12, 'fmt '); v.setUint32(16, 16, true)
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true)
  w(36, 'data'); v.setUint32(40, out.length * 2, true)
  for (let i = 0; i < out.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, out[i])) * 32767, true)
  return { wav: new Blob([buf], { type: 'audio/wav' }), seconds: len }
}
export const b64 = async (b: Blob) => { const u = new Uint8Array(await b.arrayBuffer()); let s = ''; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000)); return btoa(s) }

export class CharacterCreator {
  readonly el: HTMLElement
  private clip: { wav: Blob, seconds: number } | null = null
  private recorder?: MediaRecorder
  private recTimer = 0

  constructor(private layer: HTMLElement, private host: CreatorHost) {
    this.el = document.createElement('section')
    this.el.className = 'designer creator'
    this.el.addEventListener('keydown', e => e.stopPropagation())
  }

  open() {
    this.clip = null
    const n = Math.floor(Math.random() * COLORS.length)
    this.el.innerHTML = `
      <header class="chat-head"><b>🧑‍🎤 Character Creator</b><span class="chat-state">a new character with their own look and voice</span>
        <button class="icon close" title="Close">×</button></header>
      <div class="cc">
        <fieldset><legend>1 · Who</legend>
          <div class="row gap"><input class="cc-color" type="color" value="${COLORS[n]}" title="Chat colour" />
            <input class="cc-name" type="text" placeholder="Character name, e.g. Luna" /></div>
        </fieldset>

        <fieldset><legend>2 · Look (3D model)</legend>
          <div class="row gap"><select class="cc-model"></select><button class="cc-upload">Upload .vrm…</button></div>
          <input class="cc-vrm" type="file" accept=".vrm" hidden />
          <p class="hint">VRM models work (VRoid Studio exports, Booth, VRoid Hub downloads).</p>
        </fieldset>

        <fieldset><legend>3 · Voice</legend>
          <label>Engine <select class="cc-engine">
            <option value="chatterbox">Chatterbox Turbo — real laughs & sighs (recommended)</option>
            <option value="qwen">Qwen3-TTS</option></select></label>
          <div class="seg cc-vmode"><button data-m="clone" class="on">🎙 Clone a new voice</button><button data-m="pick">Use an existing voice</button></div>
          <div class="cc-clone">
            <p class="hint">10–20 seconds of clear speech, one speaker, no music. Upload a clip or record yourself reading:</p>
            <blockquote class="cc-read">${esc(READ_ALOUD)}</blockquote>
            <div class="row gap"><button class="cc-file">Upload audio…</button><button class="cc-rec">● Record</button><button class="cc-play" disabled>▶ Hear clip</button><span class="cc-len hint"></span></div>
            <input class="cc-audio" type="file" hidden />
            <label>What the clip says <span class="hint">(helps Qwen; Chatterbox doesn't need it)</span><textarea class="cc-text" rows="2"></textarea></label>
          </div>
          <div class="cc-pick" hidden><select class="cc-voice"></select></div>
          <div class="row gap"><button class="cc-test">🔊 Test voice</button><span class="cc-status hint"></span></div>
        </fieldset>

        <fieldset><legend>4 · Personality <span class="hint">(optional — for AI chat mode)</span></legend>
          <textarea class="cc-persona" rows="2" placeholder="e.g. A calm, witty space explorer who loves telling short stories."></textarea>
        </fieldset>

        <div class="row gap cc-go"><button class="primary cc-create">✨ Create character</button><button class="cc-cancel">Cancel</button></div>
      </div>`
    if (!this.el.isConnected) this.layer.append(this.el)
    this.el.style.zIndex = '70'
    const q = <T extends HTMLElement = HTMLElement>(s: string) => this.el.querySelector(s) as T
    const close = () => { this.stopRec(); this.el.remove() }
    q('.close').onclick = close; q('.cc-cancel').onclick = close

    // model
    const model = q<HTMLSelectElement>('.cc-model')
    const fillModels = (pick?: string) => {
      model.innerHTML = this.host.models().map(m => `<option value="${esc(m.name)}">${esc(m.name.replace(/\.vrm$/i, ''))}</option>`).join('')
      if (pick) model.value = pick
    }
    fillModels()
    const vrmIn = q<HTMLInputElement>('.cc-vrm')
    q('.cc-upload').onclick = () => vrmIn.click()
    vrmIn.onchange = async () => {
      const f = vrmIn.files?.[0]; vrmIn.value = ''
      if (!f) return
      const name = await this.host.uploadModel(f)
      if (name) { fillModels(name); if (!q<HTMLInputElement>('.cc-name').value) q<HTMLInputElement>('.cc-name').value = name.replace(/\.vrm$/i, '').replace(/[_-]+/g, ' ') }
    }

    // voice
    const engine = q<HTMLSelectElement>('.cc-engine'), status = q('.cc-status')
    let mode: 'clone' | 'pick' = 'clone'
    const voiceSel = q<HTMLSelectElement>('.cc-voice')
    const loadVoices = async () => {
      try {
        const v = await listVoices(base(engine.value))
        voiceSel.innerHTML = v.map(x => `<option>${esc(x.name)}</option>`).join('') || '<option value="">(no voices yet)</option>'
      }
      catch { voiceSel.innerHTML = '<option value="">(voice engine not running)</option>' }
    }
    q('.cc-vmode').addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest<HTMLElement>('[data-m]'); if (!b) return
      mode = b.dataset.m as 'clone' | 'pick'
      q('.cc-vmode').querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b))
      q('.cc-clone').hidden = mode !== 'clone'; q('.cc-pick').hidden = mode !== 'pick'
      if (mode === 'pick') loadVoices()
    })
    engine.onchange = () => { if (mode === 'pick') loadVoices() }

    const audioIn = q<HTMLInputElement>('.cc-audio')
    const setClip = async (blob: Blob, label: string) => {
      try {
        this.clip = await toWav(blob)
        const sec = this.clip.seconds
        q('.cc-len').textContent = `${label} · ${sec.toFixed(1)}s${sec < 5.5 ? ' — too short, needs at least 6s' : sec < 10 ? ' — OK, 10–20s sounds better' : ' ✓'}`
        q<HTMLButtonElement>('.cc-play').disabled = false
      }
      catch { this.host.note('Couldn’t read that audio file', 'err') }
    }
    q('.cc-file').onclick = () => audioIn.click()
    audioIn.onchange = () => { const f = audioIn.files?.[0]; audioIn.value = ''; if (f) setClip(f, f.name) }
    q('.cc-play').onclick = () => { if (this.clip) new Audio(URL.createObjectURL(this.clip.wav)).play() }
    q('.cc-rec').onclick = () => this.toggleRec(q('.cc-rec'), q('.cc-len'), blob => { setClip(blob, 'recording'); const t = q<HTMLTextAreaElement>('.cc-text'); if (!t.value) t.value = READ_ALOUD })

    // test + create
    const voiceName = () => (mode === 'pick' ? voiceSel.value : (q<HTMLInputElement>('.cc-name').value.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '') || ''))
    const ensureClone = async () => {
      if (mode !== 'clone') return voiceSel.value
      const name = voiceName()
      if (!name) throw new Error('Give the character a name first')
      if (!this.clip) throw new Error('Upload or record a voice clip first')
      if (this.clip.seconds < 5.5) throw new Error(`The clip is ${this.clip.seconds.toFixed(1)}s — it needs at least 6 seconds of speech (10–20s is best)`)
      status.textContent = 'Cloning voice…'
      const r = await fetch('/api/voices', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ name, ref_text: q<HTMLTextAreaElement>('.cc-text').value.trim(), wav_b64: await b64(this.clip.wav) }) }).then(r => r.json()).catch(() => null)
      if (!r?.ok) throw new Error(r?.error || 'voice clone failed')
      if (engine.value === 'qwen' && !r.qwen) throw new Error('Saved — but Qwen isn’t running, so it can’t use the voice yet (Chatterbox can).')
      return r.name as string
    }
    q('.cc-test').onclick = async () => {
      try {
        const v = await ensureClone()
        status.textContent = 'Speaking…'
        const buf = await synthesize(base(engine.value), v, `Hi! I'm ${q<HTMLInputElement>('.cc-name').value.trim() || 'your new character'}. [laugh] This is what I sound like.`)
        play(buf); status.textContent = '✓ voice works'
      }
      catch (e) { const m = (e as Error).message; status.textContent = /HTTP 5\d\d$|fetch/i.test(m) ? `${engine.value === 'chatterbox' ? 'Chatterbox' : 'Qwen'} voice engine isn't running` : m }
    }
    q('.cc-create').onclick = async () => {
      const name = q<HTMLInputElement>('.cc-name').value.trim()
      if (!name) return this.host.note('Give the character a name', 'err')
      if (!model.value) return this.host.note('Pick or upload a 3D model', 'err')
      let voice = ''
      try { voice = await ensureClone() }
      catch (e) { if (mode === 'clone' && this.clip) return this.host.note((e as Error).message, 'err') } // no clip = create without a voice
      this.host.create({ name, color: q<HTMLInputElement>('.cc-color').value, model: model.value, engine: engine.value as 'qwen' | 'chatterbox', voice, persona: q<HTMLTextAreaElement>('.cc-persona').value.trim() })
      close()
    }
    q<HTMLInputElement>('.cc-name').focus()
  }

  private stopRec() { if (this.recorder?.state === 'recording') this.recorder.stop(); clearInterval(this.recTimer) }

  private async toggleRec(btn: HTMLElement, label: HTMLElement, done: (b: Blob) => void) {
    if (this.recorder?.state === 'recording') { this.stopRec(); return }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true } })
      const chunks: Blob[] = []
      const rec = new MediaRecorder(stream); this.recorder = rec
      rec.ondataavailable = e => chunks.push(e.data)
      rec.onstop = () => { stream.getTracks().forEach(t => t.stop()); btn.textContent = '● Record'; btn.classList.remove('on'); clearInterval(this.recTimer); done(new Blob(chunks, { type: rec.mimeType })) }
      rec.start()
      const t0 = Date.now()
      btn.textContent = '■ Stop'; btn.classList.add('on')
      this.recTimer = window.setInterval(() => { const s = (Date.now() - t0) / 1000; label.textContent = `recording… ${s.toFixed(0)}s`; if (s >= 20) this.stopRec() }, 250)
    }
    catch { this.host.note('Microphone not available — allow mic access for this window', 'err') }
  }
}
