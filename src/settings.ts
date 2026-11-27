// Settings: the "servers" page — Brain (AI chat), Voice (TTS engines), Hearing (speech-to-text),
// Eyes (vision), and Motion capture. Everything is saved with the studio's settings.
import { toWav } from './creator'
import type { MocapOptions } from './mocap'

export interface ServerCfg { url: string, model: string, key: string }
export interface StudioSettings {
  brain: ServerCfg
  hearing: ServerCfg & { language: string, autoSend: boolean }
  eyes: ServerCfg & { source: 'off' | 'stage' | 'webcam' }
  voice: { engine: 'qwen' | 'chatterbox' }
  comfy: { url: string }
  mocap: MocapOptions
}

export const DEFAULT_SETTINGS: StudioSettings = {
  brain: { url: '', model: '', key: '' },
  hearing: { url: 'http://127.0.0.1:8089/v1', model: 'whisper-1', key: '', language: 'en', autoSend: false },
  eyes: { url: '', model: '', key: '', source: 'off' },
  voice: { engine: 'qwen' },
  comfy: { url: 'http://127.0.0.1:8188' },
  mocap: { face: true, body: true, hands: true, legs: false, mirror: true, smooth: 0.5 },
}

export interface SettingsHost {
  get: () => StudioSettings
  save: () => void
  activeName: () => string | undefined
  startMocap: () => void
  stopMocap: () => void
  mocapOn: () => boolean
  cameras: () => Promise<MediaDeviceInfo[]>
  snapshot: () => string // stage image as a data URL
  note: (t: string, k?: '' | 'ok' | 'err') => void
}

const esc = (s: string) => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]!))
/** Talk to any server through the studio (no browser CORS trouble). */
export const forward = (to: string, init: RequestInit) => fetch(`/api/forward?to=${encodeURIComponent(to)}`, { ...init, method: 'POST' })
const join = (base: string, path: string) => `${base.replace(/\/+$/, '')}${path}`
const auth = (c: ServerCfg): Record<string, string> => (c.key ? { authorization: `Bearer ${c.key}` } : {})

/** Ask a chat model (optionally with an image). */
export async function chat(c: ServerCfg, messages: unknown[]) {
  const r = await forward(join(c.url, '/chat/completions'), { headers: { 'content-type': 'application/json', ...auth(c) }, body: JSON.stringify({ model: c.model || 'default', messages, temperature: 0.8 }) })
  const j = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(j.error?.message || j.error || `HTTP ${r.status}`)
  return String(j.choices?.[0]?.message?.content ?? '').replace(/<think>[\s\S]*?<\/think>/g, '').trim()
}

/** Speech (any recording) -> text through the Hearing server. */
export async function transcribe(c: StudioSettings['hearing'], blob: Blob) {
  const { wav } = await toWav(blob, 60)
  const fd = new FormData()
  fd.append('file', wav, 'speech.wav'); fd.append('model', c.model || 'whisper-1')
  if (c.language) fd.append('language', c.language)
  const r = await forward(join(c.url, '/audio/transcriptions'), { headers: auth(c), body: fd })
  const j = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(j.error?.message || j.error || `HTTP ${r.status}`)
  return String(j.text ?? '').trim()
}

/** Record from the mic until stop() (or maxSec). */
export function recordMic(maxSec = 15) {
  let stopFn = () => {}
  const done = (async () => {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    const rec = new MediaRecorder(stream), chunks: Blob[] = []
    rec.ondataavailable = e => chunks.push(e.data)
    const finished = new Promise<Blob>(res => { rec.onstop = () => { stream.getTracks().forEach(t => t.stop()); res(new Blob(chunks, { type: rec.mimeType })) } })
    rec.start()
    const t = setTimeout(() => rec.state === 'recording' && rec.stop(), maxSec * 1000)
    stopFn = () => { clearTimeout(t); if (rec.state === 'recording') rec.stop() }
    return finished
  })()
  return { done, stop: () => stopFn() }
}

type Tab = 'brain' | 'voice' | 'hearing' | 'eyes' | 'mocap' | 'comfy'

export class SettingsWindow {
  readonly el = document.createElement('section')
  private tab: Tab = 'voice'
  private poll = 0

  constructor(private layer: HTMLElement, private host: SettingsHost) {
    this.el.className = 'designer settings'
    this.el.addEventListener('keydown', e => e.stopPropagation())
  }

  open(tab?: Tab) {
    if (tab) this.tab = tab
    this.el.innerHTML = `
      <header class="chat-head"><b>⚙ Settings</b><span class="chat-state">servers — the character's brain, voice, ears and eyes (motion capture lives in 🕺 Animation Studio)</span><button class="icon close">×</button></header>
      <div class="st"><nav class="st-nav">
        <button data-t="brain">🧠 Brain</button><button data-t="voice">🔊 Voice</button><button data-t="hearing">👂 Hearing</button>
        <button data-t="eyes">👁 Eyes</button><button data-t="comfy">🧩 ComfyUI</button></nav>
        <div class="st-body"></div></div>`
    if (!this.el.isConnected) this.layer.append(this.el)
    this.el.style.zIndex = '70'
    this.el.querySelector<HTMLElement>('.close')!.onclick = () => { clearInterval(this.poll); this.el.remove() }
    this.el.querySelectorAll<HTMLElement>('.st-nav button').forEach((b) => { b.onclick = () => { this.tab = b.dataset.t as Tab; this.render() } })
    this.render()
  }

  private render() {
    clearInterval(this.poll)
    this.el.querySelectorAll<HTMLElement>('.st-nav button').forEach(b => b.classList.toggle('on', b.dataset.t === this.tab))
    const body = this.el.querySelector<HTMLElement>('.st-body')!
    const s = this.host.get()
    const q = <T extends HTMLElement = HTMLElement>(sel: string) => body.querySelector(sel) as T
    const serverFields = (c: ServerCfg, hint: string, ph: string) => `
      <label>Server address (OpenAI-compatible) <input class="f-url" type="text" value="${esc(c.url)}" placeholder="${ph}" /></label>
      <label>Model <input class="f-model" type="text" value="${esc(c.model)}" placeholder="model name" /></label>
      <label>API key <span class="hint">(only for cloud servers)</span><input class="f-key" type="password" value="${esc(c.key)}" /></label>
      <p class="hint">${hint}</p>`
    const bindServer = (c: ServerCfg) => {
      for (const [cls, key] of [['.f-url', 'url'], ['.f-model', 'model'], ['.f-key', 'key']] as const) {
        q<HTMLInputElement>(cls).onchange = (e) => { c[key] = (e.target as HTMLInputElement).value.trim(); this.host.save() }
      }
    }
    const result = (t: string, ok = true) => { const r = q('.st-result'); r.textContent = t; r.className = `st-result ${ok ? 'ok' : 'err'}` }

    if (this.tab === 'brain') {
      body.innerHTML = `<h2>🧠 Brain — AI chat</h2>
        <p>Used when a character's chat is in <b>AI mode</b> (they answer in character). Works with any OpenAI-compatible server: LM Studio, Ollama, llama.cpp, vLLM, or a cloud API.</p>
        ${serverFields(s.brain, 'Examples — Ollama: http://127.0.0.1:11434/v1 · LM Studio: http://127.0.0.1:1234/v1 · llama.cpp: http://127.0.0.1:8080/v1. A character can still use its own server in its chat ⚙.', 'http://127.0.0.1:11434/v1')}
        <div class="row gap"><button class="primary st-test">Test brain</button><span class="st-result"></span></div>`
      bindServer(s.brain)
      q('.st-test').onclick = async () => {
        if (!s.brain.url) return result('Enter a server address first', false)
        result('Thinking…')
        try { result(`✓ “${await chat(s.brain, [{ role: 'user', content: 'Say hello in five words.' }])}”`) }
        catch (e) { result(`✗ ${(e as Error).message}`, false) }
      }
    }

    if (this.tab === 'voice') {
      body.innerHTML = `<h2>🔊 Voice — speech engines</h2>
        <p>Both run on this computer. An 8 GB graphics card fits <b>one at a time</b>, so switching here stops the other.</p>
        <div class="gpu"><div class="gpu-bar"><span></span></div><small class="gpu-txt">checking…</small></div>
        <div class="eng" data-e="qwen"><div><b>Qwen3-TTS</b><small>Cloned voices, 10 languages. Laughs become “Ha ha ha!”.</small></div><span class="eng-state"></span><button class="primary eng-use">Use Qwen</button><button class="eng-off">Stop</button></div>
        <div class="eng" data-e="chatterbox"><div><b>Chatterbox Turbo</b><small>Cloned voices + real laughs, sighs, gasps (English).</small></div><span class="eng-state"></span><button class="primary eng-use">Use Chatterbox</button><button class="eng-off">Unload</button></div>
        <label>Engine for new characters <select class="st-engine"><option value="qwen">Qwen3-TTS</option><option value="chatterbox">Chatterbox Turbo</option></select></label>
        <p class="hint">Each character picks its own engine and voice in its chat ⚙. Clone new voices in <b>+ Character</b>.</p>
        <span class="st-result"></span>`
      q<HTMLSelectElement>('.st-engine').value = s.voice.engine
      q<HTMLSelectElement>('.st-engine').onchange = (e) => { s.voice.engine = (e.target as HTMLSelectElement).value as 'qwen' | 'chatterbox'; this.host.save() }
      const paint = (st: any) => {
        const g = st.gpu
        q('.gpu-txt').textContent = g ? `${g.name} · ${(g.used / 1024).toFixed(1)} of ${(g.total / 1024).toFixed(1)} GB in use` : 'graphics card info unavailable'
        q<HTMLElement>('.gpu-bar span').style.width = g ? `${Math.round(g.used / g.total * 100)}%` : '0'
        const set = (e: string, txt: string, on: boolean) => { const el = body.querySelector(`.eng[data-e=${e}] .eng-state`)!; el.textContent = txt; el.className = `eng-state ${on ? 'on' : ''}` }
        set('qwen', st.qwen.up ? '● running' : '○ stopped', st.qwen.up)
        set('chatterbox', st.chatterbox.loaded ? '● loaded' : st.chatterbox.up ? '○ ready (not loaded)' : '○ stopped', st.chatterbox.loaded)
      }
      const refresh = () => fetch('/api/engines').then(r => r.json()).then(paint).catch(() => {})
      refresh(); this.poll = window.setInterval(refresh, 4000)
      body.querySelectorAll<HTMLElement>('.eng').forEach((row) => {
        const e = row.dataset.e!
        row.querySelector<HTMLElement>('.eng-use')!.onclick = async () => {
          result(`Starting ${e === 'qwen' ? 'Qwen' : 'Chatterbox'}… (can take a minute)`)
          const r = await fetch(`/api/engines/${e}/${e === 'qwen' ? 'start' : 'load'}`, { method: 'POST' }).then(r => r.json()).catch(() => null)
          if (r) paint(r)
          result(r?.ok !== false ? `✓ ${e === 'qwen' ? 'Qwen' : 'Chatterbox'} is ready` : '✗ couldn’t start it', r?.ok !== false)
        }
        row.querySelector<HTMLElement>('.eng-off')!.onclick = async () => {
          const r = await fetch(`/api/engines/${e}/${e === 'qwen' ? 'stop' : 'unload'}`, { method: 'POST' }).then(r => r.json()).catch(() => null)
          if (r) paint(r)
        }
      })
    }

    if (this.tab === 'hearing') {
      body.innerHTML = `<h2>👂 Hearing — speech to text</h2>
        <p>Talk instead of typing: the <b>🎤</b> button in each chat window records you and turns it into text. Runs locally with Whisper (on the CPU, so it doesn't fight the voices for the graphics card).</p>
        ${serverFields(s.hearing, 'Default: the built-in local Whisper at http://127.0.0.1:8089/v1. Any OpenAI-compatible /audio/transcriptions server works.', 'http://127.0.0.1:8089/v1')}
        <div class="row gap"><label style="flex:1">Language <input class="f-lang" type="text" value="${esc(s.hearing.language)}" placeholder="en" /></label>
          <label class="check"><input class="f-auto" type="checkbox" ${s.hearing.autoSend ? 'checked' : ''} /> Send right after I stop talking</label></div>
        <div class="row gap"><button class="primary st-rec">🎤 Test: talk for a few seconds</button><span class="st-result"></span></div>`
      bindServer(s.hearing)
      q<HTMLInputElement>('.f-lang').onchange = (e) => { s.hearing.language = (e.target as HTMLInputElement).value.trim(); this.host.save() }
      q<HTMLInputElement>('.f-auto').onchange = (e) => { s.hearing.autoSend = (e.target as HTMLInputElement).checked; this.host.save() }
      let rec: ReturnType<typeof recordMic> | null = null
      q('.st-rec').onclick = async () => {
        const btn = q('.st-rec')
        if (rec) { rec.stop(); return }
        try {
          rec = recordMic(8); btn.textContent = '■ Stop'; result('Listening…')
          const blob = await rec.done
          btn.textContent = '🎤 Test: talk for a few seconds'; rec = null
          result('Transcribing… (first time loads Whisper)')
          result(`✓ “${await transcribe(s.hearing, blob)}”`)
        }
        catch (e) { rec = null; btn.textContent = '🎤 Test: talk for a few seconds'; result(`✗ ${(e as Error).message}`, false) }
      }
    }

    if (this.tab === 'eyes') {
      body.innerHTML = `<h2>👁 Eyes — vision</h2>
        <p>Lets characters <b>see</b> while chatting in AI mode: a picture of the stage or your webcam goes along with your message. Needs a vision model (e.g. Qwen2.5-VL, LLaVA, Gemma 3 in Ollama / LM Studio).</p>
        ${serverFields(s.eyes, 'Leave empty to use the Brain server (if that model can see images).', 'http://127.0.0.1:11434/v1')}
        <label>What they see <select class="f-src"><option value="off">Nothing (eyes off)</option><option value="stage">The stage (what the 3D camera sees)</option><option value="webcam">My webcam</option></select></label>
        <div class="row gap"><button class="primary st-test">Test: what do you see?</button><span class="st-result"></span></div>`
      bindServer(s.eyes)
      q<HTMLSelectElement>('.f-src').value = s.eyes.source
      q<HTMLSelectElement>('.f-src').onchange = (e) => { s.eyes.source = (e.target as HTMLSelectElement).value as 'off' | 'stage' | 'webcam'; this.host.save() }
      q('.st-test').onclick = async () => {
        const c = s.eyes.url ? s.eyes : s.brain
        if (!c.url) return result('Set an Eyes or Brain server first', false)
        result('Looking…')
        try { result(`✓ “${await chat(c, [{ role: 'user', content: [{ type: 'text', text: 'Describe this picture in one sentence.' }, { type: 'image_url', image_url: { url: this.host.snapshot() } }] }])}”`) }
        catch (e) { result(`✗ ${(e as Error).message}`, false) }
      }
    }

    if (this.tab === 'comfy') {
      body.innerHTML = `<h2>🧩 ComfyUI bridge</h2>
        <p>Run your own <b>ComfyUI</b> workflows from the studio — backdrops now, and more (depth, video, textures) as we add them. ComfyUI runs separately on this computer or another one.</p>
        <label>ComfyUI address <input class="f-curl" type="text" value="${esc(s.comfy.url)}" placeholder="http://127.0.0.1:8188" /></label>
        <div class="row gap"><button class="primary st-test">Test connection</button><span class="st-result"></span></div>
        <h3 style="margin:8px 0 0">Workflows</h3>
        <p class="hint">In ComfyUI open your workflow, then <b>Workflow › Export (API)</b> (or “Save (API Format)”). Add that file here. The studio finds the prompt and seed nodes by itself.</p>
        <div class="row gap"><input class="f-wfname" type="text" placeholder="name, e.g. Backdrop (SDXL)" /><button class="st-add">+ Add workflow file…</button><input class="f-wf" type="file" accept=".json" hidden /></div>
        <ul class="as-takes cf-list"></ul>`
      q<HTMLInputElement>('.f-curl').onchange = (e) => { s.comfy.url = (e.target as HTMLInputElement).value.trim() || 'http://127.0.0.1:8188'; this.host.save() }
      q('.st-test').onclick = async () => {
        result('Connecting…')
        const r = await fetch(`/api/comfy/status?url=${encodeURIComponent(s.comfy.url)}`).then(r => r.json()).catch(() => null)
        if (!r?.ok) return result('✗ ComfyUI is not reachable at that address (is it running?)', false)
        result(`✓ ComfyUI ${r.version ?? ''} · ${(r.devices ?? []).map((d: any) => `${d.name.replace(/^cuda:\d+\s*/, '')} (${(d.free / 2 ** 30).toFixed(1)} of ${(d.vram / 2 ** 30).toFixed(1)} GB free)`).join(', ')}`)
      }
      const list = q('.cf-list')
      const load = async () => {
        const r = await fetch('/api/comfy/workflows').then(r => r.json()).catch(() => ({ items: [] }))
        list.innerHTML = r.items.map((w: any) => `<li data-n="${esc(w.name)}"><span><b>${esc(w.name)}</b> <small class="hint">${w.nodes} nodes · prompt ${w.promptNode ? '✓' : '✗'} · seed ${w.seedNode ? '✓' : '—'} · size ${w.sizeNode ? '✓' : '—'}</small></span><button class="icon cf-del" title="Remove">×</button></li>`).join('') || '<p class="hint">No workflows yet.</p>'
        list.querySelectorAll<HTMLElement>('li').forEach((li) => { li.querySelector<HTMLElement>('.cf-del')!.onclick = async () => { await fetch(`/api/comfy/workflows?name=${encodeURIComponent(li.dataset.n!)}`, { method: 'DELETE' }); load() } })
      }
      load()
      const file = q<HTMLInputElement>('.f-wf')
      q('.st-add').onclick = () => file.click()
      file.onchange = async () => {
        const f = file.files?.[0]; file.value = ''
        if (!f) return
        let workflow: unknown
        try { workflow = JSON.parse(await f.text()) } catch { return result('✗ that file is not JSON', false) }
        const name = q<HTMLInputElement>('.f-wfname').value.trim() || f.name.replace(/\.json$/i, '')
        const r = await fetch('/api/comfy/workflows', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ name, workflow }) }).then(r => r.json()).catch(() => null)
        if (!r?.ok) return result(`✗ ${r?.error ?? 'could not add it'}`, false)
        result(`✓ added “${name}”${r.promptNode ? '' : ' — no text prompt node found, it will run as-is'}`)
        load()
      }
    }

    if (this.tab === 'mocap') {
      const m = s.mocap
      body.innerHTML = `<h2>🎥 Motion capture — webcam</h2>
        <p>Move, and the selected character moves with you: head, face (blinks, mouth), upper body and fingers. Runs locally — nothing leaves your computer.</p>
        <div class="checks">
          <label class="check"><input data-k="face" type="checkbox" ${m.face ? 'checked' : ''} /> Face & head</label>
          <label class="check"><input data-k="body" type="checkbox" ${m.body ? 'checked' : ''} /> Upper body & arms</label>
          <label class="check"><input data-k="hands" type="checkbox" ${m.hands ? 'checked' : ''} /> Hands & fingers</label>
          <label class="check"><input data-k="legs" type="checkbox" ${m.legs ? 'checked' : ''} /> Legs (needs your whole body in view)</label>
          <label class="check"><input data-k="mirror" type="checkbox" ${m.mirror ? 'checked' : ''} /> Mirror me (raise your right hand → her left, like a mirror)</label>
        </div>
        <label class="slider">Smoothing <input class="f-smooth" type="range" min="0" max="0.9" step="0.05" value="${m.smooth}" /><output>${m.smooth}</output></label>
        <label>Camera <select class="f-cam"><option value="">Default camera</option></select></label>
        <div class="row gap"><button class="primary st-mocap"></button><span class="st-result"></span></div>
        <p class="hint">Tip: sit back so your shoulders and hands are in view, with light on your face. Shortcut: the 🎥 button in the top bar.</p>`
      body.querySelectorAll<HTMLInputElement>('.checks input').forEach((cb) => { cb.onchange = () => { (m as any)[cb.dataset.k!] = cb.checked; this.host.save() } })
      const sm = q<HTMLInputElement>('.f-smooth')
      sm.oninput = () => { m.smooth = Number(sm.value); (sm.nextElementSibling as HTMLElement).textContent = sm.value; this.host.save() }
      const cam = q<HTMLSelectElement>('.f-cam')
      this.host.cameras().then((list) => { for (const d of list) cam.add(new Option(d.label || `Camera ${cam.length}`, d.deviceId)); cam.value = m.camera ?? '' })
      cam.onchange = () => { m.camera = cam.value || undefined; this.host.save() }
      const btn = q('.st-mocap')
      const paintBtn = () => { btn.textContent = this.host.mocapOn() ? '■ Stop motion capture' : `🎥 Start on ${this.host.activeName() ?? 'the selected character'}` }
      paintBtn()
      btn.onclick = () => { if (this.host.mocapOn()) this.host.stopMocap(); else this.host.startMocap(); setTimeout(paintBtn, 300) }
    }
  }
}
