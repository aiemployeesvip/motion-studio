// Animation Studio: make new animations.
//   🎥 Webcam mocap  — live puppeting + ⏺ record takes
//   📼 RGB MoCap     — toyxyz RGB MoCap (GVHMR / ExMR / FlowHMR …): pro motion capture from any video
//   ✍️ Kimodo · ⚡ ARDY · 🧱 MotionBricks — AI motion generators (local, 4-bit, 8 GB GPUs)
//   📁 Takes         — everything recorded, ready to play on any character
// Every result is saved as a .motion.json clip in the animation library (works on any VRM).
import type { Character } from './character'
import type { Mocap, MocapOptions } from './mocap'
import type { MotionFile } from './retarget'

export interface StudioHost {
  active: () => Character | undefined
  mocap: Mocap
  options: () => MocapOptions
  saveOptions: () => void
  /** save a recording into the library; returns its id */
  saveMotion: (m: MotionFile) => Promise<string | null>
  /** play a library animation on the selected character */
  play: (id: string) => void
  takes: () => { id: string, label: string }[]
  allAnims: () => { id: string, label: string }[]
  /** rescan the animation library */
  refresh: () => Promise<void>
  note: (t: string, k?: '' | 'ok' | 'err') => void
}

type Tab = 'webcam' | 'rgb' | 'kimodo' | 'ardy' | 'bricks' | 'takes'
const esc = (s: string) => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]!))
const stamp = () => new Date().toISOString().slice(5, 16).replace('T', ' ').replace(':', '.')

const AI_MODELS: Record<'kimodo' | 'ardy' | 'bricks', { icon: string, name: string, what: string, how: string, link: string }> = {
  kimodo: {
    icon: '✍️', name: 'Kimodo — text to motion', link: 'https://research.nvidia.com/labs/sil/projects/kimodo',
    what: 'Type what the character should do — “waves excitedly, then spins and bows” — and get a full animation clip. Trained on 700 hours of studio motion capture.',
    how: 'Runs locally. Its text encoder runs on the processor (not the graphics card), so it needs under 3 GB of graphics memory.',
  },
  ardy: {
    icon: '⚡', name: 'ARDY — real-time motion', link: 'https://research.nvidia.com/labs/sil/projects/ardy/',
    what: 'Generates motion live (~33 ms) from a text prompt plus a path or key poses — for characters that walk where you point or react on the fly.',
    how: 'Runs locally on NVIDIA cards. Small model; fits 8 GB alongside the studio.',
  },
  bricks: {
    icon: '🧱', name: 'MotionBricks — motion building blocks', link: 'https://nvlabs.github.io/motionbricks/',
    what: 'A real-time motion engine: give it a start and an end pose and it invents natural motion in between — perfect for joining two animations smoothly.',
    how: 'Runs locally on NVIDIA cards; very fast. Fits 8 GB.',
  },
}

export class AnimationStudio {
  readonly el = document.createElement('section')
  private tab: Tab = 'webcam'
  private recTimer = 0
  private poll = 0

  constructor(private layer: HTMLElement, private host: StudioHost) {
    this.el.className = 'designer animstudio'
    this.el.addEventListener('keydown', e => e.stopPropagation())
  }

  open(tab?: Tab) {
    if (tab) this.tab = tab
    this.el.innerHTML = `
      <header class="chat-head"><b>🕺 Animation Studio</b><span class="chat-state">capture or generate new animations — they land in your library</span><button class="icon close">×</button></header>
      <div class="st"><nav class="st-nav">
        <small>CAPTURE</small>
        <button data-t="webcam">🎥 Webcam mocap</button><button data-t="rgb">📼 RGB MoCap</button>
        <small>AI MOTION</small>
        <button data-t="kimodo">✍️ Kimodo</button><button data-t="ardy">⚡ ARDY</button><button data-t="bricks">🧱 MotionBricks</button>
        <small>LIBRARY</small>
        <button data-t="takes">📁 Takes</button></nav>
        <div class="st-body"></div></div>`
    if (!this.el.isConnected) this.layer.append(this.el)
    this.el.style.zIndex = '70'
    this.el.querySelector<HTMLElement>('.close')!.onclick = () => { clearInterval(this.poll); this.el.remove() }
    this.el.querySelectorAll<HTMLElement>('.st-nav button').forEach((b) => { b.onclick = () => { this.tab = b.dataset.t as Tab; this.render() } })
    const head = this.el.querySelector<HTMLElement>('.chat-head')!
    head.addEventListener('pointerdown', (e) => {
      if ((e.target as HTMLElement).closest('button')) return
      const sx = e.clientX - this.el.offsetLeft, sy = e.clientY - this.el.offsetTop
      const move = (ev: PointerEvent) => { this.el.style.left = `${ev.clientX - sx}px`; this.el.style.top = `${ev.clientY - sy}px` }
      const up = () => { window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up) }
      window.addEventListener('pointermove', move); window.addEventListener('pointerup', up)
    })
    this.render()
  }

  private captureOptions(o: MocapOptions, video = false) {
    return `<div class="checks two">
      <label class="check"><input data-k="face" type="checkbox" ${o.face ? 'checked' : ''} /> Face & head</label>
      <label class="check"><input data-k="body" type="checkbox" ${o.body ? 'checked' : ''} /> Upper body & arms</label>
      <label class="check"><input data-k="hands" type="checkbox" ${o.hands ? 'checked' : ''} /> Hands & fingers</label>
      <label class="check"><input data-k="legs" type="checkbox" ${o.legs ? 'checked' : ''} /> Legs (whole body in view)</label>
      <label class="check"><input data-k="mirror" type="checkbox" ${o.mirror ? 'checked' : ''} /> Mirror${video ? '' : ' me'}</label>
    </div>`
  }

  private bindOptions(body: HTMLElement, o: MocapOptions) {
    body.querySelectorAll<HTMLInputElement>('.checks input').forEach((cb) => { cb.onchange = () => { (o as any)[cb.dataset.k!] = cb.checked; this.host.saveOptions() } })
  }

  private render() {
    clearInterval(this.recTimer); clearInterval(this.poll)
    this.el.querySelectorAll<HTMLElement>('.st-nav button').forEach(b => b.classList.toggle('on', b.dataset.t === this.tab))
    const body = this.el.querySelector<HTMLElement>('.st-body')!
    const q = <T extends HTMLElement = HTMLElement>(s: string) => body.querySelector(s) as T
    const o = this.host.options()
    const mc = this.host.mocap
    const who = this.host.active()

    if (this.tab === 'webcam') {
      body.innerHTML = `<h2>🎥 Webcam motion capture</h2>
        <p>Move and <b>${esc(who?.cfg.name ?? 'the selected character')}</b> moves with you. Press <b>⏺ Record</b> to keep a take as a new animation.</p>
        <div class="as-cam"><div class="as-video"><span class="hint">Camera is off</span></div>
          <div class="as-side">${this.captureOptions(o)}
            <label class="slider">Smoothing <input class="f-smooth" type="range" min="0" max="0.9" step="0.05" value="${o.smooth}" /><output>${o.smooth}</output></label>
            <label>Camera <select class="f-cam"><option value="">Default camera</option></select></label>
          </div></div>
        <div class="row gap"><button class="primary as-live"></button><button class="as-rec" disabled>⏺ Record</button>
          <input class="as-name" type="text" placeholder="take name (optional)" /><span class="as-status hint"></span></div>`
      this.bindOptions(body, o)
      const sm = q<HTMLInputElement>('.f-smooth')
      sm.oninput = () => { o.smooth = Number(sm.value); (sm.nextElementSibling as HTMLElement).textContent = sm.value; if (mc.who) mc.who.mocapSmooth = o.smooth; this.host.saveOptions() }
      const cam = q<HTMLSelectElement>('.f-cam')
      mc.cameras().then((list) => { for (const d of list) cam.add(new Option(d.label || `Camera ${cam.length}`, d.deviceId)); cam.value = o.camera ?? '' })
      cam.onchange = () => { o.camera = cam.value || undefined; this.host.saveOptions() }
      const live = q('.as-live'), rec = q<HTMLButtonElement>('.as-rec'), status = q('.as-status')
      const paint = () => {
        live.textContent = mc.active ? '■ Stop camera' : `🎥 Start on ${who?.cfg.name ?? 'character'}`
        rec.disabled = !mc.active
        rec.textContent = mc.who?.recording ? '■ Stop & save take' : '⏺ Record'
        rec.classList.toggle('rec-on', Boolean(mc.who?.recording))
        const box = q('.as-video')
        if (mc.active && !box.contains(mc.videoEl)) { box.replaceChildren(mc.videoEl); mc.videoEl.className = 'as-vid'; mc.videoEl.style.transform = o.mirror ? 'scaleX(-1)' : '' }
        if (!mc.active) box.innerHTML = '<span class="hint">Camera is off</span>'
      }
      paint()
      live.onclick = async () => {
        if (mc.active) { if (mc.who?.recording) await this.saveTake(mc.who, q<HTMLInputElement>('.as-name').value); mc.stop(); paint(); return }
        if (!who) return this.host.note('Add or select a character first', 'err')
        who.mocapSmooth = o.smooth
        mc.opts = o; mc.embedded = true
        status.textContent = 'Starting camera & trackers…'
        await mc.start(who)
        status.textContent = mc.active ? 'Live' : ''
        paint()
      }
      rec.onclick = async () => {
        const ch = mc.who
        if (!ch) return
        if (ch.recording) { await this.saveTake(ch, q<HTMLInputElement>('.as-name').value); paint(); return }
        ch.startRecording(30)
        const t0 = Date.now()
        this.recTimer = window.setInterval(() => { status.textContent = `● recording ${((Date.now() - t0) / 1000).toFixed(1)}s` }, 200)
        paint()
      }
    }

    if (this.tab === 'rgb') {
      body.innerHTML = `<h2>📼 RGB MoCap — pro motion capture from video <small class="hint">optional add-on</small></h2>
        <p>Turn any video (phone clip, dance, reference footage) into studio-quality animation with <b>RGB MoCap</b> by toyxyz — GVHMR, ExMR, FlowHMR and more, running on your own graphics card. Results come back into your library and play on any character.</p>
        <div class="ai-card rgb-install"><b>1 · App</b> <span class="hint">(optional add-on)</span> <span class="rgb-inst">checking…</span><div class="as-prog rgb-bar" hidden><div><span></span></div></div>
          <div class="rgb-terms" hidden>
            <p><b>RGB MoCap</b> by toyxyz is a separate free app. Installing downloads about <b>32 GB</b> of runtimes (plus a few GB of models) and can take an hour or more.</p>
            <ul class="hint">
              <li>App code: MIT licence — <a href="https://github.com/toyxyz/toyxyz_RGBMocap" target="_blank" rel="noopener">github.com/toyxyz/toyxyz_RGBMocap</a></li>
              <li>Most model weights (GVHMR, ExMR, PromptHMR, MAMMA) and the SMPL-X body model are licensed for <b>research / non-commercial use only</b> by their authors.</li>
              <li>You are responsible for following those terms — <a href="https://github.com/toyxyz/toyxyz_RGBMocap/blob/main/THIRD_PARTY_NOTICES.md" target="_blank" rel="noopener">read the full notices</a>.</li>
              <li>Needs an NVIDIA graphics card. On 8 GB cards use the GVHMR pipeline.</li>
            </ul>
            <label class="check"><input class="rgb-agree" type="checkbox" /> I've read the terms and want to install RGB MoCap</label>
            <button class="primary rgb-install-btn" disabled>⬇ Install RGB MoCap</button>
          </div></div>
        <div class="ai-card"><b>2 · Models for 8 GB cards (GVHMR)</b>
          <div class="rgb-models"></div>
          <div class="row gap"><button class="rgb-dl">⬇ Download GVHMR models</button><span class="rgb-dl-state hint"></span></div>
          <small>SMPL-X (body model) is free but gated: <a href="https://smpl-x.is.tue.mpg.de/" target="_blank" rel="noopener">register & download “SMPL-X v1.1 (NPZ+PKL)”</a>, unzip, then import <code>models/smplx/SMPLX_NEUTRAL.npz</code>:
            <button class="rgb-smplx">Import SMPLX_NEUTRAL.npz…</button><input class="rgb-smplx-in" type="file" accept=".npz" hidden /></small>
        </div>
        <div class="ai-card"><b>3 · Capture a video</b>
          <div class="row gap"><button class="primary rgb-send">🎬 Choose video → open in RGB MoCap</button><input class="rgb-video" type="file" accept="video/*" hidden /><span class="rgb-send-state hint"></span></div>
          <small>In RGB MoCap pick <b>GVHMR</b> (fits 8 GB), press Run, then <b>File › Export</b> as <b>BVH (Generic)</b> or <b>FBX</b> into:
            <code class="rgb-dir"></code> <button class="icon rgb-copy" title="Copy folder path">📋</button></small>
        </div>
        <div class="ai-card"><b>4 · Results</b> <label class="check" style="display:inline-flex"><input class="rgb-auto" type="checkbox" checked /> import new exports automatically</label>
          <ul class="as-takes rgb-exports"></ul></div>
        <p class="hint">Licences: RGB MoCap's code is MIT, but most model weights (GVHMR, ExMR, PromptHMR, MAMMA, SMPL-X) are for research / non-commercial use. Check the terms before using results commercially.</p>`
      let busy = false
      const seen = new Set<string>()
      const paint = async () => {
        const st = await fetch('/api/rgbmocap').then(r => r.json()).catch(() => null)
        if (!st || !body.isConnected) return
        // 1 · install
        const inst = q('.rgb-inst'), bar = q('.rgb-bar')
        const installing = st.job?.kind === 'install' && !st.job.done
        q('.rgb-terms').hidden = st.installed || installing
        if (!st.installed && !installing) { inst.textContent = st.job?.kind === 'install' && st.job.error ? `✗ ${st.job.error}` : 'not installed'; bar.hidden = true }
        else if (st.install?.type === 'progress' && st.install.total) {
          const pct = Math.round(st.install.current / st.install.total * 100)
          inst.textContent = `installing… ${esc(st.install.message)} · ${(st.install.current / 1e9).toFixed(1)} / ${(st.install.total / 1e9).toFixed(1)} GB${st.install.remaining_seconds ? ` · ~${Math.ceil(st.install.remaining_seconds / 60)} min left` : ''}`
          bar.hidden = false; bar.querySelector<HTMLElement>('span')!.style.width = `${pct}%`
        }
        else if (st.install?.type === 'error') { inst.textContent = `✗ setup stopped: ${st.install.message}`; bar.hidden = true }
        else { inst.textContent = st.runtimeReady ? '✓ installed' : (st.install?.message ? `setting up… ${st.install.message}` : '✓ app found'); bar.hidden = true }
        // 2 · models
        const names: Record<string, string> = { hmr2: 'Image features (HMR2)', vitpose: 'Joints (ViTPose)', gvhmr: 'Motion (GVHMR)', smplx: 'Body model (SMPL-X)' }
        q('.rgb-models').innerHTML = Object.entries(names).map(([k, n]) => `<div class="rgb-m">${st.models[k] ? '✅' : '⬜'} ${n}</div>`).join('')
        const job = st.job
        q('.rgb-dl-state').textContent = job?.kind === 'models' ? (job.done ? (job.ok ? '✓ downloaded' : `✗ ${job.error}`) : 'downloading… (a few GB)') : (st.runtimeReady ? '' : 'available once the app finishes installing')
        q<HTMLButtonElement>('.rgb-dl').disabled = !st.runtimeReady || (job?.kind === 'models' && !job.done) || (st.models.hmr2 && st.models.vitpose && st.models.gvhmr)
        q('.rgb-dir').textContent = st.exportsDir
        // 4 · results (+ auto import)
        const list = q('.rgb-exports')
        list.innerHTML = st.exports.map((e: any) => `<li data-f="${esc(e.name)}"><span>${esc(e.name)}</span>${e.imported ? '<small class="hint">in library</small>' : ''}<button class="icon">${e.imported ? '▶ Play' : '⬇ Import & play'}</button></li>`).join('') || '<p class="hint">No exports yet.</p>'
        list.querySelectorAll<HTMLElement>('li').forEach((li) => { li.querySelector('button')!.onclick = () => this.importRgb(li.dataset.f!) })
        if (q<HTMLInputElement>('.rgb-auto').checked) {
          for (const e of st.exports) if (!e.imported && !seen.has(e.name) && Date.now() - e.mtime < 10 * 60_000) { seen.add(e.name); this.importRgb(e.name) }
        }
        for (const e of st.exports) seen.add(e.name)
      }
      paint(); this.poll = window.setInterval(() => { if (!busy) paint() }, 3000)
      q('.rgb-dl').onclick = async () => { await fetch('/api/rgbmocap/models', { method: 'POST' }); paint() }
      const agree = q<HTMLInputElement>('.rgb-agree'), instBtn = q<HTMLButtonElement>('.rgb-install-btn')
      agree.onchange = () => { instBtn.disabled = !agree.checked }
      instBtn.onclick = async () => {
        if (!agree.checked) return
        instBtn.disabled = true
        const r = await fetch('/api/rgbmocap/install', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ agree: true }) }).then(r => r.json()).catch(() => null)
        this.host.note(r?.ok ? 'Installing RGB MoCap — progress shows here' : `Couldn't start: ${r?.error ?? 'unknown error'}`, r?.ok ? 'ok' : 'err')
        paint()
      }
      const smIn = q<HTMLInputElement>('.rgb-smplx-in')
      q('.rgb-smplx').onclick = () => smIn.click()
      smIn.onchange = async () => {
        const f = smIn.files?.[0]; smIn.value = ''
        if (!f) return
        busy = true; this.host.note('Importing SMPL-X…')
        const r = await fetch('/api/rgbmocap/smplx', { method: 'POST', body: f }).then(r => r.json()).catch(() => null)
        busy = false
        this.host.note(r?.ok ? 'SMPL-X body model imported' : `Couldn't import: ${r?.error ?? 'upload failed'}`, r?.ok ? 'ok' : 'err'); paint()
      }
      const vIn = q<HTMLInputElement>('.rgb-video')
      q('.rgb-send').onclick = () => vIn.click()
      vIn.onchange = async () => {
        const f = vIn.files?.[0]; vIn.value = ''
        if (!f) return
        busy = true; q('.rgb-send-state').textContent = `sending ${f.name}…`
        const r = await fetch(`/api/rgbmocap/open?name=${encodeURIComponent(f.name)}`, { method: 'POST', body: f }).then(r => r.json()).catch(() => null)
        busy = false
        q('.rgb-send-state').textContent = r?.ok ? '✓ opening RGB MoCap with your video — run it there, then export' : `✗ ${r?.error ?? 'couldn’t open it'}`
      }
      q('.rgb-copy').onclick = () => navigator.clipboard.writeText(q('.rgb-dir').textContent ?? '').then(() => this.host.note('Folder path copied', 'ok')).catch(() => {})
    }

    if (this.tab === 'kimodo' || this.tab === 'ardy' || this.tab === 'bricks') {
      const m = AI_MODELS[this.tab]
      const key = this.tab === 'bricks' ? 'motionbricks' : this.tab
      const text = this.tab !== 'bricks'
      body.innerHTML = `<h2>${m.icon} ${esc(m.name)}</h2>
        <p>${esc(m.what)}</p>
        <div class="ai-card"><b>Status:</b> <span class="ai-state">checking…</span>
          <small>${esc(m.how)} <a href="${m.link}" target="_blank" rel="noopener">About the model ↗</a></small></div>
        ${text ? `<label>Describe the motion <textarea class="ai-prompt" rows="3" placeholder="e.g. A person waves both arms excitedly, then does a little spin and bows."></textarea></label>
        <div class="ai-examples"></div>` : `<p class="hint">Pick the clip to start from and the clip to end on (from your library). MotionBricks invents natural motion in between.</p>
        <div class="row gap"><select class="ai-from"></select><span>→</span><select class="ai-to"></select></div>`}
        <div class="row gap"><label class="slider" style="flex:1">Length <input class="ai-len" type="range" min="2" max="12" step="0.5" value="5" /><output>5s</output></label>
          <label class="slider" style="width:130px">Seed <input class="ai-seed" type="number" min="0" value="0" style="width:60px" /></label>
          <button class="primary ai-go">✨ Generate</button></div>
        <div class="as-prog ai-prog" hidden><div><span></span></div><small class="hint"></small></div>
        <p class="hint">Runs on your graphics card (8 GB is enough). While it works the voice engine may pause for a moment, then comes back. Results go to your library (category <i>ai</i>).</p>`
      const len = q<HTMLInputElement>('.ai-len')
      len.oninput = () => { (len.nextElementSibling as HTMLElement).textContent = `${len.value}s` }
      if (text) {
        const ex = ['A person waves hello excitedly with both hands.', 'A person does a happy little dance, swaying side to side.', 'A person bows politely, then stands up straight.', 'A person points forward and nods.', 'A person jumps up and down with joy.']
        q('.ai-examples').innerHTML = ex.map(e => `<button class="chip">${esc(e)}</button>`).join('')
        q('.ai-examples').querySelectorAll<HTMLElement>('.chip').forEach((c) => { c.onclick = () => { q<HTMLTextAreaElement>('.ai-prompt').value = c.textContent ?? '' } })
      }
      else {
        const opts = this.host.takes().concat(this.host.allAnims()).map(a => `<option value="${esc(a.id)}">${esc(a.label)}</option>`).join('')
        q<HTMLSelectElement>('.ai-from').innerHTML = opts; q<HTMLSelectElement>('.ai-to').innerHTML = opts
      }
      const state = q('.ai-state'), go = q<HTMLButtonElement>('.ai-go')
      fetch('/api/aimotion').then(r => r.json()).then((st) => {
        const info = st.models?.[key]
        const ok = info?.installed && info?.adapter
        state.textContent = ok ? (st.busy ? '● ready (another generation is running)' : '● ready') : info?.installed ? 'installed — connecting it to the studio' : 'installing…'
        state.className = `ai-state ${ok ? 'on' : ''}`
        go.disabled = !ok
      }).catch(() => {})
      go.onclick = async () => {
        const prompt = text ? q<HTMLTextAreaElement>('.ai-prompt').value.trim() : ''
        if (text && !prompt) return this.host.note('Describe the motion first', 'err')
        go.disabled = true
        const prog = q('.ai-prog'); prog.hidden = false
        const bar = prog.querySelector<HTMLElement>('div span')!, msg = prog.querySelector<HTMLElement>('small')!
        const r = await fetch('/api/aimotion/generate', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ model: key, prompt, duration: Number(len.value), seed: Number(q<HTMLInputElement>('.ai-seed').value) || 0, from: text ? undefined : q<HTMLSelectElement>('.ai-from').value, to: text ? undefined : q<HTMLSelectElement>('.ai-to').value }) }).then(r => r.json()).catch(() => null)
        if (!r?.ok) { msg.textContent = `✗ ${r?.error ?? 'could not start'}`; go.disabled = false; return }
        const t0 = Date.now()
        const tick = async () => {
          const j = await fetch(`/api/aimotion/job/${r.id}`).then(r => r.json()).catch(() => null)
          if (!j) return
          bar.style.width = `${j.pct}%`
          msg.textContent = `${j.msg} · ${Math.round((Date.now() - t0) / 1000)}s`
          if (j.status === 'running') { this.poll = window.setTimeout(tick, 1000) as unknown as number; return }
          go.disabled = false
          if (j.status === 'done') { await this.host.refresh(); this.host.play(j.result); msg.textContent = `✓ Done in ${Math.round((Date.now() - t0) / 1000)}s — playing it on ${this.host.active()?.cfg.name ?? 'the character'}` }
          else msg.textContent = `✗ ${j.error}`
        }
        tick()
      }
    }

    if (this.tab === 'takes') {
      const takes = this.host.takes()
      body.innerHTML = `<h2>📁 Takes</h2>
        <p>Everything captured or generated here. They're also in the <b>Animations</b> list (category <i>recorded</i>), in the Cue Designer, and in every character's library.</p>
        <ul class="as-takes">${takes.map(t => `<li data-id="${esc(t.id)}"><span>${esc(t.label)}</span><button class="icon">▶ Play</button></li>`).join('') || '<p class="hint">No takes yet — record one with the webcam or a video.</p>'}</ul>`
      body.querySelectorAll<HTMLElement>('.as-takes li').forEach((li) => { li.querySelector('button')!.onclick = () => this.host.play(li.dataset.id!) })
    }
  }

  /** Bring an RGB MoCap export into the library and play it. */
  private async importRgb(file: string) {
    const r = await fetch(`/api/rgbmocap/import?file=${encodeURIComponent(file)}`, { method: 'POST' }).then(r => r.json()).catch(() => null)
    if (!r?.ok) return this.host.note(`Couldn't import ${file}`, 'err')
    await this.host.refresh()
    this.host.play(r.id)
    this.host.note(`RGB MoCap: “${file}” is in your library (category rgbmocap)`, 'ok')
  }

  private async saveTake(ch: Character, name: string) {
    clearInterval(this.recTimer)
    const m = ch.stopRecording(name.trim() || `${ch.cfg.name} take ${stamp()}`)
    if (!m) return this.host.note('Take was too short to keep', 'err')
    const id = await this.host.saveMotion(m)
    this.host.note(id ? `Saved take “${m.name}” (${m.duration.toFixed(1)}s) — it's in your Animations list` : 'Couldn’t save the take', id ? 'ok' : 'err')
  }


}
