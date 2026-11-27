// Cue Designer: make your own [codes]. Each code = a sound + an animation + a face.
// Left: every code (search, new). Right: edit the selected one, test it on the selected character.
import { codesFor, cueKey, cueLibrary, FACES, faceKeys, normWord, type FaceKey, onCuesChanged, setCues, VOICE_TAGS, type CueDef, type CueSound } from './cuelib'
import type { CueAnim } from './character'
import { CueTimeline, type TLBlock } from './cuetimeline'

export interface DesignerHost {
  /** Characters on stage (codes can belong to one of them). */
  characters: () => { id: string, name: string, color: string }[]
  activeId: () => string | undefined
  /** Expression names a character's model really has (falls back to the VRM standard set). */
  expressions: (characterId?: string) => string[]
  /** Where the selected character's preview clip is right now (seconds). */
  playingTime: () => number | undefined
  previewFace: (keys: FaceKey[], characterId?: string) => void
  /** Source lengths, so trimming can't go past the end. */
  animDuration: (anim: CueAnim, characterId?: string) => Promise<number>
  soundDuration: (file: string) => Promise<number>
  /** The clip the selected character is previewing right now (to assign as a cue's animation). */
  playingAnim: () => CueAnim | undefined
  /** Perform "[code]" on a character (or the selected one). */
  test: (word: string, characterId?: string) => void
  previewAnim: (anim: CueAnim) => void
  note: (text: string, kind?: '' | 'ok' | 'err') => void
}

const esc = (s: string) => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]!))

export class CueDesigner {
  readonly el: HTMLElement
  private list: HTMLElement
  private form: HTMLElement
  private search: HTMLInputElement
  private sel = ''      // cueKey of the code being edited
  private scope = ''    // character id, or '' = codes shared by everyone
  private recorder?: MediaRecorder
  private scopeSel: HTMLSelectElement

  constructor(private layer: HTMLElement, private host: DesignerHost) {
    this.el = document.createElement('section')
    this.el.className = 'designer'
    this.el.innerHTML = `
      <header class="chat-head"><b>🎭 Cue Designer</b><span class="chat-state">make your own [codes] — sound + animation + face</span>
        <button class="icon close" title="Close">×</button></header>
      <div class="dz">
        <div class="dz-left">
          <label class="dz-scope-l">Codes for <select class="dz-scope"></select></label>
          <input class="dz-search" type="search" placeholder="Search codes…" />
          <ul class="dz-list"></ul>
          <button class="primary dz-new">+ New code</button>
        </div>
        <div class="dz-form"></div>
      </div>`
    this.list = this.el.querySelector('.dz-list')!
    this.form = this.el.querySelector('.dz-form')!
    this.search = this.el.querySelector('.dz-search')!
    this.search.oninput = () => this.renderList()
    this.scopeSel = this.el.querySelector('.dz-scope')!
    this.scopeSel.onchange = () => { this.scope = this.scopeSel.value; this.sel = ''; this.renderList(); this.pickFirst(); this.renderForm() }
    this.el.querySelector<HTMLElement>('.close')!.onclick = () => this.el.remove()
    this.el.querySelector<HTMLElement>('.dz-new')!.onclick = () => this.create()
    this.el.addEventListener('keydown', e => e.stopPropagation())
    // drag by the header
    const head = this.el.querySelector<HTMLElement>('.chat-head')!
    head.addEventListener('pointerdown', (e) => {
      if ((e.target as HTMLElement).closest('button')) return
      const sx = e.clientX - this.el.offsetLeft, sy = e.clientY - this.el.offsetTop
      const move = (ev: PointerEvent) => { this.el.style.left = `${Math.max(0, ev.clientX - sx)}px`; this.el.style.top = `${Math.max(0, ev.clientY - sy)}px` }
      const up = () => { window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up) }
      window.addEventListener('pointermove', move); window.addEventListener('pointerup', up)
    })
    onCuesChanged(() => { if (this.el.isConnected) this.renderList() })
  }

  open() {
    if (!this.el.isConnected) this.layer.append(this.el)
    this.el.style.zIndex = '60'
    // pick the character you're working on
    const chars = this.host.characters()
    this.scopeSel.innerHTML = chars.map(c => `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join('') + '<option value="">Everyone (shared codes)</option>'
    if (!chars.some(c => c.id === this.scope) && this.scope !== '') this.scope = this.host.activeId() ?? ''
    if (this.scope === '' && this.sel === '') this.scope = this.host.activeId() ?? ''
    this.scopeSel.value = this.scope
    this.renderList()
    if (!this.visible().some(c => cueKey(c) === this.sel)) this.pickFirst()
    this.renderForm()
  }

  /** Open straight on one code (from the Cue Bank). */
  openAt(c: CueDef) {
    this.scope = c.owner ?? (this.host.activeId() ?? '')
    this.sel = cueKey(c)
    this.open()
    this.sel = cueKey(c); this.renderList(); this.renderForm()
  }

  private nameOf(id?: string) { return id ? this.host.characters().find(c => c.id === id)?.name ?? 'a removed character' : 'everyone' }
  /** Codes shown for the current scope: the character's own + shared ones (or only shared). */
  private visible() { return this.scope ? codesFor(cueLibrary(), this.scope) : cueLibrary().filter(c => !c.owner) }
  private pickFirst() { const f = this.visible()[0]; this.sel = f ? cueKey(f) : '' }
  private get cur() { return cueLibrary().find(c => cueKey(c) === this.sel) }

  private update(fn: (c: CueDef) => void, rerender = false) {
    const lib = cueLibrary().map(c => (cueKey(c) === this.sel ? structuredClone(c) : c))
    const c = lib.find(x => cueKey(x) === this.sel)
    if (!c) return
    fn(c)
    this.sel = cueKey(c)
    setCues(lib)
    if (rerender) this.renderForm()
  }

  private create() {
    const owner = this.scope || undefined
    let n = 1
    while (cueLibrary().some(c => c.owner === owner && c.word === `new${n}`)) n++
    const def: CueDef = { word: `new${n}`, owner, sound: { kind: 'none' } }
    setCues([...cueLibrary(), def])
    this.sel = cueKey(def)
    this.renderList(); this.renderForm()
    this.form.querySelector<HTMLInputElement>('.dz-word')?.select()
  }

  /** Copy a shared code so this character gets its own version (e.g. her own laugh clip). */
  private personalize(c: CueDef) {
    if (!this.scope) return
    const mine: CueDef = { ...structuredClone(c), owner: this.scope }
    setCues([...cueLibrary(), mine])
    this.sel = cueKey(mine)
    this.renderList(); this.renderForm()
    this.host.note(`[${c.word}] is now ${this.nameOf(this.scope)}'s own — other characters keep the shared one`, 'ok')
  }

  private summary(c: CueDef) {
    const s = c.sound
    const snd = s.kind === 'voice' ? `🔊 ${s.tag}` : s.kind === 'say' ? `💬 “${s.text}”` : s.kind === 'clip' ? `🎵 ${s.file}` : ''
    const fk = faceKeys(c)
    return [snd, c.anim ? `🕺 ${c.anim.label}` : '', fk.length ? `🙂 ${fk.map(k => k.name).join(' + ')}` : '', c.triggers?.length ? `💬 “${c.triggers.join('”, “')}”` : ''].filter(Boolean).join(' · ')
  }

  private renderList() {
    const q = this.search.value.trim().toLowerCase()
    const items = this.visible().filter(c => !q || c.word.includes(q) || this.summary(c).toLowerCase().includes(q))
    this.list.innerHTML = items.map(c => `<li data-k="${esc(cueKey(c))}" class="${cueKey(c) === this.sel ? 'on' : ''}"><b>[${esc(c.word)}]${this.scope && !c.owner ? '<em class="badge">everyone</em>' : this.scope ? '<em class="badge mine">own</em>' : ''}</b><span>${esc(this.summary(c)) || '<i>empty</i>'}</span></li>`).join('')
    this.list.querySelectorAll<HTMLElement>('li').forEach((li) => { li.onclick = () => { this.sel = li.dataset.k!; this.renderList(); this.renderForm() } })
  }

  private renderForm() {
    const c = this.cur
    if (!c) { this.form.innerHTML = '<p class="hint">Pick a code on the left, or make a new one.</p>'; return }
    const s = c.sound
    this.form.innerHTML = `
      <label class="dz-row">Code <span class="row gap"><span class="br">[</span><input class="dz-word" type="text" value="${esc(c.word)}" /><span class="br">]</span>
        <button class="primary dz-test" title="Perform it on the selected character">▶ Test</button></span></label>
      <div class="dz-owner ${c.owner ? 'mine' : ''}">${c.owner
        ? `Only <b>${esc(this.nameOf(c.owner))}</b> uses this code. Other characters use their own [${esc(c.word)}] or the shared one.`
        : `Shared by <b>every character</b> that doesn't have its own [${esc(c.word)}].${this.scope ? ` <button class="dz-own">Make a ${esc(this.nameOf(this.scope))}-only version</button>` : ''}`}</div>
      <p class="hint">Type <b>[${esc(c.word)}]</b> in ${c.owner ? `${esc(this.nameOf(c.owner))}'s` : 'any'} chat or script. Longer cues that contain it also match ([${esc(c.word)}s], [${esc(c.word)} softly]).</p>

      <label class="dz-row">Also fires on these words <span class="hint" style="margin:0">(no brackets — the word is still spoken)</span>
        <input class="dz-triggers" type="text" value="${esc((c.triggers ?? []).join(', '))}" placeholder="e.g. hello, hi there, welcome back" /></label>

      <fieldset class="dz-seq"><legend>🎬 Sequencer</legend><div class="dz-tl"></div></fieldset>

      <fieldset><legend>🔊 Sound</legend>
        <div class="seg dz-kind">
          <button data-k="none">None</button><button data-k="voice">Voice sound</button><button data-k="say">Say words</button><button data-k="clip">Audio clip</button>
        </div>
        <div class="dz-sub" data-for="voice">
          <label>Voice tag <select class="dz-tag">${VOICE_TAGS.map(t => `<option ${s.kind === 'voice' && s.tag === t ? 'selected' : ''}>${t}</option>`).join('')}</select></label>
          <p class="hint">Chatterbox makes this sound in the character's own voice.</p>
          <label>If the voice can't (Qwen), say <input class="dz-fallback" type="text" value="${esc(s.kind === 'voice' ? s.fallback : '')}" placeholder="e.g. Ha ha ha!" /></label>
        </div>
        <div class="dz-sub" data-for="say"><label>Words to say <input class="dz-say" type="text" value="${esc(s.kind === 'say' ? s.text : '')}" placeholder="e.g. Ooh la la!" /></label></div>
        <div class="dz-sub" data-for="clip">
          <div class="row gap"><span class="dz-file">${s.kind === 'clip' ? `🎵 ${esc(s.file)}` : 'No clip yet'}</span></div>
          <div class="row gap"><button class="dz-upload">Upload audio…</button><button class="dz-rec">● Record</button><button class="dz-play" ${s.kind === 'clip' ? '' : 'disabled'}>▶</button></div>
          <input class="dz-audio" type="file" hidden />
          <p class="hint">WAV, MP3, OGG, M4A or a mic recording. Plays at the cue's spot in the line.</p>
        </div>
      </fieldset>

      <fieldset><legend>🕺 Body animation</legend>
        <div class="row gap"><span class="dz-anim">${c.anim ? esc(c.anim.label) : 'None'}</span>
          <button class="dz-anim-play" ${c.anim ? '' : 'disabled'} title="Preview">▶</button><button class="dz-anim-clear" ${c.anim ? '' : 'disabled'} title="Remove">×</button></div>
        <button class="dz-anim-use">Use the clip that's playing now</button>
        <div class="row gap"><label class="slider" style="flex:1">Start from <input class="dz-from" type="number" min="0" step="0.05" value="${(c.anim?.from ?? 0).toFixed(2)}" ${c.anim ? '' : 'disabled'} /><output>s</output></label>
          <button class="dz-from-now" ${c.anim ? '' : 'disabled'} title="Use where the preview is paused/playing now">Use current time</button></div>
        <label class="check"><input class="dz-upper" type="checkbox" ${c.anim?.upperOnly ? 'checked' : ''} ${c.anim ? '' : 'disabled'} /> Upper body only (legs keep the base pose)</label>
        <p class="hint">Pick any animation in the library on the left, then press “Use the clip that's playing now”. Scrub to a moment and press “Use current time” to start there.</p>
      </fieldset>

      <fieldset><legend>🙂 Face animation</legend>
        <div class="fk-bar"></div>
        <div class="fk-head"><span>Expression</span><span>Start</span><span>Length</span><span>Strength</span><span></span></div>
        <div class="fk-rows"></div>
        <div class="row gap"><button class="dz-fk-add">+ Add face key</button><button class="dz-fk-play">▶ Preview face</button></div>
        <p class="hint">Layer expressions over time — e.g. happy for 3s, a wink (blinkLeft) at 0.5s, surprised at 2s. Mouth shapes (aa, oh…) mix with lip sync.</p>
      </fieldset>
      <button class="ghost danger dz-del">Delete [${esc(c.word)}]</button>`

    const q = <T extends HTMLElement = HTMLElement>(sel: string) => this.form.querySelector(sel) as T
    // kind tabs
    const showKind = (k: CueSound['kind']) => {
      this.form.querySelectorAll<HTMLElement>('.dz-kind button').forEach(b => b.classList.toggle('on', b.dataset.k === k))
      this.form.querySelectorAll<HTMLElement>('.dz-sub').forEach(d => { d.hidden = d.dataset.for !== k })
    }
    showKind(s.kind)
    this.form.querySelectorAll<HTMLElement>('.dz-kind button').forEach((b) => {
      b.onclick = () => {
        const k = b.dataset.k as CueSound['kind']
        this.update((d) => {
          if (k === d.sound.kind) return
          d.sound = k === 'voice' ? { kind: 'voice', tag: '[laugh]', fallback: '' } : k === 'say' ? { kind: 'say', text: '' } : k === 'clip' ? { kind: 'clip', file: '' } : { kind: 'none' }
        }, true)
      }
    })
    q<HTMLInputElement>('.dz-word').onchange = (e) => {
      const w = normWord((e.target as HTMLInputElement).value)
      if (!w) return this.renderForm()
      if (w !== c.word && cueLibrary().some(x => x.owner === c.owner && x.word === w)) { this.host.note(`[${w}] already exists for ${this.nameOf(c.owner)}`, 'err'); return this.renderForm() }
      this.update(d => { d.word = w }); this.renderList(); this.renderForm()
    }
    q<HTMLInputElement>('.dz-triggers').onchange = (e) => {
      const list = (e.target as HTMLInputElement).value.split(',').map(w => w.trim()).filter(Boolean)
      this.update((d) => { if (list.length) d.triggers = list; else delete d.triggers }, false)
      this.renderList()
    }
    q('.dz-test').onclick = () => this.host.test(c.word, c.owner ?? (this.scope || undefined))
    this.form.querySelector<HTMLElement>('.dz-own')?.addEventListener('click', () => this.personalize(c))
    q<HTMLSelectElement>('.dz-tag').onchange = e => this.update((d) => { if (d.sound.kind === 'voice') d.sound.tag = (e.target as HTMLSelectElement).value })
    q<HTMLInputElement>('.dz-fallback').onchange = e => this.update((d) => { if (d.sound.kind === 'voice') d.sound.fallback = (e.target as HTMLInputElement).value.trim() })
    q<HTMLInputElement>('.dz-say').onchange = e => this.update((d) => { if (d.sound.kind === 'say') d.sound.text = (e.target as HTMLInputElement).value.trim() })

    // audio clip: upload / record / play
    const fileIn = q<HTMLInputElement>('.dz-audio')
    q('.dz-upload').onclick = () => fileIn.click()
    fileIn.onchange = () => { const f = fileIn.files?.[0]; fileIn.value = ''; if (f) this.saveClip(f, `${this.nameOf(c.owner)}-${f.name}`) }
    q('.dz-rec').onclick = () => this.toggleRecord(q('.dz-rec'))
    q('.dz-play').onclick = () => { if (s.kind === 'clip' && s.file) new Audio(`/api/sound/${encodeURIComponent(s.file)}`).play() }

    // body animation
    q('.dz-anim-use').onclick = () => {
      const a = this.host.playingAnim()
      if (!a) return this.host.note('Play an animation from the library first, then press this', 'err')
      this.update(d => { d.anim = { ...a, upperOnly: d.anim?.upperOnly, from: 0 } }, true)
      this.host.note(`[${c.word}] body → ${a.label}`, 'ok')
    }
    q('.dz-anim-play').onclick = () => c.anim && this.host.previewAnim(c.anim)
    q('.dz-anim-clear').onclick = () => this.update((d) => { delete d.anim }, true)
    q<HTMLInputElement>('.dz-upper').onchange = e => this.update((d) => { if (d.anim) d.anim.upperOnly = (e.target as HTMLInputElement).checked || undefined })
    q<HTMLInputElement>('.dz-from').onchange = e => this.update((d) => { if (d.anim) d.anim.from = Math.max(0, Number((e.target as HTMLInputElement).value) || 0) })
    q('.dz-from-now').onclick = () => {
      const t = this.host.playingTime()
      if (t == null) return this.host.note('Play / scrub the clip first', 'err')
      this.update((d) => { if (d.anim) d.anim.from = Math.round(t * 100) / 100 }, true)
    }

    // face animation (keys)
    const names = [...new Set([...this.host.expressions(c.owner ?? (this.scope || undefined)), ...FACES])].filter(n => n !== 'neutral')
    const rows = q('.fk-rows')
    const keys = (): FaceKey[] => faceKeys(this.cur)
    const setKeys = (ks: FaceKey[]) => { this.update((d) => { d.faceAnim = ks; delete d.face }); drawKeys() }
    const drawKeys = () => {
      const ks = keys()
      rows.innerHTML = ks.map((k, i) => `<div class="fk-row" data-i="${i}">
        <select class="fk-name">${names.map(n => `<option ${n === k.name ? 'selected' : ''}>${esc(n)}</option>`).join('')}</select>
        <input class="fk-start" type="number" min="0" step="0.1" value="${k.start}" />
        <input class="fk-dur" type="number" min="0.1" step="0.1" value="${k.dur}" />
        <input class="fk-w" type="range" min="0.1" max="1" step="0.05" value="${k.weight}" />
        <button class="icon fk-x" title="Remove">×</button></div>`).join('') || '<p class="hint">No face keys — add one.</p>'
      // little timeline of the keys
      const end = Math.max(1, ...ks.map(k => k.start + k.dur))
      q('.fk-bar').innerHTML = ks.map(k => `<span style="left:${k.start / end * 100}%;width:${Math.max(1.5, k.dur / end * 100)}%;opacity:${0.35 + k.weight * 0.65}" title="${esc(k.name)} ${k.start}s–${(k.start + k.dur).toFixed(1)}s">${esc(k.name)}</span>`).join('') + `<em>${end.toFixed(1)}s</em>`
      rows.querySelectorAll<HTMLElement>('.fk-row').forEach((row) => {
        const i = Number(row.dataset.i)
        const edit = (fn: (k: FaceKey) => void) => { const ks2 = keys().map(k => ({ ...k })); fn(ks2[i]); setKeys(ks2) }
        row.querySelector<HTMLSelectElement>('.fk-name')!.onchange = e => edit(k => { k.name = (e.target as HTMLSelectElement).value })
        row.querySelector<HTMLInputElement>('.fk-start')!.onchange = e => edit(k => { k.start = Math.max(0, Number((e.target as HTMLInputElement).value) || 0) })
        row.querySelector<HTMLInputElement>('.fk-dur')!.onchange = e => edit(k => { k.dur = Math.max(0.1, Number((e.target as HTMLInputElement).value) || 0.1) })
        row.querySelector<HTMLInputElement>('.fk-w')!.onchange = e => edit(k => { k.weight = Number((e.target as HTMLInputElement).value) })
        row.querySelector<HTMLElement>('.fk-x')!.onclick = () => setKeys(keys().filter((_, j) => j !== i))
      })
    }
    drawKeys()
    q('.dz-fk-add').onclick = () => {
      const ks = keys()
      const last = ks[ks.length - 1]
      setKeys([...ks, { name: last ? 'blinkLeft' : 'happy', start: last ? +(last.start + 0.5).toFixed(1) : 0, dur: last ? 0.4 : 2.5, weight: 1 }])
    }
    q('.dz-fk-play').onclick = () => this.host.previewFace(keys(), c.owner ?? (this.scope || undefined))

    this.buildTimeline(c, q('.dz-tl'))

    q('.dz-del').onclick = () => {
      if (!confirm(`Delete [${c.word}]?`)) return
      setCues(cueLibrary().filter(x => cueKey(x) !== cueKey(c)))
      this.pickFirst()
      this.renderList(); this.renderForm()
    }
  }

  /** The cue's own sequencer: audio clip, body animation and face keys as draggable blocks. */
  private async buildTimeline(c: CueDef, host: HTMLElement) {
    const who = c.owner ?? (this.scope || undefined)
    const tl = new CueTimeline(host, b => this.applyBlock(b), () => this.host.test(c.word, who), b => this.removeBlock(b))
    const blocks: TLBlock[] = []
    const s = c.sound
    if (s.kind === 'voice' || s.kind === 'say') blocks.push({ id: 'voice', lane: 'audio', row: 0, start: 0, dur: 1.2, label: s.kind === 'voice' ? `voice ${s.tag}` : `says “${s.text}”`, locked: true })
    if (s.kind === 'clip' && s.file) blocks.push({ id: 'audio', lane: 'audio', row: 0, start: s.start ?? 0, dur: s.dur ?? 1, trimIn: s.trimIn ?? 0, label: `🎵 ${s.file}` })
    if (c.anim) blocks.push({ id: 'body', lane: 'body', row: 0, start: c.anim.start ?? 0, dur: c.anim.dur ?? 2, trimIn: c.anim.from ?? 0, label: c.anim.label })
    faceKeys(c).forEach((k, i) => blocks.push({ id: `face${i}`, lane: 'face', row: i, start: k.start, dur: k.dur, label: k.name }))
    tl.set(blocks)
    // fill in real source lengths (and default lengths) once known
    const tasks: Promise<void>[] = []
    const audio = blocks.find(b => b.id === 'audio'), body = blocks.find(b => b.id === 'body')
    if (audio && s.kind === 'clip') tasks.push(this.host.soundDuration(s.file).then((len) => { audio.srcLen = len; if (s.dur == null) audio.dur = Math.max(0.05, len - (audio.trimIn ?? 0)) }).catch(() => {}))
    if (body && c.anim) tasks.push(this.host.animDuration(c.anim, who).then((len) => { body.srcLen = len; if (c.anim!.dur == null) body.dur = Math.max(0.05, len - (body.trimIn ?? 0)) }).catch(() => {}))
    if (tasks.length) { await Promise.all(tasks); if (host.isConnected) tl.set(blocks) }
  }

  /** Delete a block from the cue: its sound, its body animation, or one face key. */
  private removeBlock(b: TLBlock) {
    this.update((d) => {
      if (b.lane === 'audio') d.sound = { kind: 'none' }
      else if (b.id === 'body') delete d.anim
      else if (b.id.startsWith('face')) { const i = Number(b.id.slice(4)); d.faceAnim = faceKeys(d).filter((_, j) => j !== i); delete d.face }
    }, true)
    this.renderList()
  }

  private applyBlock(b: TLBlock) {
    const r2 = (n: number) => Math.round(n * 100) / 100
    this.update((d) => {
      if (b.id === 'audio' && d.sound.kind === 'clip') Object.assign(d.sound, { start: r2(b.start), trimIn: r2(b.trimIn ?? 0), dur: r2(b.dur) })
      else if (b.id === 'body' && d.anim) Object.assign(d.anim, { start: r2(b.start), from: r2(b.trimIn ?? 0), dur: r2(b.dur) })
      else if (b.id.startsWith('face')) {
        const i = Number(b.id.slice(4))
        const ks = faceKeys(d).map(k => ({ ...k }))
        if (ks[i]) { ks[i].start = r2(b.start); ks[i].dur = r2(b.dur) }
        d.faceAnim = ks; delete d.face
      }
    }, true)
  }

  private async saveClip(blob: Blob, name: string) {
    this.host.note('Saving sound…')
    const r = await fetch(`/api/sound?name=${encodeURIComponent(name)}`, { method: 'POST', body: blob }).then(r => r.json()).catch(() => null) as { ok?: boolean, name?: string, error?: string } | null
    if (!r?.ok || !r.name) return this.host.note(`Couldn't use that sound: ${r?.error || 'upload failed'}`, 'err')
    this.update((d) => { d.sound = { kind: 'clip', file: r.name! } }, true)
    this.host.note(`Sound saved for [${this.cur?.word ?? ''}]`, 'ok')
  }

  private async toggleRecord(btn: HTMLElement) {
    if (this.recorder?.state === 'recording') { this.recorder.stop(); return }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const chunks: Blob[] = []
      const rec = new MediaRecorder(stream)
      this.recorder = rec
      rec.ondataavailable = e => chunks.push(e.data)
      rec.onstop = () => {
        stream.getTracks().forEach(t => t.stop())
        btn.textContent = '● Record'; btn.classList.remove('on')
        this.saveClip(new Blob(chunks, { type: rec.mimeType || 'audio/webm' }), `${this.nameOf(this.cur?.owner)}-${this.cur?.word ?? 'cue'}-recording`)
      }
      rec.start()
      btn.textContent = '■ Stop recording'; btn.classList.add('on')
    }
    catch { this.host.note('Microphone not available (allow mic access for this window)', 'err') }
  }
}
