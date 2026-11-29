import { Euler, Quaternion, Vector3 } from 'three'
import { Stage, type Shot, type View, type StudioCamera } from './stage'
import { Character, DEFAULT_CUES, loadSoundClip, type CharacterConfig, type CueAnim } from './character'
import { ChatWindow } from './chat'
import { audio } from './voice'
import { Sequencer, VIDEO_ROW } from './sequencer'
import { ReadAlong, CAPTION_CHANNEL } from './captions'
import { codesFor, cueLibrary, faceKeys, loadCues, onCuesChanged } from './cuelib'
import { CueDesigner } from './cuedesigner'
import { CharacterCreator } from './creator'
import { DEFAULT_SETTINGS, SettingsWindow, transcribe, type StudioSettings } from './settings'
import { Mocap } from './mocap'
import { AnimationStudio } from './animstudio'
import { play as playAudio } from './voice'

interface Anim { id: string, label: string, source: string, category: string, type: 'vrma' | 'fbx' | 'motion' | 'bvh', size: number }

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T
const ui = {
  castBar: $('castBar'), addChar: $('addChar'), note: $('note'),
  search: $<HTMLInputElement>('search'), category: $<HTMLSelectElement>('category'), type: $<HTMLSelectElement>('type'),
  count: $('count'), refresh: $('refresh'), list: $<HTMLUListElement>('list'), importAnim: $('importAnim'), animFile: $<HTMLInputElement>('animFile'),
  viewport: $('viewport'), overlay: $('overlay'), drop: $('drop'), guide: $('guide'), viewLabel: $('viewLabel'),
  play: $('playBtn'), stop: $('stopBtn'), loop: $('loopBtn'), back: $('backBtn'), fwd: $('fwdBtn'),
  time: $<HTMLInputElement>('time'), clock: $('clock'), speed: $<HTMLInputElement>('speed'), speedVal: $('speedVal'), copy: $('copyBtn'), now: $('nowPlaying'),
  charColor: $<HTMLInputElement>('charColor'), charName: $<HTMLInputElement>('charName'), chat: $('chatBtn'),
  charModel: $<HTMLSelectElement>('charModel'), openModel: $('openModel'), modelFile: $<HTMLInputElement>('modelFile'),
  posX: $<HTMLInputElement>('posX'), posZ: $<HTMLInputElement>('posZ'), rotY: $<HTMLInputElement>('rotY'),
  posXv: $('posXv'), posZv: $('posZv'), rotYv: $('rotYv'), removeChar: $('removeChar'),
  scale: $<HTMLInputElement>('charScale'), scalev: $('charScalev'),
  cueList: $('cueList'), cueWord: $<HTMLInputElement>('cueWord'), cueAssign: $('cueAssign'),
  views: $('views'), ortho: $('orthoBtn'), shots: $('shots'), grid: $<HTMLInputElement>('gridChk'), guideChk: $<HTMLInputElement>('guideChk'),
  bgs: $('bgs'), bgColor: $<HTMLInputElement>('bgColor'), bgImage: $<HTMLSelectElement>('bgImage'), bgUpload: $('bgUpload'), bgFile: $<HTMLInputElement>('bgFile'),
  lock: $<HTMLInputElement>('lockChk'), upper: $<HTMLInputElement>('upperChk'), hold: $<HTMLInputElement>('holdChk'), blink: $<HTMLInputElement>('blinkChk'),
  base: $<HTMLSelectElement>('base'), baseFromFrame: $('baseFromFrame'), baseNote: $('baseNote'),
  chats: $('chats'),
}

// ---------- settings that survive a restart (never required to work) ----------
const PREFS_KEY = 'motion-studio:prefs'
// Settings are kept by the studio server (studio/prefs.json) so any browser sees the same cast and layout;
// this browser's own copy is only a fallback if the server can't be reached.
const prefs: Record<string, any> = (() => {
  try {
    const x = new XMLHttpRequest(); x.open('GET', '/api/prefs', false); x.send()
    if (x.status === 200) { const j = JSON.parse(x.responseText); if (j && Object.keys(j).length) return j }
  }
  catch {}
  try { return JSON.parse(localStorage.getItem(PREFS_KEY) || '{}') } catch { return {} }
})()
let saveTimer = 0
const savePrefs = () => {
  clearTimeout(saveTimer)
  saveTimer = window.setTimeout(() => {
    const body = JSON.stringify(prefs)
    try { localStorage.setItem(PREFS_KEY, body) } catch {}
    fetch('/api/prefs', { method: 'PUT', body }).catch(() => {})
  }, 250)
}

let noteTimer = 0
function note(text: string, kind: '' | 'ok' | 'err' = '') {
  ui.note.textContent = text; ui.note.className = `note ${kind}`
  clearTimeout(noteTimer)
  noteTimer = window.setTimeout(() => { ui.note.textContent = '' }, kind === 'err' ? 8000 : 4000)
}

// ---------- stage + cast ----------
const stage = new Stage(ui.viewport)
;(window as any).__stage = stage // for debugging from the console
const seq = new Sequencer(document.getElementById('sequencer')!)
const readAlong = new ReadAlong($('ra'))
const captionBus = new BroadcastChannel(CAPTION_CHANNEL) // the pop-out window listens here
function showCaption(ch: Character, text: string, dur: number, offset = 0) {
  const msg = { type: 'say' as const, id: ch.cfg.id, name: ch.cfg.name, color: ch.cfg.color, text, dur, at: performance.now() - offset * 1000 }
  readAlong.say(msg)
  captionBus.postMessage({ ...msg, sent: Date.now() - offset * 1000 })
}
// sequencer playback: replay each recorded item on its character, joining mid-way when seeking
seq.onPlayItem = (item, offset) => {
  if (item.track === 'video') { showVideoAt(item.t + offset, true); return }
  const ch = cast.find(c => c.cfg.id === item.who.id)
  if (!ch) return
  const d = item.data as { buf?: AudioBuffer, text?: string, clip?: boolean, anim?: CueAnim, face?: any }
  if (item.track === 'words' && d.buf && d.clip) playAudio(d.buf, offset) // cue sound clip: on top of speech
  else if (item.track === 'words' && d.buf) { ch.playVoice(d.buf, offset, typeof d.face === 'object' ? d.face : undefined); showCaption(ch, d.text ?? item.label, d.buf.duration, offset) }
  else if (item.track === 'motion' && d.anim) ch.gestureFrom(d.anim, offset).catch(() => {})
  else if (item.track === 'face' && typeof d.face === 'string') ch.setFace(d.face, Math.max(0.3, item.d - offset))
}
seq.onStopAll = () => {
  stage.videoBackground?.pause()
  for (const c of cast) c.stopAll()
  for (const [id, c] of playing) { const ch = cast.find(x => x.cfg.id === id); if (ch) setPlaying(ch, undefined); void c }
  readAlong.clear(); captionBus.postMessage({ type: 'clear' })
}
// Space follows what you clicked last: the sequencer (play/pause the take) or the rest (animation preview)
let seqFocused = false
const seqEl = document.getElementById('sequencer')!
window.addEventListener('pointerdown', (e) => {
  seqFocused = seqEl.contains(e.target as Node)
  seqEl.classList.toggle('focused', seqFocused)
  if (seqFocused) (document.activeElement as HTMLElement | null)?.blur?.() // leave the chat box so Space reaches the sequencer
}, { capture: true })
// transport-style buttons never keep keyboard focus, so Space can't "click" them a second time
document.querySelectorAll<HTMLElement>('.seq-bar button, .transport button').forEach(b => b.addEventListener('mousedown', e => e.preventDefault()))
seq.onDropAnim = async (a, t, whoId) => {
  const ch = cast.find(c => c.cfg.id === whoId) ?? active
  if (!ch) return note('Add a character first', 'err')
  try {
    const clip = await ch.clipFor(a as any, ui.lock.checked, ui.upper.checked)
    seq.insert({ id: ch.cfg.id, name: ch.cfg.name, color: ch.cfg.color }, 'motion', a.label, t, clip.duration, { anim: { id: a.id, type: a.type, label: a.label, upperOnly: ui.upper.checked || undefined } })
    note(`${a.label} added to ${ch.cfg.name} at ${t.toFixed(2)}s — drag it to move, edges/Delete to edit, ▶ to play`, 'ok')
  }
  catch (e) { note(`Couldn't add ${a.label}: ${(e as Error).message}`, 'err') }
}
// ---------- 🎬 video on the sequencer: camera moves (or any video) behind the characters, frame by frame ----------
const seqVideos = new Map<string, { el: HTMLVideoElement, fps: number }>()   // by url
async function measureFps(el: HTMLVideoElement): Promise<number> {
  // the browser doesn't say a video's frame rate: play a few frames muted and time them (requestVideoFrameCallback)
  const rvfc = (el as any).requestVideoFrameCallback?.bind(el)
  if (!rvfc) return 24
  const times: number[] = []
  await new Promise<void>((done) => {
    const quit = window.setTimeout(done, 1500)
    const each = (_: number, m: { mediaTime: number }) => { times.push(m.mediaTime); if (times.length >= 8) { clearTimeout(quit); done() } else rvfc(each) }
    rvfc(each); el.play().catch(() => { clearTimeout(quit); done() })
  })
  el.pause(); el.currentTime = 0
  const gaps = times.slice(1).map((t, i) => t - times[i]).filter(g => g > 0.004).sort((a, b) => a - b)
  const g = gaps[0]   // presentation times are whole frames apart; a dropped frame only makes a gap longer
  const fps = g ? 1 / g : 24
  return [12, 15, 16, 23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60].reduce((b, f) => Math.abs(f - fps) < Math.abs(b - fps) ? f : b, 24)
}
async function loadSeqVideo(url: string, fpsKnown?: number) {
  const had = seqVideos.get(url); if (had) return had
  const el = document.createElement('video')
  el.muted = true; el.playsInline = true; el.preload = 'auto'; el.crossOrigin = 'anonymous'; el.src = url
  await new Promise<void>((ok, bad) => { el.onloadeddata = () => ok(); el.onerror = () => bad(new Error('the browser can\'t play that video')) })
  el.addEventListener('seeked', () => stage.videoFrameChanged())
  const v = { el, fps: fpsKnown || await measureFps(el) }
  seqVideos.set(url, v); return v
}
const videoAt = (t: number) => seq.all.filter(i => i.track === 'video' && t >= i.t - 1e-6 && t < i.t + i.d).at(-1)
seq.frameAt = (t) => { const it = videoAt(t); return it ? { fps: (it.data as { fps: number }).fps, start: it.t } : undefined }
function showVideoAt(t: number, play = false) {
  const it = videoAt(t)
  const v = it && seqVideos.get((it.data as { url: string }).url)
  if (!it || !v) { if (stage.videoBackground) { stage.videoBackground.pause(); stage.setVideoBackground(null) } return }
  if (stage.videoBackground && stage.videoBackground !== v.el) stage.videoBackground.pause()
  stage.setVideoBackground(v.el)
  const n = Math.min(Math.floor((t - it.t) * v.fps + 1e-6), Math.floor(v.el.duration * v.fps) - 1)
  v.el.currentTime = play ? Math.max(0, t - it.t) : (Math.max(0, n) + 0.5) / v.fps   // mid-frame lands exactly on that frame
  if (play) v.el.play().catch(() => {}); else v.el.pause()
}
seq.onSeek = (t) => showVideoAt(t)
seq.onDropVideo = async (src, t) => {
  const isFile = src instanceof File
  const url = isFile ? URL.createObjectURL(src) : src.url, name = src.name.replace(/\.[^.]+$/, '')
  try {
    const f = !isFile && url.startsWith('/api/bg/file?f=') ? await fetch(url.replace('/api/bg/file', '/api/bg/probe')).then(r => r.json()).catch(() => ({})) : {}
    const v = await loadSeqVideo(url, f.fps || undefined)
    seq.insert(VIDEO_ROW, 'video', name, t, v.el.duration, { url, fps: v.fps })
    showVideoAt(t)
    note(`🎬 ${name} on the timeline at ${t.toFixed(2)}s (${v.fps} fps) — ⏮ / ⏭ or , and . step one frame`, 'ok')
  } catch (e) { note(`Couldn't use that video: ${(e as Error).message}`, 'err') }
}
seq.onSeekLabel = (label) => { ui.search.value = label.replace(/ \d+$/, ''); selIndex = 0; renderList() }
const cast: Character[] = []
const chats = new Map<string, ChatWindow>()
const playing = new Map<string, Anim>() // character id -> clip it is previewing
let active: Character | undefined
let models: { name: string }[] = []

const COLORS = ['#ff7ac0', '#7ac8ff', '#ffc857', '#8be38b', '#c79bff', '#ff9a6b']
const niceName = (model: string) => model.replace(/\.vrm$/i, '').replace(/[_-]+/g, ' ').replace(/\b\w/g, c => c.toUpperCase())

function newConfig(model: string): CharacterConfig {
  const n = cast.length
  const isPinkie = /pinkie/i.test(model)
  return {
    id: Math.random().toString(36).slice(2, 10),
    name: niceName(model) + (cast.some(c => c.cfg.model === model) ? ` ${n + 1}` : ''),
    model, color: COLORS[n % COLORS.length],
    x: n === 0 ? 0 : (n % 2 ? 1 : -1) * Math.ceil(n / 2) * 0.9, z: 0, rotY: 0,
    base: 'idle', voice: isPinkie ? 'pinkie' : '', ttsUrl: '', mode: 'script',
    llmUrl: '', llmModel: '', llmKey: '', persona: '', cues: {}, engine: 'qwen', soundCues: 'auto',
  }
}

stage.onViewChange = label => { ui.viewLabel.textContent = label || stage.viewLabel(); ui.ortho.classList.toggle('on', stage.isOrtho) }
let frameN = 0
stage.onFrame = (dt) => {
  for (const c of cast) c.update(dt)
  updateTransport()
  seq.tick()
  readAlong.tick()
  if (++frameN % 10 === 0) for (const b of ui.castBar.querySelectorAll<HTMLElement>('button')) b.classList.toggle('speaking', Boolean(cast.find(c => c.cfg.id === b.dataset.id)?.speaking))
}
stage.onPick = (root) => {
  if (root && root === stage.backdropObject) { // click the backdrop: select it so it can be dragged
    stage.selectBackdrop(true)
    $('backdropHead').scrollIntoView({ behavior: 'smooth', block: 'start' })
    return note('Backdrop selected — drag it to move · click elsewhere to go back to orbiting', 'ok')
  }
  stage.selectBackdrop(false)
  const c = cast.find(x => x.vrm.scene === root)
  // click a character: their studio + chat; the camera glides to her front, except in 360°/3D-room views (it would leave the spot they look right from)
  if (c) { select(c); if (!stage.backdrop.pano && !stage.backdrop.depth) stage.frame('full', true); openChat(c) }
}
// Shift + two-finger swipe: up/down lifts the character, left/right slides her across the screen
// Alt + two-finger left/right turns her, up/down tilts her
let moveSaveTimer = 0
stage.onShiftWheel = (dx, dy, x, y, mode) => {
  const hit = stage.objectAt(x, y)
  const c = cast.find(ch => ch.vrm.scene === hit) ?? active
  if (!c) return
  if (c !== active) select(c)
  if (mode === 'turn') { // Alt: left/right turns her, up/down tilts her
    const wrap = (a: number) => ((a + 540) % 360) - 180
    if (Math.abs(dx) > Math.abs(dy)) c.cfg.rotY = Math.round(wrap(c.cfg.rotY + dx * 0.4))
    else c.cfg.rotX = Math.max(-80, Math.min(80, Math.round((c.cfg.rotX ?? 0) + dy * 0.25)))
  }
  else {
    const dist = stage.camera.position.distanceTo(c.vrm.scene.position)
    const k = 0.0016 * Math.max(1, dist) // about one finger-width = a few cm close up, more when far away
    if (Math.abs(dy) >= Math.abs(dx)) c.cfg.y = Math.max(-0.5, Math.min(10, +((c.cfg.y ?? 0) - dy * k).toFixed(3)))
    else { const r = stage.screenRight(); c.cfg.x = +(c.cfg.x + r.x * dx * k).toFixed(3); c.cfg.z = +(c.cfg.z + r.z * dx * k).toFixed(3) }
  }
  c.place()
  ui.posX.value = String(c.cfg.x); ui.posZ.value = String(c.cfg.z); ui.rotY.value = String(c.cfg.rotY); showPos()
  clearTimeout(moveSaveTimer); moveSaveTimer = window.setTimeout(saveCast, 300)
}
// Shift+drag a character: slide her around the floor (saved like the Left/right · Back/front sliders)
stage.onObjectMoved = (root, done) => {
  const c = cast.find(x => x.vrm.scene === root)
  if (!c) return
  c.cfg.x = Math.round(root.position.x * 100) / 100
  c.cfg.z = Math.round(root.position.z * 100) / 100
  if (c !== active) select(c)
  ui.posX.value = String(c.cfg.x); ui.posZ.value = String(c.cfg.z); showPos()
  if (done) saveCast()
}

const modelUrl = (name: string) => `/api/model/${encodeURIComponent(name)}`

async function spawn(cfg: CharacterConfig, at?: number) {
  ui.overlay.textContent = `Loading ${cfg.name}…`
  try {
    const vrm = await stage.loadVRM(modelUrl(cfg.model), pct => { ui.overlay.textContent = `Loading ${cfg.name}… ${pct}%` })
    const ch = new Character(cfg, vrm)
    ch.holdLastFrame = ui.hold.checked
    ch.player.holdLastFrame = ui.hold.checked
    ch.blinking = ui.blink.checked
    ch.onClipFinished = () => { if (!ui.hold.checked) setPlaying(ch, undefined) }
    ch.onTrack = (track, label, dur, data) => {
      seq.add({ id: ch.cfg.id, name: ch.cfg.name, color: ch.cfg.color }, track, label, dur, data)
      if (track === 'words' && !(data as { clip?: boolean }).clip) showCaption(ch, label, dur)
    }
    await ch.applyBase().catch(e => { ui.baseNote.textContent = `Base pose unavailable: ${(e as Error).message}` })
    if (at == null) cast.push(ch); else cast.splice(at, 0, ch)
    ui.overlay.textContent = ''
    return ch
  }
  catch (e) {
    ui.overlay.textContent = ''
    note(`Couldn't load ${cfg.name}: ${(e as Error).message}`, 'err')
    return undefined
  }
}

async function addCharacter(model?: string) {
  const pick = model || models.find(m => !cast.some(c => c.cfg.model === m.name))?.name || active?.cfg.model || models[0]?.name
  if (!pick) return note('No models yet — drop a .vrm file onto the stage', 'err')
  const ch = await spawn(newConfig(pick))
  if (!ch) return
  saveCast(); select(ch, true)
  note(`${ch.cfg.name} joined the stage`, 'ok')
}

async function swapModel(ch: Character, model: string) {
  const i = cast.indexOf(ch)
  ch.dispose(); stage.removeVRM(ch.vrm); cast.splice(i, 1)
  const wasName = niceName(ch.cfg.model)
  const cfg = { ...ch.cfg, model, name: ch.cfg.name === wasName ? niceName(model) : ch.cfg.name }
  const next = await spawn(cfg, i)
  if (!next) return
  const w = chats.get(cfg.id); if (w) w.ch = next
  playing.delete(cfg.id)
  saveCast(); select(next, true)
}

function removeCharacter(ch: Character) {
  ch.dispose(); stage.removeVRM(ch.vrm)
  cast.splice(cast.indexOf(ch), 1)
  chats.get(ch.cfg.id)?.close(); chats.delete(ch.cfg.id); playing.delete(ch.cfg.id)
  saveCast()
  if (cast.length) select(cast[0]); else { active = undefined; renderCast(); fillInspector(); ui.overlay.textContent = 'Click “+ Character”, or drop a .vrm file here' }
}

function saveCast() {
  prefs.cast = cast.map(c => c.cfg)
  prefs.active = active?.cfg.id
  prefs.chats = Object.fromEntries([...chats].map(([id, w]) => [id, { ...w.pos, open: w.open, min: w.el.classList.contains('min') }]))
  savePrefs()
}

function renderCast() {
  ui.castBar.replaceChildren(...cast.map((c) => {
    const b = document.createElement('button')
    b.dataset.id = c.cfg.id
    b.style.setProperty('--c', c.cfg.color)
    b.classList.toggle('on', c === active)
    b.innerHTML = '<span class="dot"></span>'
    b.append(c.cfg.name)
    b.title = 'Select and open chat'
    b.onclick = () => { select(c); openChat(c) }
    return b
  }))
}

function select(c: Character, frame = false) {
  active = c
  stage.vrm = c.vrm
  renderCast(); fillInspector()
  const a = playing.get(c.cfg.id)
  ui.now.textContent = a ? nowText(a) : `${c.cfg.name} selected · pick an animation from the list.`
  renderList(); renderBank()
  if (frame) stage.frame('full')
  prefs.active = c.cfg.id; savePrefs()
}

function fillInspector() {
  const c = active?.cfg
  for (const el of [ui.charName, ui.charColor, ui.chat, ui.charModel, ui.openModel, ui.posX, ui.posZ, ui.rotY, ui.scale, ui.removeChar, ui.cueWord, ui.cueAssign, ui.base, ui.baseFromFrame] as HTMLInputElement[]) el.disabled = !c
  if (!c) return
  ui.charName.value = c.name
  ui.charColor.value = c.color
  ui.charModel.innerHTML = ''
  for (const m of models) ui.charModel.add(new Option(niceName(m.name), m.name))
  ui.charModel.value = c.model
  ui.posX.value = String(c.x); ui.posZ.value = String(c.z); ui.rotY.value = String(c.rotY); ui.scale.value = String(c.scale ?? 1)
  showPos()
  refreshBaseOptions()
  renderCues()
}
function showPos() {
  showHideBtn()
  const c = active?.cfg; if (!c) return
  ui.scalev.textContent = `${(c.scale ?? 1).toFixed(2)}×`
  ui.posXv.textContent = c.x.toFixed(2); ui.posZv.textContent = c.z.toFixed(2); ui.rotYv.textContent = `${c.rotY}°${c.rotX ? ` · tilt ${c.rotX}°` : ''}${c.y ? ` · ↑${c.y.toFixed(2)}m` : ''}`
}

// ---------- cue designer ----------
const designer = new CueDesigner(ui.chats, {
  characters: () => cast.map(c => ({ id: c.cfg.id, name: c.cfg.name, color: c.cfg.color })),
  activeId: () => active?.cfg.id,
  expressions: id => (cast.find(c => c.cfg.id === id) ?? active)?.expressionNames() ?? [],
  playingTime: () => { const s = active?.player.status(); return s?.playing ? s.time : undefined },
  animDuration: async (anim, id) => (await ((cast.find(c => c.cfg.id === id) ?? active)!.clipFor(anim, true, Boolean(anim.upperOnly)))).duration,
  soundDuration: async file => (await loadSoundClip(file)).duration,
  previewFace: (keys, id) => (cast.find(c => c.cfg.id === id) ?? active)?.playFace(keys),
  playingAnim: () => { const a = active && playing.get(active.cfg.id); return a ? { id: a.id, type: a.type, label: a.label } : undefined },
  test: (word, id) => {
    const ch = cast.find(c => c.cfg.id === id) ?? active
    if (!ch) return note('Add a character first', 'err')
    audio(); ch.perform(`[${word}]`, (ev) => { if (ev.kind === 'error') note(ev.text, 'err') })
  },
  previewAnim: anim => active?.gesture(anim),
  note,
})
document.getElementById('topCues')!.onclick = () => designer.open()

// ---------- left panel: Animations | Cue Bank ----------
const cb = { tabs: $('libTabs'), bank: $('cueBank'), anims: $('animPane'), search: $<HTMLInputElement>('cbSearch'), list: $('cbList'), count: $('cbCount') }
function showTab(tab: string) {
  cb.tabs.querySelectorAll<HTMLElement>('button').forEach(b => b.classList.toggle('on', b.dataset.tab === tab))
  cb.bank.hidden = tab !== 'cues'; cb.anims.hidden = tab === 'cues'
  if (tab === 'cues') renderBank()
  prefs.libTab = tab; savePrefs()
}
cb.tabs.addEventListener('click', (e) => { const b = (e.target as HTMLElement).closest<HTMLElement>('[data-tab]'); if (b) showTab(b.dataset.tab!) })
function renderBank() {
  if (cb.bank.hidden) return
  const q = cb.search.value.trim().toLowerCase()
  const codes = codesFor(cueLibrary(), active?.cfg.id)
  const shown = codes.filter(c => !q || c.word.includes(q) || (c.triggers ?? []).some(t => t.toLowerCase().includes(q)) || (c.anim?.label ?? '').toLowerCase().includes(q))
  cb.count.textContent = `${shown.length} code${shown.length === 1 ? '' : 's'}${active ? ` for ${active.cfg.name}` : ''}`
  cb.list.replaceChildren(...shown.map((c) => {
    const li = document.createElement('li')
    const s = c.sound
    const parts = [s.kind === 'voice' ? `🔊 ${s.tag}` : s.kind === 'say' ? `💬 ${s.text}` : s.kind === 'clip' ? '🎵 clip' : '', c.anim ? `🕺 ${c.anim.label}` : '', faceKeys(c).length ? `🙂 ${faceKeys(c).map(k => k.name).join('+')}` : '', c.triggers?.length ? `“${c.triggers.join('”, “')}”` : ''].filter(Boolean)
    li.innerHTML = '<div class="cb-main"><b></b><small></small></div><button class="icon" title="Test on the selected character">▶</button><button class="icon" title="Edit in the Cue Designer">✎</button>'
    li.querySelector('b')!.textContent = `[${c.word}]${c.owner ? '' : '  · everyone'}`
    li.querySelector('small')!.textContent = parts.join(' · ') || 'empty'
    const [play, edit] = li.querySelectorAll('button')
    play.onclick = (e) => { e.stopPropagation(); if (!active) return; audio(); active.perform(`[${c.word}]`, ev => { if (ev.kind === 'error') note(ev.text, 'err') }) }
    edit.onclick = (e) => { e.stopPropagation(); designer.openAt(c) }
    li.onclick = () => {
      if (!active) return
      openChat(active)
      const input = chats.get(active.cfg.id)?.el.querySelector<HTMLTextAreaElement>('.chat-input')
      if (!input) return
      const pos = input.selectionStart ?? input.value.length
      const ins = `${input.value.slice(0, pos) && !/\s$/.test(input.value.slice(0, pos)) ? ' ' : ''}[${c.word}] `
      input.value = input.value.slice(0, pos) + ins + input.value.slice(pos)
      input.focus(); input.setSelectionRange(pos + ins.length, pos + ins.length)
    }
    return li
  }))
}
cb.search.oninput = renderBank
$('cbNew').onclick = () => designer.open()
onCuesChanged(renderBank)
document.getElementById('openDesigner')!.onclick = () => designer.open()

// ---------- chat windows ----------
function openChat(c: Character) {
  audio() // unlock audio on this click
  let w = chats.get(c.cfg.id)
  if (!w) {
    const saved = prefs.chats?.[c.cfg.id]
    const n = chats.size
    w = new ChatWindow(c, ui.chats, saveCast, () => { if (active !== w!.ch) select(w!.ch) },
      saved ?? { x: 320 + n * 40, y: 80 + n * 40, w: 400, h: 480 })
    chats.set(c.cfg.id, w)
  }
  w.show()
  saveCast()
}

// ---------- models ----------
async function listModels() {
  const r = await fetch('/api/models').then(r => r.json()).catch(() => ({ items: [] }))
  models = r.items
  return models
}
async function uploadModel(file: File) {
  note(`Saving ${file.name}…`)
  const r = await fetch(`/api/model?name=${encodeURIComponent(file.name)}`, { method: 'POST', body: file }).then(r => r.json()).catch(() => null)
  if (!r?.ok) { note(`Couldn't save ${file.name}`, 'err'); return null }
  await listModels()
  return r.name as string
}

// ---------- base pose ----------
function refreshBaseOptions() {
  const c = active?.cfg
  ui.base.querySelector('option[value=custom]')?.remove()
  ui.baseNote.textContent = ''
  if (!c) return
  if (c.customBase) ui.base.add(new Option(`${c.customBase.label} @ ${c.customBase.holdAt.toFixed(2)}s`, 'custom'))
  ui.base.value = c.base === 'custom' && !c.customBase ? 'idle' : c.base
}
ui.base.onchange = async () => {
  if (!active) return
  active.cfg.base = ui.base.value as CharacterConfig['base']; saveCast()
  try { await active.applyBase(); ui.baseNote.textContent = '' }
  catch (e) { ui.baseNote.textContent = `Base pose unavailable: ${(e as Error).message}` }
}
ui.baseFromFrame.onclick = () => {
  const a = active && playing.get(active.cfg.id)
  const s = active?.player.status()
  if (!active || !a || !s?.playing) return note('Play a clip and pause on the frame you want first', 'err')
  active.cfg.customBase = { id: a.id, type: a.type, holdAt: s.time, label: a.label }
  active.cfg.base = 'custom'; saveCast()
  refreshBaseOptions()
  active.player.stop(); setPlaying(active, undefined)
  active.applyBase()
  note(`${active.cfg.name}'s base pose: ${a.label} @ ${s.time.toFixed(2)}s`, 'ok')
}

// ---------- cues ----------
function renderCues() {
  const c = active?.cfg
  ui.cueList.replaceChildren(...Object.entries(c?.cues ?? {}).map(([word, anim]) => {
    const li = document.createElement('li')
    const b = document.createElement('b'); b.textContent = `[${word}]`
    const s = document.createElement('span'); s.textContent = anim.label + (anim.upperOnly ? ' · upper body' : ''); s.title = anim.id
    const x = document.createElement('button'); x.className = 'icon'; x.textContent = '×'; x.title = 'Remove cue'
    x.onclick = () => { delete c!.cues[word]; saveCast(); renderCues() }
    const p = document.createElement('button'); p.className = 'icon'; p.textContent = '▶'; p.title = 'Preview'
    p.onclick = () => active?.gesture(anim)
    li.append(b, s, p, x)
    return li
  }))
}
ui.cueAssign.onclick = () => {
  const word = ui.cueWord.value.trim().toLowerCase().replace(/^\[|\]$/g, '')
  const a = active && playing.get(active.cfg.id)
  if (!active || !word) return note('Type a cue word first', 'err')
  if (!a) return note('Play the animation you want for this cue first', 'err')
  active.cfg.cues[word] = { id: a.id, type: a.type, label: a.label, upperOnly: ui.upper.checked || undefined }
  ui.cueWord.value = ''
  saveCast(); renderCues()
  note(`[${word}] → ${a.label}`, 'ok')
}

// ---------- library list ----------
let anims: Anim[] = []
let shown: Anim[] = []
let selIndex = -1
async function loadLibrary() {
  const r = await fetch('/api/anims').then(r => r.json()).catch(() => ({ items: [] }))
  anims = (r.items as Anim[]).sort((a, b) => (a.source === b.source ? 0 : a.source === 'bundled' ? -1 : 1) || a.label.localeCompare(b.label, undefined, { numeric: true }))
  const seen = new Map<string, number>() // many Mixamo clips share a name: number the repeats
  for (const a of anims) { const n = (seen.get(a.label) || 0) + 1; seen.set(a.label, n); if (n > 1) a.label = `${a.label} ${n}` }
  const cats = [...new Set(anims.map(a => a.category))].sort()
  const keep = ui.category.value
  ui.category.innerHTML = '<option value="">All categories</option>'
  for (const c of cats) ui.category.add(new Option(`${c} (${anims.filter(a => a.category === c).length})`, c))
  ui.category.value = cats.includes(keep) ? keep : ''
  ui.search.placeholder = `Search ${anims.length.toLocaleString()} animations…  ( / )`
  renderList()
}
function renderList() {
  const words = ui.search.value.toLowerCase().split(/\s+/).filter(Boolean)
  const cat = ui.category.value, type = ui.type.value
  shown = anims.filter(a => (!cat || a.category === cat) && (!type || a.type === type)
    && words.every(w => a.label.toLowerCase().includes(w) || a.category.includes(w)))
  ui.count.textContent = `${shown.length.toLocaleString()} of ${anims.length.toLocaleString()}`
  const cur = active && playing.get(active.cfg.id)
  const frag = document.createDocumentFragment()
  shown.forEach((a, i) => {
    const li = document.createElement('li')
    li.dataset.i = String(i)
    li.draggable = true // drag it onto the sequencer
    li.addEventListener('dragstart', (e) => { e.dataTransfer?.setData('application/x-motion-anim', JSON.stringify({ id: a.id, type: a.type, label: a.label })); if (e.dataTransfer) e.dataTransfer.effectAllowed = 'copy' })
    if (a === cur) li.classList.add('playing')
    const name = document.createElement('span'); name.className = 'name'; name.textContent = a.label; name.title = a.id
    const tag = document.createElement('span'); tag.className = 'tag'; tag.textContent = `${a.category} · ${a.type}`
    li.append(name, tag)
    frag.append(li)
  })
  ui.list.replaceChildren(frag)
  selIndex = Math.max(0, Math.min(selIndex, shown.length - 1))
  markSel(false)
}
function markSel(scroll = true) {
  ui.list.querySelector('li.sel')?.classList.remove('sel')
  const li = ui.list.children[selIndex] as HTMLElement | undefined
  li?.classList.add('sel')
  if (scroll) li?.scrollIntoView({ block: 'nearest' })
}
const nowText = (a: Anim) => `${active?.cfg.name ?? ''} ▸ ${a.label}  ·  ${a.category} · ${a.type}  ·  ${a.id}`
function setPlaying(ch: Character, a: Anim | undefined) {
  if (a) playing.set(ch.cfg.id, a); else playing.delete(ch.cfg.id)
  if (ch !== active) return
  ui.list.querySelector('li.playing')?.classList.remove('playing')
  if (a) ui.list.querySelector(`li[data-i="${shown.indexOf(a)}"]`)?.classList.add('playing')
  ui.now.textContent = a ? nowText(a) : `${ch.cfg.name} · back to base pose.`
}

let playToken = 0
async function playAnim(a: Anim, opts: { from?: number } = {}) {
  const ch = active
  if (!ch) return note('Add a character first', 'err')
  const token = ++playToken
  ui.now.textContent = `Loading ${a.label}…`
  try {
    const clip = await ch.clipFor(a, ui.lock.checked, ui.upper.checked)
    if (token !== playToken) return // a newer click won
    ch.player.play(clip, { loop: ui.loop.classList.contains('on'), speed: Number(ui.speed.value), from: opts.from })
    setPlaying(ch, a)
  }
  catch (e) { ui.now.textContent = `Couldn't play ${a.label}: ${(e as Error).message}` }
}

// ---------- transport ----------
let scrubbing = false
const fmt = (t: number) => t.toFixed(2)
function updateTransport() {
  const s = active?.player.status()
  if (!s) return
  ui.play.textContent = s.playing && !s.paused ? '❚❚' : '▶'
  if (!scrubbing) { ui.time.max = String(s.duration || 1); ui.time.value = String(s.time) }
  ui.clock.textContent = `${fmt(s.time)} / ${fmt(s.duration)}s`
}
ui.play.onclick = () => {
  const s = active?.player.status()
  const cur = active && playing.get(active.cfg.id)
  if (s?.playing) active!.player.toggle()
  else if (shown[selIndex]) playAnim(shown[selIndex])
  else if (cur) playAnim(cur)
}
ui.stop.onclick = () => { if (active) { active.player.stop(); setPlaying(active, undefined) } }
ui.loop.onclick = () => { const on = !ui.loop.classList.contains('on'); ui.loop.classList.toggle('on', on); active?.player.setLoop(on); prefs.loop = on; savePrefs() }
const step = (dt: number) => active?.player.step(dt)
ui.back.onclick = e => step(e.shiftKey ? -0.5 : -0.05)
ui.fwd.onclick = e => step(e.shiftKey ? 0.5 : 0.05)
ui.time.addEventListener('pointerdown', () => { scrubbing = true })
ui.time.addEventListener('input', () => active?.player.scrub(Number(ui.time.value)))
window.addEventListener('pointerup', () => { scrubbing = false })
ui.speed.oninput = () => { const v = Number(ui.speed.value); ui.speedVal.textContent = `${v.toFixed(2)}×`; active?.player.setSpeed(v) }
async function copyTime() {
  const a = active && playing.get(active.cfg.id)
  const s = active?.player.status()
  if (!a || !s?.playing) return note('Play something first', 'err')
  const text = `${a.label} (${a.id}) @ ${fmt(s.time)}s`
  try { await navigator.clipboard.writeText(text); note(`Copied: ${text}`, 'ok') }
  catch { note(text) }
}
ui.copy.onclick = copyTime

// ---------- list events ----------
ui.list.addEventListener('click', (e) => {
  const li = (e.target as HTMLElement).closest('li')
  if (!li) return
  selIndex = Number(li.dataset.i); markSel(false)
  playAnim(shown[selIndex])
})
let searchTimer = 0
ui.search.oninput = () => { clearTimeout(searchTimer); searchTimer = window.setTimeout(() => { selIndex = 0; renderList() }, 80) }
ui.category.onchange = () => { selIndex = 0; renderList() }
ui.type.onchange = () => { selIndex = 0; renderList() }
ui.refresh.onclick = async () => { await loadLibrary(); note('Library rescanned', 'ok') }

// ---------- settings: brain / voice / hearing / eyes / motion capture ----------
const settings: StudioSettings = (() => {
  const saved = prefs.settings ?? {}
  const out = structuredClone(DEFAULT_SETTINGS)
  for (const k of Object.keys(out) as (keyof StudioSettings)[]) Object.assign(out[k], saved[k] ?? {})
  return out
})()
prefs.settings = settings
Character.brain = () => settings.brain
Character.eyes = () => settings.eyes
let eyeCam: MediaStream | null = null
Character.see = async (source) => {
  if (source === 'stage') return stage.snapshot()
  if (source !== 'webcam') return null
  try {
    eyeCam ??= await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
    const v = document.createElement('video'); v.srcObject = eyeCam; v.muted = true; await v.play()
    const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight
    c.getContext('2d')!.drawImage(v, 0, 0); v.pause()
    return c.toDataURL('image/jpeg', 0.85)
  }
  catch { return null }
}
ChatWindow.hear = blob => transcribe(settings.hearing, blob)
ChatWindow.autoSend = () => settings.hearing.autoSend

const mocap = new Mocap(ui.chats, note)
mocap.opts = settings.mocap
mocap.embedded = true // the Animation Studio shows the camera preview
function startMocap() {
  if (!active) return note('Add or select a character first', 'err')
  active.mocapSmooth = settings.mocap.smooth
  mocap.opts = settings.mocap
  mocap.start(active)
}

// ---------- Animation Studio: mocap (webcam / video) + AI motion ----------
const animStudio = new AnimationStudio(ui.chats, {
  active: () => active,
  mocap,
  options: () => settings.mocap,
  saveOptions: () => { prefs.settings = settings; savePrefs() },
  saveMotion: async (m) => {
    const r = await fetch(`/api/anim?folder=recorded&name=${encodeURIComponent(`${m.name}.motion.json`)}`, { method: 'POST', body: JSON.stringify(m) }).then(r => r.json()).catch(() => null)
    if (!r?.ok) return null
    await loadLibrary()
    return r.id as string
  },
  play: (id) => { const a = anims.find(x => x.id === id); if (a) playAnim(a); else note('That take isn’t in the library yet — press ⟳ Refresh', 'err') },
  takes: () => anims.filter(a => a.type === 'motion' || a.category === 'rgbmocap').map(a => ({ id: a.id, label: a.label })),
  refresh: () => loadLibrary(),
  allAnims: () => anims.filter(a => a.source === 'bundled' || a.category === 'idle' || a.category === 'greeting' || a.category === 'gestures').map(a => ({ id: a.id, label: a.label })),
  note,
})
$('topAnimStudio').onclick = () => animStudio.open()

const settingsWin = new SettingsWindow(ui.chats, {
  get: () => settings,
  save: () => { prefs.settings = settings; savePrefs(); if (mocap.who) mocap.who.mocapSmooth = settings.mocap.smooth },
  activeName: () => active?.cfg.name,
  startMocap, stopMocap: () => mocap.stop(), mocapOn: () => mocap.active,
  cameras: () => mocap.cameras(),
  snapshot: () => stage.snapshot(),
  note,
})
$('topSettings').onclick = () => settingsWin.open()

// ---------- character creator ----------
const creator = new CharacterCreator(ui.chats, {
  models: () => models,
  uploadModel,
  note,
  create: async (n) => {
    const cfg = { ...newConfig(n.model), name: n.name, color: n.color, engine: n.engine, voice: n.voice, persona: n.persona, mode: n.persona ? 'script' as const : 'script' as const }
    const ch = await spawn(cfg)
    if (!ch) return
    saveCast(); select(ch); stage.frame('full', true); openChat(ch)
    note(`${n.name} joined the stage${n.voice ? ` with the “${n.voice}” voice` : ''}`, 'ok')
  },
})

// ---------- character inspector ----------
ui.addChar.onclick = () => creator.open()
ui.chat.onclick = () => active && openChat(active)
ui.charName.onchange = () => {
  if (!active) return
  active.cfg.name = ui.charName.value.trim() || niceName(active.cfg.model)
  chats.get(active.cfg.id)?.rename(); renderCast(); saveCast()
}
ui.charColor.oninput = () => {
  if (!active) return
  active.cfg.color = ui.charColor.value
  chats.get(active.cfg.id)?.rename(); renderCast(); saveCast()
}
ui.charModel.onchange = () => { if (active && ui.charModel.value !== active.cfg.model) swapModel(active, ui.charModel.value) }
ui.openModel.onclick = () => ui.modelFile.click()
ui.modelFile.onchange = async () => {
  const f = ui.modelFile.files?.[0]; ui.modelFile.value = ''
  if (!f) return
  const name = await uploadModel(f)
  if (name) { if (active) swapModel(active, name); else addCharacter(name) }
}
const onPos = () => {
  if (!active) return
  active.cfg.x = Number(ui.posX.value); active.cfg.z = Number(ui.posZ.value); active.cfg.rotY = Number(ui.rotY.value)
  active.place(); showPos(); saveCast()
}
const hideBtn = document.getElementById('hideChar')!
function showHideBtn() { const b = document.getElementById('hideChar'); if (b) b.textContent = active?.cfg.hidden ? '👁 Show on stage' : '🙈 Hide from stage' }
hideBtn.onclick = () => {
  if (!active) return
  active.cfg.hidden = !active.cfg.hidden; active.place(); saveCast(); showHideBtn()
  note(active.cfg.hidden ? `${active.cfg.name} is off the stage (click 👁 Show on stage to bring her back)` : `${active.cfg.name} is back on stage`, 'ok')
}
document.getElementById('resetTilt')!.onclick = () => { if (!active) return; active.cfg.rotX = 0; active.cfg.y = 0; active.place(); showPos(); saveCast(); note(`${active.cfg.name} is back on the floor`, 'ok') }
ui.posX.oninput = onPos; ui.posZ.oninput = onPos; ui.rotY.oninput = onPos
ui.scale.oninput = () => { if (!active) return; active.cfg.scale = Number(ui.scale.value); active.place(); showPos(); clearTimeout(moveSaveTimer); moveSaveTimer = window.setTimeout(saveCast, 300) }
ui.scale.ondblclick = () => { ui.scale.value = '1'; ui.scale.oninput?.(new Event('input')) }
ui.removeChar.onclick = () => { if (active && confirm(`Remove ${active.cfg.name} from the stage?`)) removeCharacter(active) }

// ---------- imports (buttons + drag & drop) ----------
/** Image by content, so files without an extension still work. */
async function isImage(f: File) {
  if (/\.(png|jpe?g|webp|gif)$/i.test(f.name) || f.type.startsWith('image/')) return true
  const b = new Uint8Array(await f.slice(0, 12).arrayBuffer())
  const s = String.fromCharCode(...b)
  return (b[0] === 0x89 && s.slice(1, 4) === 'PNG') || (b[0] === 0xff && b[1] === 0xd8) || s.startsWith('GIF8') || (s.startsWith('RIFF') && s.slice(8, 12) === 'WEBP')
}
async function importFiles(files: FileList | File[]) {
  for (const f of Array.from(files)) {
    const ext = f.name.toLowerCase().split('.').pop()
    if (ext === 'vrm') { const name = await uploadModel(f); if (name) await addCharacter(name); continue }
    if (await isImage(f)) { await uploadBackdrop(f); continue }
    if (ext !== 'vrma' && ext !== 'fbx' && ext !== 'bvh') { note(`Skipped ${f.name} (use .vrm, .vrma, .fbx, .bvh or an image)`, 'err'); continue }
    const r = await fetch(`/api/anim?name=${encodeURIComponent(f.name)}`, { method: 'POST', body: f }).then(r => r.json()).catch(() => null)
    if (!r?.ok) { note(`Couldn't import ${f.name}`, 'err'); continue }
    await loadLibrary()
    const a = anims.find(x => x.id === r.id)
    if (a) { ui.search.value = ''; ui.category.value = ''; renderList(); selIndex = shown.indexOf(a); markSel(); playAnim(a) }
    note(`Imported ${f.name}`, 'ok')
  }
}
ui.importAnim.onclick = () => ui.animFile.click()
ui.animFile.onchange = () => { ui.animFile.files && importFiles(ui.animFile.files); ui.animFile.value = '' }
let dragDepth = 0
window.addEventListener('dragenter', (e) => { if (!e.dataTransfer?.types.includes('Files') || e.dataTransfer.types.includes('application/x-motion-anim')) return; e.preventDefault(); dragDepth++; ui.drop.hidden = false })
window.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; ui.drop.hidden = true } })
window.addEventListener('dragover', e => e.preventDefault())
window.addEventListener('drop', (e) => { e.preventDefault(); dragDepth = 0; ui.drop.hidden = true; e.dataTransfer?.files.length && importFiles(e.dataTransfer.files) })

// ---------- backdrop ----------
function segOn(group: HTMLElement, el: Element | null) { group.querySelectorAll('button').forEach(b => b.classList.toggle('on', b === el)) }
const bd = {
  x: $<HTMLInputElement>('bdX'), z: $<HTMLInputElement>('bdZ'), h: $<HTMLInputElement>('bdH'), t: $<HTMLInputElement>('bdT'), flat: $<HTMLInputElement>('bdFlat'),
  xv: $('bdXv'), zv: $('bdZv'), hv: $('bdHv'), tv: $('bdTv'), box: $('bdControls'), head: $('backdropHead'),
}
function showBackdropPlacement() {
  const p = stage.backdrop
  bd.x.value = String(p.x); bd.z.value = String(p.z); bd.h.value = String(p.height); bd.t.value = String(p.turn); bd.flat.checked = p.flat
  bd.xv.textContent = p.x.toFixed(2); bd.zv.textContent = p.z.toFixed(2); bd.hv.textContent = `${p.height.toFixed(1)}m`; bd.tv.textContent = `${p.turn}°`
  bd.box.hidden = !stage.hasBackdrop
  panoChk.checked = Boolean(p.pano)
  panoBox.checked = p.panoProjection !== 'dome'; panoBox.disabled = !stage.hasPanoRoom
  panoH.value = String(p.panoHeight ?? 1.2); panoHv.textContent = `${(p.panoHeight ?? 1.2).toFixed(2)} m`
  panoR.value = String(p.panoRadius ?? 8); panoRv.textContent = `${p.panoRadius ?? 8} m`
  panoT.value = String(p.panoTurn ?? 0); panoTv.textContent = `${p.panoTurn ?? 0}°`
  showFloorMatch(); showRoom()
  prefs.backdrop = { ...p }; savePrefs()
}
const onBackdropSlider = () => {
  stage.placeBackdrop({ x: Number(bd.x.value), z: Number(bd.z.value), height: Number(bd.h.value), turn: Number(bd.t.value), flat: bd.flat.checked })
  showBackdropPlacement()
}
for (const el of [bd.x, bd.z, bd.h, bd.t]) el.oninput = onBackdropSlider
bd.flat.onchange = onBackdropSlider
const floorChk = $<HTMLInputElement>('bdFloor')
floorChk.checked = prefs.floor ?? true; stage.setFloor(floorChk.checked)
floorChk.onchange = () => { stage.setFloor(floorChk.checked); prefs.floor = floorChk.checked; savePrefs() }
stage.onBackdropMoved = showBackdropPlacement
const panoChk = $<HTMLInputElement>('bdPano')
const panoBox = $<HTMLInputElement>('bdPanoBox')
panoBox.onchange = () => { stage.backdrop.panoProjection = panoBox.checked ? 'room' : 'dome'; stage.placeBackdrop({}); showBackdropPlacement() }
const panoH = $<HTMLInputElement>('bdPanoH'), panoHv = $('bdPanoHv'), panoR = $<HTMLInputElement>('bdPanoR'), panoRv = $('bdPanoRv')
panoH.oninput = () => { stage.backdrop.panoHeight = Number(panoH.value); stage.placeBackdrop({}); showBackdropPlacement() }
panoR.oninput = () => { stage.backdrop.panoRadius = Number(panoR.value); stage.placeBackdrop({}); showBackdropPlacement() }
const panoT = $<HTMLInputElement>('bdPanoT'), panoTv = $('bdPanoTv')
panoT.oninput = () => { stage.backdrop.panoTurn = Number(panoT.value); stage.placeBackdrop({}); showBackdropPlacement() }
panoChk.onchange = () => { stage.backdrop.pano = panoChk.checked; if (panoChk.checked) stage.backdrop.depth = false; stage.placeBackdrop({}); showBackdropPlacement(); if (panoChk.checked) stage.lookFromPanoCentre() }
$('bdShape').onclick = () => { stage.resetBackdropShape(); note('Backdrop back to the picture\'s own shape', 'ok') }
// move cursor over the selected backdrop, like grabbing a window
$('viewport').addEventListener('pointermove', (e) => {
  const canvas = $('viewport').querySelector('canvas'); if (!canvas) return
  canvas.style.cursor = stage.backdropSelected && stage.objectAt(e.clientX, e.clientY) === stage.backdropObject ? 'move' : ''
})
// "image floor = 3D floor": fold the bottom of the picture down so it becomes the floor she stands on
const match = { chk: $<HTMLInputElement>('bdMatch'), box: $('bdMatchBox'), fl: $<HTMLInputElement>('bdFL'), flv: $('bdFLv') }
function showFloorMatch() {
  const f = stage.backdrop.floorLine ?? 0
  match.chk.checked = f > 0; match.box.hidden = !(f > 0)
  if (f > 0) { match.fl.value = String(f); match.flv.textContent = `${Math.round(f * 100)}%` }
}
match.chk.onchange = () => {
  if (match.chk.checked) {
    stage.backdrop.floorLine = stage.guessFloorLine()
    stage.syncFloor()
    note('The picture’s floor is now the 3D floor — slide “Floor line” until her feet sit on it', 'ok')
  }
  else { stage.backdrop.floorLine = 0; stage.placeBackdrop({}) }
  showBackdropPlacement()
}
match.fl.oninput = () => {
  stage.backdrop.floorLine = Number(match.fl.value)
  if (!stage.backdrop.floorCam) stage.syncFloor(); else stage.placeBackdrop({})
  showBackdropPlacement()
}
$('bdGuess').onclick = () => { stage.backdrop.floorLine = stage.guessFloorLine(); stage.placeBackdrop({}); showBackdropPlacement(); note(`Floor found at ${Math.round((stage.backdrop.floorLine ?? 0) * 100)}% up the picture`, 'ok') }
// "3D room": rebuild the picture in 3D from its depth (Depth Pro 2, cached per image)
const room = { chk: $<HTMLInputElement>('bdDepth'), box: $('bdDepthBox'), ds: $<HTMLInputElement>('bdDS'), dsv: $('bdDSv') }
async function loadDepth(name: string): Promise<boolean> {
  const q = `name=${encodeURIComponent(name)}`
  let meta = await fetch(`/api/depth?${q}`).then(r => r.json()).catch(() => null)
  if (!meta?.cached) {
    note('Building the 3D room from the picture (Depth Pro 2)…')
    meta = await fetch(`/api/depth?${q}`, { method: 'POST' }).then(r => r.json()).catch(() => null)
    if (!meta?.cached) { note(meta?.error || 'Couldn’t work out the picture’s depth', 'err'); return false }
  }
  const bin = await fetch(`/api/depth/bin?${q}`).then(r => r.ok ? r.arrayBuffer() : null).catch(() => null)
  if (!bin) return false
  // the filled-in layer behind the objects (if it was made)
  const bgBin = meta.layers ? await fetch(`/api/depth/bg-bin?${q}`).then(r => r.ok ? r.arrayBuffer() : null).catch(() => null) : null
  const bg = bgBin ? { buf: new Float32Array(bgBin), image: `/api/depth/bg-image?${q}&v=${meta.layerSeconds ?? 0}` } : undefined
  await stage.setDepth({ ...meta, buf: new Float32Array(bin), bg })
  await loadPatches(name)
  if (stage.backdrop.depth && !stage.backdrop.room) { stage.alignRoomToPanel(); showBackdropPlacement() } // rooms made before they had their own spot
  if (stage.backdrop.depth) stage.lookThroughPhoto() // start where the picture was taken: the view matches the picture
  return true
}
const feetOf = () => active ? active.vrm.scene.position.clone().setY(0) : new Vector3()
const viewYaw = () => { const f = new Vector3(); stage.camera.getWorldDirection(f); return Math.atan2(-f.x, -f.z) * 180 / Math.PI }
function showRoom() {
  const on = Boolean(stage.backdrop.depth)
  room.chk.checked = on; room.box.hidden = !on
  const k = stage.backdrop.depthScale ?? 1; room.ds.value = String(k); room.dsv.textContent = `${k.toFixed(2)}×`
}
/** Rebuild the saved "3D from this view" room for a backdrop (if it has one). */
async function loadViewRoom(name: string): Promise<boolean> {
  const q = `name=${encodeURIComponent(name)}`
  const meta = await fetch(`/api/depth/view?${q}`).then(r => r.json()).catch(() => null)
  if (!meta || meta.none || meta.error) return false
  const f = (k: string) => `/api/depth/view-file?${q}&f=${k}&t=${meta.made}`
  const dep = await fetch(f('depth')).then(r => r.arrayBuffer())
  await stage.buildViewRoom({ ...meta, crop: f('crop'), depth: new Float32Array(dep) })
  return true
}
/** Make the 3D room from exactly what the camera sees now. The camera doesn't move. */
async function makeViewRoom(): Promise<boolean> {
  const name = ui.bgImage.value
  if (!name) { note('Pick a backdrop image first', 'err'); return false }
  stage.backdrop.depth = false; await stage.setDepth(null) // show the flat picture you framed
  const cap = stage.captureBackdropView()
  if (!cap) { note('The backdrop has to be in view (and not in Ortho or Flat mode)', 'err'); return false }
  note('🧊 Making 3D from this view (Depth Pro 2)…')
  const t0 = performance.now()
  const r = await fetch(`/api/depth/view?name=${encodeURIComponent(name)}`, { method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ image: cap.image.split(',')[1], focal: cap.focal, fov: cap.fov, cam: cap.cam, target: cap.target }) }).then(r => r.json()).catch(e => ({ error: String(e) }))
  if (r.error) { note(`Couldn't make the 3D view: ${r.error}`, 'err'); return false }
  if (!(await loadViewRoom(name))) return false
  stage.backdrop.depth = true; stage.placeBackdrop({})
  note(`🧊 3D from this view in ${((performance.now() - t0) / 1000).toFixed(1)}s — orbit a little to see the depth`, 'ok')
  return true
}
room.chk.onchange = async () => {
  room.chk.disabled = true
  try {
    if (room.chk.checked) { if (!(await makeViewRoom())) room.chk.checked = false }
    else { stage.backdrop.depth = false; stage.placeBackdrop({}) }
  }
  finally { room.chk.disabled = false; showBackdropPlacement() }
}
room.ds.oninput = () => { stage.backdrop.depthScale = Number(room.ds.value); stage.fitDepthRoom(feetOf()); showBackdropPlacement() }
$('bdPut').onclick = () => { stage.fitDepthRoom(feetOf()); showBackdropPlacement() }
$('bdLook').onclick = () => stage.lookThroughPhoto(feetOf())
/**
 * The camera's arc: a circle around her (centre = her chest), starting from where the picture was taken.
 * deg = how far round the circle (negative = left, positive = right); the camera always looks at her.
 */
function orbitRig() {
  const feet = feetOf(), h = (active?.cfg.scale ?? 1) * 0.9
  const c = new Vector3(feet.x, h, feet.z)
  const p0 = stage.camera.position.clone()
  const r = Math.max(0.8, Math.hypot(p0.x - c.x, p0.z - c.z))
  const a0 = Math.atan2(p0.x - c.x, p0.z - c.z)
  return {
    set(deg: number) {
      const a = a0 + deg * Math.PI / 180
      stage.camera.position.set(c.x + Math.sin(a) * r, p0.y, c.z + Math.cos(a) * r)
      stage.controls.target.copy(c); stage.controls.update()
    },
  }
}
const nextFrame = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))
async function waitCamera() { for (let i = 0; i < 200 && (stage as any).tween; i++) await nextFrame() }
/** Swing the camera along the arc (±60°) and back, measuring frames a second. */
async function swayCamera(seconds = 10, range = 60) {
  stage.lookThroughPhoto(feetOf()); await waitCamera()
  const rig = orbitRig()
  const t0 = performance.now(); let frames = 0
  await new Promise<void>((done) => {
    const step = (now: number) => {
      const t = (now - t0) / 1000
      if (t > seconds) return done()
      rig.set(Math.sin(t / seconds * Math.PI * 2) * range)
      frames++
      if (frames % 15 === 0) note(`🎥 ${Math.round(frames / t)} frames a second`, 'ok')
      requestAnimationFrame(step)
    }
    requestAnimationFrame(step)
  })
  rig.set(0)
  note(`🎥 Done — ${Math.round(frames / seconds)} frames a second on your graphics card`, 'ok')
}
/** Build the room along the arc: step a few degrees, fix the gaps, step again — right side, then left. */
let orbitStop = false, orbiting = false
async function buildOrbit(range = 60, stepDeg = 5) {
  if (orbiting || !stage.hasDepthRoom || !stage.backdrop.depth) return
  orbiting = true; orbitStop = false
  const t0 = performance.now()
  try {
    stage.lookThroughPhoto(feetOf()); await waitCamera()
    const rig = orbitRig()
    for (const dir of [1, -1]) {
      for (let deg = stepDeg; deg <= range && !orbitStop; deg += stepDeg) {
        rig.set(dir * deg); await nextFrame()
        fillUi.note.textContent = `🌀 ${dir > 0 ? 'Right' : 'Left'} ${deg}° — checking for gaps…`
        await fillView(false, true)
      }
      if (orbitStop) break
      rig.set(0); await nextFrame()
    }
    fillUi.note.textContent = orbitStop ? 'Orbit build stopped' : `✓ Orbit built (±${range}°) in ${Math.round((performance.now() - t0) / 1000)}s — press Sway camera to see it`
  }
  finally { orbiting = false }
}
$('bdSway').onclick = () => { swayCamera() }
$('bdOrbit').onclick = () => { buildOrbit() }
;(window as any).__room = { buildOrbit, swayCamera, orbitRig, lookAtPhoto: async () => { stage.lookThroughPhoto(feetOf()); await waitCamera() } }
$('bdOrbitStop').onclick = () => { orbitStop = true }

// ---------- growing the room as you pan: FLUX.2 klein -> depth -> stitched in (no LaMa) ----------
const fillUi = { note: $('bdFillNote'), auto: $<HTMLInputElement>('bdAuto') }
let filling = false
const f32ToB64 = (a: Float32Array) => { const u = new Uint8Array(a.buffer, a.byteOffset, a.byteLength); let s = ''; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000)); return btoa(s) }
async function maskFromPng(url: string, w: number, h: number) {
  const im = new Image(); im.src = url; await im.decode()
  const c = document.createElement('canvas'); c.width = w; c.height = h
  const g = c.getContext('2d')!; g.drawImage(im, 0, 0, w, h)
  const d = g.getImageData(0, 0, w, h).data, m = new Uint8Array(w * h)
  for (let i = 0; i < m.length; i++) m[i] = d[i * 4]
  return m
}
async function applyPatch(name: string, index: number, meta: { w: number, h: number, focal: number, cam: number[] }) {
  const q = `name=${encodeURIComponent(name)}&i=${index}`, bust = `&t=${Date.now()}`
  const dep = await fetch(`/api/room/patch-file?${q}&f=f32${bust}`).then(r => r.arrayBuffer())
  const mask = await maskFromPng(`/api/room/patch-file?${q}&f=mask${bust}`, meta.w, meta.h)
  await stage.addRoomPatch(index, { image: `/api/room/patch-file?${q}&f=png${bust}`, depth: new Float32Array(dep), mask, ...meta })
}
async function loadPatches(name: string) {
  stage.clearRoomPatches()
  const r = await fetch(`/api/room/patches?name=${encodeURIComponent(name)}`).then(r => r.json()).catch(() => ({ patches: [] }))
  for (const p of r.patches || []) await applyPatch(name, p.index, p)
}
async function fillView(auto = false, quietIfNothing = false) {
  const name = ui.bgImage.value
  if (filling || !name || !stage.hasDepthRoom || !stage.backdrop.depth) return
  const cap = stage.captureRoomView()
  if (!cap) return
  if (cap.holes < 0.003) { if (!auto && !quietIfNothing) fillUi.note.textContent = 'Nothing to fill here — the room already covers this view'; return }
  filling = true
  const t0 = performance.now()
  const body = { name, image: cap.image.split(',')[1], mask: cap.mask.split(',')[1], depth: f32ToB64(cap.depth), w: cap.w, h: cap.h, focal: cap.focal, cam: cap.cam }
  const post = (b: object) => fetch(`/api/room/extend?name=${encodeURIComponent(name)}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(b) }).then(r => r.json()).catch(e => ({ error: String(e) }))
  try {
    fillUi.note.textContent = `🧩 Painting ${Math.round(cap.holes * 100)}% of this view with FLUX…`
    const final = await post({ ...body, flux: true })
    if (final.error) { fillUi.note.textContent = `Quick fill kept (FLUX: ${final.error})`; return }
    await applyPatch(name, final.index, final)
    fillUi.note.textContent = `✓ View filled in ${((performance.now() - t0) / 1000).toFixed(1)}s (FLUX ${final.seconds?.flux ?? '?'}s, depth ${final.seconds?.depth ?? '?'}s)`
  }
  finally { filling = false; lastFilledPose = poseKey() }
}
// ---------- ✨ AI-fix the view: after every move, FLUX fixes and sharpens the frame and shows it on top ----------
const aiFix = $<HTMLInputElement>('aiFix')
aiFix.checked = prefs.aiFix ?? false
const aiFixStr = $<HTMLInputElement>('aiFixStr'), aiFixStrv = $('aiFixStrv')
aiFixStr.value = String(prefs.aiFixStrength ?? 0.4); aiFixStrv.textContent = Number(aiFixStr.value).toFixed(2)
aiFixStr.oninput = () => { aiFixStrv.textContent = Number(aiFixStr.value).toFixed(2); prefs.aiFixStrength = Number(aiFixStr.value); savePrefs(); fixShownFor = '' }
aiFix.onchange = () => { prefs.aiFix = aiFix.checked; savePrefs(); if (!aiFix.checked) hideFixed() }
const fixedImg = document.createElement('img'); fixedImg.className = 'ai-fixed'; fixedImg.hidden = true
const fixedTag = document.createElement('div'); fixedTag.className = 'ai-fixed-tag'; fixedTag.hidden = true
$('viewport').append(fixedImg, fixedTag)
const camKey = () => stage.camera.position.toArray().concat(stage.controls.target.toArray(), [stage.persp.fov]).map(n => n.toFixed(4)).join(',')
let fixBusy = false, fixShownFor = '', fixMoved = 0, fixLastKey = ''
function hideFixed() { fixedImg.hidden = true; fixShownFor = '' }
function tag(text: string, on = true) { fixedTag.textContent = text; fixedTag.hidden = !on }
async function runFix() {
  const key = camKey()
  const shot = stage.snapshot(960) // exactly what you see (the window crop included, no characters' stand-ins)
  if (!shot) return
  const cap = { image: shot }
  fixBusy = true
  const t0 = performance.now()
  tag('✨ fixing this view…')
  try {
    const r = await fetch(`/api/room/fixframe?name=${encodeURIComponent(ui.bgImage.value)}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ image: cap.image.split(',')[1], denoise: Number(aiFixStr.value) }) }).then(r => r.json()).catch(e => ({ error: String(e) }))
    if (r.error) { tag(`AI fix failed: ${r.error}`); return }
    if (camKey() !== key) { tag('', false); return } // you moved while it worked: that result is for an old view
    fixedImg.src = `data:image/png;base64,${r.image}`; fixedImg.hidden = false; fixShownFor = key
    tag(`✨ AI-fixed in ${((performance.now() - t0) / 1000).toFixed(1)} s · move to go back to live 3D`)
  }
  finally { fixBusy = false }
}
window.setInterval(() => {
  const key = camKey()
  if (key !== fixLastKey) { fixLastKey = key; fixMoved = performance.now(); if (fixShownFor && key !== fixShownFor) { hideFixed(); tag('', false) } return }
  if (!aiFix.checked || fixBusy || !stage.backdrop.depth || !stage.hasDepthRoom || (stage as any).tween) return
  if (performance.now() - fixMoved > 600 && fixShownFor !== key) { fixShownFor = key; runFix() }
}, 200)

// ---------- remember the view you're looking through (so a reload puts you back exactly there) ----------
function restoreCamera(): boolean {
  const v = prefs.lastView
  if (!v || !Array.isArray(v.pos) || !Array.isArray(v.target)) return false
  stage.putCamera(v.pos, v.target, v.fov ?? 30)
  return true
}
let lastViewKey = ''
window.setInterval(() => {
  if ((stage as any).tween) return
  const p = stage.camera.position, t = stage.controls.target
  const v = { pos: [p.x, p.y, p.z].map(n => +n.toFixed(4)), target: [t.x, t.y, t.z].map(n => +n.toFixed(4)), fov: +stage.persp.fov.toFixed(2) }
  const k = JSON.stringify(v)
  if (k !== lastViewKey) { lastViewKey = k; prefs.lastView = v; savePrefs() }
}, 1000)

// ---------- cameras dropped in the scene ----------
const cams = { list: $('camList'), show: $<HTMLInputElement>('camShow') }
let cameras: StudioCamera[] = Array.isArray(prefs.cameras) ? prefs.cameras : []
let camSel = '', dropping = false, lookingAt = '', camMoveOpen = ''
function saveCams() { prefs.cameras = cameras; savePrefs() }
function drawCams() { stage.setCameraMarkers(cameras.filter(c => c.id !== lookingAt), camSel) }
function renderCams() {
  cams.list.innerHTML = cameras.length ? '' : '<li class="empty">No cameras yet — drop one on the floor or add this view</li>'
  cameras.forEach((c, i) => {
    const li = document.createElement('li')
    li.className = c.id === camSel ? 'on' : ''
    li.innerHTML = `<span class="nm" title="Double-click to rename">${i + 1}. ${c.name.replace(/</g, '&lt;')}</span><button class="ghost" data-a="look" title="Look through this camera">👁</button><button class="ghost${camMoveOpen === c.id ? ' on' : ''}" data-a="move" title="Camera move from this camera (CamTrol + Z-Image + Nano)">🎥</button><button class="ghost" data-a="here" title="Move this camera to the view you're looking through now">⤓</button><button class="ghost" data-a="del" title="Delete this camera">✕</button>`
    if (camMoveOpen === c.id) li.append(camMovePanel(c))
    li.onclick = (e) => {
      if ((e.target as HTMLElement).closest('.cam-move')) return
      const a = (e.target as HTMLElement).dataset.a
      if (a === 'move') { camMoveOpen = camMoveOpen === c.id ? '' : c.id; renderCams(); return }
      if (a === 'del') { cameras = cameras.filter(x => x.id !== c.id); if (camSel === c.id) camSel = ''; saveCams(); renderCams(); drawCams(); return }
      if (a === 'here') { Object.assign(c, stage.viewAsCamera()); camSel = c.id; lookingAt = c.id; saveCams(); renderCams(); drawCams(); note(`${c.name} moved to this view`, 'ok'); return }
      lookThrough(c)
    }
    const nm = li.querySelector<HTMLElement>('.nm')!
    nm.ondblclick = (e) => {
      e.stopPropagation()
      const name = prompt('Camera name', c.name)
      if (name && name.trim()) { c.name = name.trim(); saveCams(); renderCams() }
    }
    cams.list.appendChild(li)
  })
}
// ---------- 🎯 click the end spot · ✈ fly the camera with the keyboard (both feed the same camera-move pipeline) ----------
let spotPick: ((p: { u: number, v: number } | null) => void) | null = null
function pickSpot(): Promise<{ u: number, v: number } | null> {
  spotPick?.(null)
  ui.viewport.classList.add('picking')
  note('🎯 Click on the stage where the camera should end up (Esc cancels)', 'ok')
  return new Promise(r => { spotPick = r })
}
type FlyPath = { t: number[], px: number[], py: number[], pz: number[], yaw: number[], pitch: number[], roll: number[] }
let flying = false
/** Fly the stage camera with the keyboard and record the path. Resolves with the path (relative to where you started,
 *  in units of the distance to what you were looking at) and puts the camera back where it started, or null if cancelled. */
function flyCamera(): Promise<FlyPath | null> {
  if (flying) return Promise.resolve(null)
  flying = true
  const cam = stage.camera, p0 = cam.position.clone(), q0 = cam.quaternion.clone(), t0 = stage.controls.target.clone(), fov = stage.persp.fov
  const ref = Math.max(0.3, p0.distanceTo(t0)), qInv = q0.clone().invert()
  stage.controls.enabled = false; stage.freeFly = true
  const keys = new Set<string>(), rec: { t: number, p: Vector3, q: Quaternion }[] = []
  const bar = document.createElement('div'); bar.className = 'fly-bar'
  bar.innerHTML = `<b>✈ Flying the camera</b> <span>W/S forward · A/D sideways · R/F up/down · ←/→ turn · ↑/↓ look up/down · Q/E roll · Shift faster</span> <span class="fly-t">0.0 s</span> <b>Enter</b> done · <b>Esc</b> cancel`
  ui.viewport.append(bar)
  const MOVE = new Set(['w', 's', 'a', 'd', 'r', 'f', 'q', 'e', 'arrowleft', 'arrowright', 'arrowup', 'arrowdown', 'shift'])
  return new Promise((done) => {
    let last = performance.now(), raf = 0, started = -1
    const finish = (ok: boolean) => {
      cancelAnimationFrame(raf); window.removeEventListener('keydown', kd, true); window.removeEventListener('keyup', ku, true); bar.remove()
      stage.freeFly = false; stage.controls.enabled = true; flying = false
      cam.up.set(0, 1, 0); stage.putCamera([p0.x, p0.y, p0.z], [t0.x, t0.y, t0.z], fov); cam.quaternion.copy(q0)
      if (!ok || rec.length < 3) { if (ok) note('Nothing was flown — hold a key (W, A, S, D…) to move the camera', 'err'); done(null); return }
      const T = rec[rec.length - 1].t - rec[0].t || 1, n = Math.min(41, rec.length), path: FlyPath = { t: [], px: [], py: [], pz: [], yaw: [], pitch: [], roll: [] }
      for (let i = 0; i < n; i++) {   // evenly in time
        const want = rec[0].t + T * i / (n - 1)
        const s = rec.find(r => r.t >= want - 1e-6) ?? rec[rec.length - 1]
        const lp = s.p.clone().sub(p0).applyQuaternion(qInv).divideScalar(ref)
        const e = new Euler().setFromQuaternion(qInv.clone().multiply(s.q), 'YXZ'), deg = 180 / Math.PI
        path.t.push(+(i / (n - 1)).toFixed(4)); path.px.push(+lp.x.toFixed(4)); path.py.push(+lp.y.toFixed(4)); path.pz.push(+lp.z.toFixed(4))
        path.yaw.push(+(e.y * deg).toFixed(2)); path.pitch.push(+(e.x * deg).toFixed(2)); path.roll.push(+(e.z * deg).toFixed(2))
      }
      done(path)
    }
    const kd = (e: KeyboardEvent) => {
      const k = e.key.toLowerCase()
      if (k === 'enter') finish(true)
      else if (k === 'escape') finish(false)
      else if (MOVE.has(k)) keys.add(k)
      else return
      e.preventDefault(); e.stopImmediatePropagation()
    }
    const ku = (e: KeyboardEvent) => { const k = e.key.toLowerCase(); if (MOVE.has(k)) { keys.delete(k); e.preventDefault(); e.stopImmediatePropagation() } }
    window.addEventListener('keydown', kd, true); window.addEventListener('keyup', ku, true)
    const step = () => {
      const now = performance.now(), dt = Math.min(0.05, (now - last) / 1000); last = now
      const fast = keys.has('shift') ? 2.5 : 1, mv = ref * 0.35 * fast * dt, rt = (35 * Math.PI / 180) * fast * dt
      const k = (a: string) => (keys.has(a) ? 1 : 0)
      const moving = [...keys].some(x => x !== 'shift')
      if (moving) {
        cam.translateZ((k('s') - k('w')) * mv); cam.translateX((k('d') - k('a')) * mv); cam.translateY((k('r') - k('f')) * mv)
        cam.rotateY((k('arrowleft') - k('arrowright')) * rt); cam.rotateX((k('arrowup') - k('arrowdown')) * rt); cam.rotateZ((k('q') - k('e')) * rt)
        if (started < 0) { started = now; rec.push({ t: 0, p: p0.clone(), q: q0.clone() }) }
      }
      if (started >= 0) { rec.push({ t: (now - started) / 1000, p: cam.position.clone(), q: cam.quaternion.clone() }); bar.querySelector('.fly-t')!.textContent = `${((now - started) / 1000).toFixed(1)} s` }
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
  })
}
// ▭ things to add on purpose: drag a box on the stage, say what goes in it
type AddBox = { what: string, box: [number, number, number, number] }
let cbgAdds: AddBox[] = []
function pickBox(): Promise<[number, number, number, number] | null> {
  return new Promise((done) => {
    const vp = ui.viewport, r = vp.getBoundingClientRect()
    const shield = document.createElement('div'); shield.className = 'box-shield'
    const rect = document.createElement('div'); rect.className = 'box-draw'; rect.hidden = true
    shield.append(rect); vp.append(shield)
    note('▭ Drag a box on the stage where it should go (Esc cancels)', 'ok')
    let x0 = 0, y0 = 0
    const at = (e: PointerEvent) => [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))]
    const show = (a: number[], b: number[]) => Object.assign(rect.style, { left: `${Math.min(a[0], b[0]) * 100}%`, top: `${Math.min(a[1], b[1]) * 100}%`,
      width: `${Math.abs(b[0] - a[0]) * 100}%`, height: `${Math.abs(b[1] - a[1]) * 100}%` })
    const end = (v: [number, number, number, number] | null) => { shield.remove(); window.removeEventListener('keydown', esc, true); done(v) }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopImmediatePropagation(); end(null) } }
    window.addEventListener('keydown', esc, true)
    shield.onpointerdown = (e) => { shield.setPointerCapture(e.pointerId); [x0, y0] = at(e); rect.hidden = false; show([x0, y0], [x0, y0]) }
    shield.onpointermove = (e) => { if (!rect.hidden) show([x0, y0], at(e)) }
    shield.onpointerup = (e) => {
      const [x1, y1] = at(e)
      if (Math.abs(x1 - x0) < 0.02 || Math.abs(y1 - y0) < 0.02) { note('Drag a bigger box', 'err'); end(null); return }
      end([Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)])
    }
  })
}
function renderAdds() {
  $('cbgAddList').innerHTML = cbgAdds.map((a, i) => `<span class="add-chip">${a.what.replace(/[<&]/g, '')} <button class="icon" data-i="${i}" title="Don't add this">✕</button></span>`).join('')
  let layer = document.getElementById('addBoxes')
  if (!layer) { layer = document.createElement('div'); layer.id = 'addBoxes'; layer.className = 'add-boxes'; ui.viewport.append(layer) }
  layer.innerHTML = cbgAdds.map(a => `<div class="add-box" style="left:${a.box[0] * 100}%;top:${a.box[1] * 100}%;width:${(a.box[2] - a.box[0]) * 100}%;height:${(a.box[3] - a.box[1]) * 100}%"><span>${a.what.replace(/[<&]/g, '')}</span></div>`).join('')
}
$('cbgAdd').onclick = async () => {
  const box = await pickBox(); if (!box) return
  const what = prompt('What should go in that box? (e.g. a potted plant, a floor lamp, a cat sleeping)')?.trim()
  if (!what) return
  cbgAdds.push({ what, box }); renderAdds()
  note(`▭ ${what} will be painted into that box on the next camera move`, 'ok')
}
$('cbgAddList').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest<HTMLElement>('button[data-i]'); if (!b) return
  cbgAdds.splice(Number(b.dataset.i), 1); renderAdds()
})

/** Frame the shot from where the camera is now and start the move (a list move, a clicked spot or a flown path). */
async function startCameraMove(how: { move?: string, target?: [number, number], path?: FlyPath }, opts: { scale: string, seconds: string, engine?: string, label: string, toSeq?: boolean }) {
  stage.backdrop.depth = false; stage.setDepth(null)
  await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))
  const cap = stage.captureBackdropView(1280)
  if (!cap) { note('Put the backdrop in view first (not Ortho or Flat), framed the way you want the shot', 'err'); return }
  if (opts.toSeq) cbgToSeq = seq.time
  const move = how.move ?? (how.target ? 'click spot' : 'flown path')
  const adds = cbgAdds.slice()
  const ok = await cbgStart('/api/bg/move', { image: cap.image.split(',')[1], move, target: how.target, path: how.path, adds, engine: how.move ? opts.engine ?? 'fast' : 'fast',
    prompt: $<HTMLTextAreaElement>('cbgPrompt').value, scale: opts.scale, seconds: opts.seconds })
  if (ok) { note(`🎥 Making ${opts.label}${adds.length ? ` with ${adds.map(x => x.what).join(', ')}` : ''}… (progress in Backdrop → Create background)`, 'ok'); cbgAdds = []; renderAdds() }
}
window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && spotPick) { ui.viewport.classList.remove('picking'); const f = spotPick; spotPick = null; f(null); note('Cancelled', 'ok') } }, true)

// 🎥 a camera move from a saved camera: the same pipeline as Create background ③ (Depth Pro 2 point cloud ->
// Z-Image Turbo paints only the last view -> Open-Frame-gen Nano makes the frames between), picked from a dropdown.
// The finished clip goes onto the sequencer's video row at the playhead.
function camMovePanel(c: StudioCamera) {
  const box = document.createElement('div'); box.className = 'cam-move'
  const groups = new Map<string, CamMove[]>()
  for (const m of cbgMoves) groups.set(m.group, [...(groups.get(m.group) ?? []), m])
  const opts = [...groups].map(([g, ms]) => `<optgroup label="${g}">${ms.map(m => `<option value="${m.id}"${m.id === (c as any).move ? ' selected' : ''}>${m.label.replace(/</g, '&lt;')}</option>`).join('')}</optgroup>`).join('')
  box.innerHTML = `<select class="cm-move" title="Camera motion">${opts || '<option value="pan_left">Pan Left</option>'}<option value="__own">✏️ Your own…</option></select>
    <input class="cm-own" type="text" placeholder="e.g. zoom in then pan left + tilt up" hidden />
    <div class="row gap"><select class="cm-scale" title="How far the camera goes"><option value="0.5">Small</option><option value="1" selected>Medium</option><option value="1.6">Large</option></select>
    <select class="cm-secs" title="Length"><option value="3">3 s</option><option value="4" selected>4 s</option><option value="6">6 s</option><option value="8">8 s</option></select>
    <button class="primary cm-go">Make move</button></div>
    <div class="row gap"><button class="ghost cm-spot" title="Click on the stage where this camera's move should end">🎯 Click end spot</button><button class="ghost cm-fly" title="Fly this camera with the keyboard; the move follows your path">✈ Fly it</button></div>
    <p class="hint">~2 min on an 8 GB GPU. The clip lands on the sequencer's 🎬 Video row at the playhead.</p>`
  const sel = box.querySelector<HTMLSelectElement>('.cm-move')!, own = box.querySelector<HTMLInputElement>('.cm-own')!
  sel.onchange = () => { own.hidden = sel.value !== '__own'; (c as any).move = sel.value; saveCams(); if (!own.hidden) own.focus() }
  own.onkeydown = (e) => e.stopPropagation()
  box.querySelector<HTMLButtonElement>('.cm-go')!.onclick = async () => {
    const move = sel.value === '__own' ? own.value.trim() : sel.value
    if (!move) return note('Write the camera motion first, e.g. zoom in then pan left', 'err')
    if (sel.value === '__own' && !customOk(move)) return note('Use words like zoom in, pan left, tilt up, truck right, pedestal up, roll cw, rotate cw, joined with "then" or "+"', 'err')
    await settleOn(c)
    await startCameraMove({ move }, { ...camOpts(), label: `${sel.value === '__own' ? move : sel.selectedOptions[0]?.textContent} from ${c.name}`, toSeq: true })
  }
  const camOpts = () => ({ scale: box.querySelector<HTMLSelectElement>('.cm-scale')!.value, seconds: box.querySelector<HTMLSelectElement>('.cm-secs')!.value })
  box.querySelector<HTMLButtonElement>('.cm-spot')!.onclick = async () => {
    await settleOn(c)
    const at = await pickSpot(); if (!at) return
    await startCameraMove({ target: [at.u, at.v] }, { ...camOpts(), label: `a move to the spot you clicked, from ${c.name}`, toSeq: true })
  }
  box.querySelector<HTMLButtonElement>('.cm-fly')!.onclick = async () => {
    await settleOn(c)
    const path = await flyCamera(); if (!path) return
    await settleOn(c)
    await startCameraMove({ path }, { ...camOpts(), label: `your flown path from ${c.name}`, toSeq: true })
  }
  return box
}
async function settleOn(c: StudioCamera) {
  lookThrough(c)
  for (let i = 0; i < 40 && (stage as any).tween; i++) await new Promise(r => setTimeout(r, 50))   // let the view settle on the camera
}
function lookThrough(c: StudioCamera) {
  camSel = c.id; lookingAt = c.id
  stage.lookThroughCamera(c); renderCams(); drawCams()
  lastLookPose = ''
  note(`Looking through ${c.name}`, 'ok')
}
function addCamera(v: { pos: [number, number, number], target: [number, number, number], fov: number }) {
  const c: StudioCamera = { id: Math.random().toString(36).slice(2, 9), name: `Camera ${cameras.length + 1}`, ...v }
  cameras.push(c); camSel = c.id; saveCams(); renderCams(); drawCams()
  return c
}
$('camAdd').onclick = () => { const c = addCamera(stage.viewAsCamera()); lookingAt = c.id; drawCams(); note(`${c.name} saved — this view`, 'ok') }
$('camDrop').onclick = () => {
  dropping = !dropping
  $('viewport').classList.toggle('dropping', dropping)
  note(dropping ? '📍 Click a spot on the floor to drop a camera there' : 'Camera drop cancelled', 'ok')
}
cams.show.onchange = () => stage.showCameraMarkers(cams.show.checked)
stage.onViewClick = (x, y) => {
  if (spotPick) {   // 🎯 where the camera move should end up
    const r = ui.viewport.getBoundingClientRect()
    const u = (x - r.left) / r.width, v = (y - r.top) / r.height
    let m = document.getElementById('spotMark')
    if (!m) { m = document.createElement('div'); m.id = 'spotMark'; m.className = 'spot-mark'; ui.viewport.append(m) }
    m.style.left = `${u * 100}%`; m.style.top = `${v * 100}%`; m.hidden = false
    window.setTimeout(() => { m!.hidden = true }, 6000)
    ui.viewport.classList.remove('picking')
    const f = spotPick; spotPick = null; f({ u, v })
    return true
  }
  if (dropping) {
    const p = stage.floorAt(x, y)
    if (!p) { note('Click on the floor to drop the camera', 'err'); return true }
    dropping = false; $('viewport').classList.remove('dropping')
    const scale = active?.cfg.scale ?? 1
    const aim = active ? active.vrm.scene.position.clone().setY(0.9 * scale) : stage.controls.target.clone()
    const eye = 1.45 * scale
    const c = addCamera({ pos: [+p.x.toFixed(3), +eye.toFixed(3), +p.z.toFixed(3)], target: [+aim.x.toFixed(3), +aim.y.toFixed(3), +aim.z.toFixed(3)], fov: stage.persp.fov })
    note(`📍 ${c.name} dropped — click it (or 👁 in the list) to look through it`, 'ok')
    return true
  }
  const id = stage.cameraAt(x, y)
  if (id) { const c = cameras.find(k => k.id === id); if (c) lookThrough(c); return true }
  return false
}
// once you move away from the camera you were looking through, show its marker again
let lastLookPose = ''
window.setInterval(() => {
  if (!lookingAt) return
  const k = stage.camera.position.toArray().map(n => n.toFixed(2)).join(',')
  if ((stage as any).tween) { lastLookPose = ''; return }
  if (!lastLookPose) { lastLookPose = k; return }
  if (k !== lastLookPose) { lookingAt = ''; lastLookPose = ''; drawCams() }
}, 300)
window.addEventListener('keydown', (e) => {
  if (!e.shiftKey || e.ctrlKey || e.altKey || !/^Digit[1-9]$/.test(e.code)) return
  const t = e.target as HTMLElement
  if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return
  const c = cameras[Number(e.code.slice(5)) - 1]
  if (c) { e.preventDefault(); lookThrough(c) }
})
renderCams(); drawCams()

$('bdFill').onclick = () => fillView()
$('bdReset').onclick = async () => {
  const name = ui.bgImage.value; if (!name) return
  await fetch(`/api/room/patches?name=${encodeURIComponent(name)}`, { method: 'DELETE' })
  stage.clearRoomPatches(); fillUi.note.textContent = 'Added pieces removed'
}
// auto: when the camera has been still for a moment and the view has gaps, fill them
const poseKey = () => stage.camera.position.toArray().concat(stage.controls.target.toArray()).map(n => n.toFixed(3)).join(',')
let lastPose = '', lastMove = 0, lastFilledPose = ''
let lastMovingCheck = 0
window.setInterval(() => {
  const k = poseKey()
  if (k !== lastPose) {
    lastPose = k; lastMove = performance.now()
    // still moving but the gap is getting big: fill now, in steps, so each fill still sees plenty of the room
    if (fillUi.auto.checked && !filling && !orbiting && stage.backdrop.depth && stage.hasDepthRoom && performance.now() - lastMovingCheck > 900) {
      lastMovingCheck = performance.now()
      const cap = stage.captureRoomView(320)
      if (cap && cap.holes > 0.12) { lastFilledPose = k; fillView(true) }
    }
    return
  }
  if (!fillUi.auto.checked || filling || orbiting || !stage.backdrop.depth || !stage.hasDepthRoom) return
  if (performance.now() - lastMove > 1200 && k !== lastFilledPose) { lastFilledPose = k; fillView(true) }
}, 300)
$('bdSync').onclick = () => { stage.syncFloor(); showBackdropPlacement(); note('Picture floor lined up with this view', 'ok') }

/** Colour behind everything (independent of the backdrop image). */
function setBg(value: string) {
  stage.setBackground(value === 'transparent' ? { mode: 'transparent' } : { mode: 'color', color: value })
  segOn(ui.bgs, ui.bgs.querySelector(`[data-bg="${value}"]`))
  prefs.bg = value; savePrefs()
}
async function setBackdropImage(name: string) {
  try { await stage.setBackdropImage(name ? `/api/backdrop/${encodeURIComponent(name)}` : null) }
  catch { note('Couldn’t load that backdrop image', 'err'); return }
  ui.bgImage.value = name
  prefs.bgImage = name; savePrefs()
  const room = name ? await fetch(`/api/panoroom?name=${encodeURIComponent(name)}`).then(r => r.json()).catch(() => null) : null
  stage.setPanoRoom(room && !room.none ? room : null)
  const im = (stage.backdropObject?.material as any)?.map?.image as { width: number, height: number } | undefined
  if (im?.width && Math.abs(im.width / im.height - 2) < 0.02 && stage.backdrop.pano === undefined) { stage.backdrop.pano = true; stage.placeBackdrop({}) }
  stage.setDepth(null)
  if (name && stage.backdrop.depth) { if (await loadViewRoom(name)) { if (!restoreCamera()) stage.lookThroughPhoto() } else stage.backdrop.depth = false }
  showBackdropPlacement()
}
async function listBackdrops() {
  const r = await fetch('/api/backdrops').then(r => r.json()).catch(() => ({ items: [] }))
  ui.bgImage.innerHTML = '<option value="">— no image —</option>'
  for (const b of r.items as { name: string }[]) ui.bgImage.add(new Option(b.name, b.name))
}
async function uploadBackdrop(file: File) {
  note(`Uploading ${file.name}…`)
  const r = await fetch(`/api/backdrop?name=${encodeURIComponent(file.name)}`, { method: 'POST', body: file }).then(r => r.json()).catch(() => null) as { ok?: boolean, name?: string, error?: string } | null
  if (!r?.ok || !r.name) return note(`Couldn't use ${file.name}: ${r?.error || 'upload failed'}`, 'err')
  await listBackdrops()
  await setBackdropImage(r.name)
  bd.head.scrollIntoView({ behavior: 'smooth', block: 'start' })
  note(`Backdrop: ${r.name} — click it on the stage and drag to move it`, 'ok')
}
// ✨ backdrop from a description, through the ComfyUI bridge
$('bdComfy').onclick = async () => {
  const box = $('bdGen'); box.hidden = !box.hidden
  if (box.hidden) return
  const sel = $<HTMLSelectElement>('bdWorkflow')
  const r = await fetch('/api/comfy/workflows').then(r => r.json()).catch(() => ({ items: [] }))
  sel.innerHTML = r.items.map((w: any) => `<option>${w.name.replace(/[<&]/g, '')}</option>`).join('') || '<option value="">(add a workflow in ⚙ Settings → ComfyUI)</option>'
}
$('bdGo').onclick = async () => {
  const wf = $<HTMLSelectElement>('bdWorkflow').value, prompt = $<HTMLTextAreaElement>('bdPrompt').value.trim(), msg = $('bdGenNote')
  if (!wf) { msg.textContent = 'Add a ComfyUI workflow first: ⚙ Settings → 🧩 ComfyUI'; return }
  if (!prompt) { msg.textContent = 'Describe the backdrop first'; return }
  const btn = $<HTMLButtonElement>('bdGo'); btn.disabled = true
  const t0 = Date.now(); const tick = window.setInterval(() => { msg.textContent = `ComfyUI is painting… ${Math.round((Date.now() - t0) / 1000)}s` }, 500)
  const r = await fetch('/api/comfy/run', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ url: settings.comfy.url, workflow: wf, prompt, target: 'backdrop', width: 1344, height: 768 }) }).then(r => r.json()).catch(() => null)
  clearInterval(tick); btn.disabled = false
  const made = r?.saved?.find((x: any) => x.kind === 'backdrop')
  if (!made) { msg.textContent = `✗ ${r?.error ?? 'no image came back'}`; return }
  await listBackdrops(); await setBackdropImage(made.name)
  msg.textContent = `✓ made in ${r.seconds}s — it's your backdrop now (Shift+Space to frame it)`
}
// ---------- 🪄 Create background: picture -> 2K 360° panorama -> camera move (CamTrol + Wan 1.3B) ----------
// every CamTrol camera motion (ai/camtrol_moves.json): type to search, ↑/↓ + Enter to pick, or type your own
// ("zoom in then pan left + tilt up": "then" = one after another, "+" / "and" = together)
type CamMove = { id: string, label: string, also?: string, group: string }
let cbgMove = prefs.cbgMove || 'pan_left', cbgMoveLabel = prefs.cbgMoveLabel || 'Pan Left', cbgMoves: CamMove[] = [], cbgAct = 0
const PRIMS = ['zoom in', 'zoom out', 'pan left', 'pan right', 'tilt up', 'tilt down', 'truck left', 'truck right', 'pedestal up', 'pedestal down',
  'roll cw', 'roll acw', 'rotate cw', 'rotate acw', 'push in', 'pull out', 'crane up', 'crane down', 'slide left', 'slide right', 'arc left', 'arc right', 'orbit left', 'orbit right']
const customOk = (q: string) => q.toLowerCase().split(/\s*(?:\bthen\b|>|->|→)\s*/).every(part =>
  part.split(/\s*(?:\+|,|&|\band\b)\s*/).every(bit => !bit.trim() || PRIMS.includes(bit.trim().replace(/\s+/g, ' '))))
const cbgSearch = $<HTMLInputElement>('cbgMoveSearch'), cbgList = $('cbgMoveList')
fetch('/api/bg/motions').then(r => r.json()).then(c => {
  cbgMoves = (c.groups as any[]).flatMap(g => g.moves.map((m: any) => ({ id: m.id, label: m.label, also: m.also, group: g.name, preview: m.preview })))
  if (camMoveOpen) renderCams()
}).catch(() => {})
function cbgPicked(id: string, label: string) {
  cbgMove = id; cbgMoveLabel = label; prefs.cbgMove = id; prefs.cbgMoveLabel = label; savePrefs()
  $('cbgMovePicked').innerHTML = `Camera motion: <b>${label.replace(/[<&]/g, '')}</b>`
  cbgSearch.value = ''; cbgList.hidden = true; cbgPreview(null); cbgSearch.blur()
}
function cbgRender() {
  const q = cbgSearch.value.trim().toLowerCase()
  const words = q.split(/\s+/).filter(Boolean)
  const hits = cbgMoves.filter(m => words.every(w => `${m.label} ${m.also || ''} ${m.group}`.toLowerCase().includes(w)))
  const custom = q && !hits.some(m => m.label.toLowerCase() === q) && customOk(q) ? [{ id: q, label: q, group: 'Your own motion' }] : []
  const rows = [...custom, ...hits]; cbgAct = Math.min(cbgAct, Math.max(0, rows.length - 1))
  let html = '', grp = ''
  rows.forEach((m, i) => {
    if (m.group !== grp) { grp = m.group; html += `<div class="grp">${grp}</div>` }
    html += `<div class="opt${i === cbgAct ? ' act' : ''}" data-i="${i}" role="option"${(m as any).preview ? ` data-prev="${(m as any).preview}"` : ''}>${m.label.replace(/[<&]/g, '')}${m.id === cbgMove ? '<small>✓ picked</small>' : ''}</div>`
  })
  cbgList.innerHTML = html || `<div class="empty">No motion called that. Try words like zoom in, pan left, tilt up, truck right, pedestal up, roll cw, rotate cw, joined with "then" or "+".</div>`
  cbgList.hidden = false
  ;(cbgList as any)._rows = rows
  cbgList.querySelector('.act')?.scrollIntoView({ block: 'nearest' })
  cbgPreview(cbgList.querySelector<HTMLElement>('.act'))
}
// CamTrol's own preview clip of the motion you're on (played from their project page)
function cbgPreview(o: HTMLElement | null) {
  const pv = $<HTMLVideoElement>('cbgPreview'), src = o?.dataset.prev
  if (!src || cbgList.hidden) { pv.hidden = true; pv.removeAttribute('src'); return }
  if (pv.getAttribute('src') !== src) { pv.src = src; pv.play().catch(() => {}) }
  pv.hidden = false
}
cbgList.addEventListener('mouseover', (e) => cbgPreview((e.target as HTMLElement).closest<HTMLElement>('.opt')))
cbgSearch.addEventListener('focus', cbgRender)
cbgSearch.addEventListener('input', () => { cbgAct = 0; cbgRender() })
cbgSearch.addEventListener('keydown', (e) => {
  const rows = (cbgList as any)._rows as CamMove[] | undefined
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { cbgAct += e.key === 'ArrowDown' ? 1 : -1; cbgAct = Math.max(0, cbgAct); cbgRender(); e.preventDefault() }
  else if (e.key === 'Enter' && rows?.[cbgAct]) { cbgPicked(rows[cbgAct].id, rows[cbgAct].label); e.preventDefault() }
  else if (e.key === 'Escape') { cbgList.hidden = true; cbgSearch.blur() }
  e.stopPropagation()   // typing here mustn't trigger the studio's shortcuts
})
cbgList.addEventListener('mousedown', (e) => {
  const o = (e.target as HTMLElement).closest<HTMLElement>('.opt'); if (!o) return
  const m = ((cbgList as any)._rows as CamMove[])[Number(o.dataset.i)]; e.preventDefault(); cbgPicked(m.id, m.label)
})
cbgSearch.addEventListener('blur', () => window.setTimeout(() => { cbgList.hidden = true; cbgPreview(null) }, 150))
$('cbgMovePicked').innerHTML = `Camera motion: <b>${cbgMoveLabel.replace(/[<&]/g, '')}</b>`
async function cbgStart(path: string, body: Record<string, unknown>) {
  const r = await fetch(path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }).then(r => r.json()).catch(e => ({ error: String(e) }))
  if (r.error) { note(r.error, 'err'); cbgToSeq = null; return false }
  cbgMine = true; cbgPoll(); return true
}
$('cbgImage').onclick = () => cbgStart('/api/bg/image', { prompt: $<HTMLTextAreaElement>('cbgPrompt').value })
$('cbgPano').onclick = () => {
  if (!ui.bgImage.value) return note('Pick or make a picture first (step ①)', 'err')
  cbgStart('/api/bg/pano', { name: ui.bgImage.value, prompt: $<HTMLTextAreaElement>('cbgPrompt').value })
}
const cbgOpts = () => ({ scale: $<HTMLSelectElement>('cbgScale').value, seconds: $<HTMLSelectElement>('cbgSeconds').value, engine: $<HTMLSelectElement>('cbgEngine').value })
$('cbgGo').onclick = () => startCameraMove({ move: cbgMove }, { ...cbgOpts(), label: cbgMoveLabel })
$('cbgSpot').onclick = async () => {
  const at = await pickSpot(); if (!at) return
  startCameraMove({ target: [at.u, at.v] }, { ...cbgOpts(), label: 'a move to the spot you clicked' })
}
$('cbgFly').onclick = async () => {
  const path = await flyCamera(); if (!path) return
  startCameraMove({ path }, { ...cbgOpts(), label: 'your flown path' })
}
let cbgTimer = 0, cbgSeen = '', cbgMine = false, cbgToSeq: number | null = null   // a 🎥 camera's move: put the clip on the sequencer here   // only apply results of jobs started from this page
async function cbgClips() {
  const r = await fetch('/api/bg/moves').then(r => r.json()).catch(() => ({ items: [] }))
  $('cbgClips').innerHTML = (r.items as string[]).slice(0, 4).map(f => `<video src="/api/bg/file?f=${encodeURIComponent(f)}" data-name="${f.replace(/"/g, '')}" draggable="true" controls loop muted playsinline title="${f.replace(/"/g, '')} · drag onto the sequencer"></video>`).join('')
}
// drag a finished camera move onto the sequencer's timeline
$('cbgClips').addEventListener('dragstart', (e) => {
  const v = (e.target as HTMLElement).closest<HTMLVideoElement>('video'); if (!v || !e.dataTransfer) return
  e.dataTransfer.setData('application/x-motion-video', JSON.stringify({ url: v.getAttribute('src'), name: v.dataset.name || 'camera move' }))
  e.dataTransfer.effectAllowed = 'copy'
})
async function cbgPoll() {
  clearTimeout(cbgTimer)
  const j = await fetch('/api/bg/job').then(r => r.json()).catch(() => ({ none: true }))
  const busy = !j.none && !j.done
  for (const id of ['cbgImage', 'cbgPano', 'cbgGo']) $<HTMLButtonElement>(id).disabled = busy
  const box = $('cbgJob')
  if (j.none) { box.textContent = ''; return }
  const secs = Math.round(((j.done ? 0 : Date.now()) - j.started) / 1000)
  if (busy) {
    box.innerHTML = `<b>${j.title}…</b> ${j.stepN ? `step ${j.stepN} of ${j.steps}: ` : ''}${j.step} · ${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, '0')}` +
      (j.steps ? `<progress max="${j.steps}" value="${(j.stepN || 1) - 1}"></progress>` : '')
    cbgTimer = window.setTimeout(cbgPoll, 2000); return
  }
  const key = `${j.started}`
  if (j.error) { box.textContent = `✗ ${j.title} stopped: ${j.error}`; if (cbgMine) note(`Camera move stopped: ${j.error}`, 'err'); cbgToSeq = null; return }
  box.textContent = `✓ ${j.title.replace('Making', 'Made')} in ${j.seconds ?? '?'}s`
  if (cbgSeen === key || !cbgMine) return
  cbgSeen = key; cbgMine = false
  if (j.backdrop) { await listBackdrops(); await setBackdropImage(j.backdrop) }
  if (j.video) {
    cbgClips()
    if (cbgToSeq != null) { const at = cbgToSeq; cbgToSeq = null; seq.onDropVideo?.({ url: `/api/bg/file?f=${encodeURIComponent(j.video)}`, name: j.video }, at) }
  }
}
$('cbg').addEventListener('toggle', () => { if (($('cbg') as HTMLDetailsElement).open) { cbgPoll(); cbgClips() } })

ui.bgs.addEventListener('click', (e) => { const b = (e.target as HTMLElement).closest<HTMLElement>('[data-bg]'); if (b) setBg(b.dataset.bg!) })
ui.bgColor.oninput = () => setBg(ui.bgColor.value)
ui.bgImage.onchange = () => setBackdropImage(ui.bgImage.value)
ui.bgUpload.onclick = () => ui.bgFile.click()
document.getElementById('topBackdrop')!.onclick = () => ui.bgFile.click()
ui.bgFile.onchange = () => { const f = ui.bgFile.files?.[0]; ui.bgFile.value = ''; if (f) uploadBackdrop(f) }

// ---------- read-along ----------
const ra = {
  show: $<HTMLInputElement>('raShow'), names: $<HTMLInputElement>('raNames'), size: $<HTMLInputElement>('raSize'), sizev: $('raSizev'),
  pos: $('raPos'), pop: $('raPop'), top: $('topReadAlong'), box: $('ra'),
}
function applyReadAlong() {
  const p = prefs.readAlong ??= { show: true, names: true, size: 30, pos: 'bottom' }
  ra.show.checked = p.show; ra.names.checked = p.names; ra.size.value = String(p.size); ra.sizev.textContent = `${p.size}px`
  ra.box.hidden = !p.show; ra.top.classList.toggle('on', p.show)
  ra.box.classList.toggle('top', p.pos === 'top')
  segOn(ra.pos, ra.pos.querySelector(`[data-pos="${p.pos}"]`))
  if (p.free) Object.assign(ra.box.style, { left: `${p.free.x}%`, top: `${p.free.y}%`, bottom: 'auto', transform: 'translate(-50%, -50%)' })
  else Object.assign(ra.box.style, { left: '', top: '', bottom: '', transform: '' })
  readAlong.setStyle(p.size, p.names)
  captionBus.postMessage({ type: 'style', size: p.size, names: p.names })
  savePrefs()
}
ra.show.onchange = () => { prefs.readAlong.show = ra.show.checked; applyReadAlong() }
ra.top.onclick = () => { prefs.readAlong.show = !prefs.readAlong.show; applyReadAlong() }
ra.names.onchange = () => { prefs.readAlong.names = ra.names.checked; applyReadAlong() }
ra.size.oninput = () => { prefs.readAlong.size = Number(ra.size.value); applyReadAlong() }
ra.pos.addEventListener('click', (e) => { const b = (e.target as HTMLElement).closest<HTMLElement>('[data-pos]'); if (!b) return; prefs.readAlong.pos = b.dataset.pos; delete prefs.readAlong.free; applyReadAlong() })
ra.pop.onclick = () => window.open('/readalong.html', 'motion-studio-readalong', 'popup,width=1000,height=280')
// drag the captions anywhere on the stage (position saved as % of the view)
ra.box.addEventListener('pointerdown', (e) => {
  if (!(e.target as HTMLElement).closest('.ra-line')) return
  e.preventDefault(); e.stopPropagation()
  const vp = ui.viewport.getBoundingClientRect()
  ra.box.classList.add('dragging')
  const move = (ev: PointerEvent) => {
    prefs.readAlong.free = { x: Math.max(5, Math.min(95, (ev.clientX - vp.left) / vp.width * 100)), y: Math.max(5, Math.min(95, (ev.clientY - vp.top) / vp.height * 100)) }
    applyReadAlong()
  }
  const up = () => { ra.box.classList.remove('dragging'); window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up) }
  window.addEventListener('pointermove', move); window.addEventListener('pointerup', up)
})
applyReadAlong()

// ---------- set up for recording (Shift+Space) ----------
/** Everyone front and centre, camera framed for the shot, backdrop filling the frame behind. */
function arrangeForRecording() {
  if (!cast.length && !stage.hasBackdrop) return
  const n = cast.length, gap = 0.85
  cast.forEach((c, i) => {
    c.cfg.x = +((i - (n - 1) / 2) * gap).toFixed(2); c.cfg.z = 0; c.cfg.rotY = 0; c.cfg.rotX = 0; c.cfg.y = 0
    c.place()
  })
  stage.selectBackdrop(false)
  if (stage.backdrop.pano && stage.hasBackdrop) { // 360° panorama: look from where it was taken, the cast 1.6 m in front facing you
    cast.forEach((c, i) => { c.cfg.x = +((i - (n - 1) / 2) * gap).toFixed(2); c.cfg.z = -1.6; c.cfg.rotY = 0; c.cfg.rotX = 0; c.cfg.y = 0; c.place() })
    saveCast(); fillInspector()
    stage.lookFromPanoCentre()
    return note('360° view from where the panorama was taken — drag to look around', 'ok')
  }
  if (stage.backdrop.depth && stage.isViewRoom) { // "3D from this view": back to exactly where the depth was made
    stage.lookThroughPhoto()
    return note('Back to the spot you made the 3D at', 'ok')
  }
  if (stage.backdrop.depth && stage.hasDepthRoom) { // 3D room: stand them in it and look through the picture's camera
    const mid = new Vector3(); cast.forEach(c => mid.add(c.vrm.scene.position)); mid.divideScalar(Math.max(1, n)).setY(0)
    stage.backdrop.depthScale = 1 // the depth is in real metres: true scale
    stage.fitDepthRoom(mid)
    const tallest = Math.max(1.2, ...cast.map(c => 1.6 * (c.cfg.scale ?? 1)))
    stage.frameFromPhoto(mid, tallest)
    fillInspector(); saveCast(); showBackdropPlacement()
    return note('Ready to record — standing in the 3D room, framed from where the picture was taken (no artifacts)', 'ok')
  }
  stage.arrangeForRecording(cast.map(c => c.vrm.scene), ui.guideChk.checked ? 9 / 16 : undefined)
  fillInspector(); saveCast()
  note(`Ready to record — ${n === 1 ? cast[0].cfg.name : `${n} characters`} front and centre${stage.hasBackdrop ? ', backdrop filling the shot' : ''}`, 'ok')
}
document.getElementById('arrangeBtn')!.onclick = arrangeForRecording

// ---------- view + playback options ----------
ui.shots.addEventListener('click', (e) => { const b = (e.target as HTMLElement).closest<HTMLElement>('[data-shot]'); if (b) stage.frame(b.dataset.shot as Shot) })
ui.views.addEventListener('click', (e) => { const b = (e.target as HTMLElement).closest<HTMLElement>('[data-view]'); if (b) stage.setView(b.dataset.view as View) })
ui.ortho.onclick = () => stage.toggleOrtho()
ui.grid.onchange = () => { stage.showHelpers(ui.grid.checked); prefs.grid = ui.grid.checked; savePrefs() }
ui.guideChk.onchange = () => { ui.guide.hidden = !ui.guideChk.checked; prefs.guide = ui.guideChk.checked; savePrefs() }
// Blender-style on-screen navigation: press a button and drag
document.querySelectorAll<HTMLElement>('#navtools [data-nav]').forEach((b) => {
  b.addEventListener('pointerdown', (e) => {
    e.preventDefault(); b.setPointerCapture(e.pointerId); b.classList.add('on')
    let x = e.clientX, y = e.clientY
    const kind = b.dataset.nav as 'orbit' | 'pan' | 'zoom'
    const move = (ev: PointerEvent) => { stage.nav(kind, ev.clientX - x, ev.clientY - y); x = ev.clientX; y = ev.clientY }
    const up = () => { b.classList.remove('on'); b.removeEventListener('pointermove', move); b.removeEventListener('pointerup', up); b.removeEventListener('pointercancel', up) }
    b.addEventListener('pointermove', move); b.addEventListener('pointerup', up); b.addEventListener('pointercancel', up)
  })
})
document.getElementById('navFocus')!.onclick = () => stage.focus()
const replayWithOptions = () => {
  prefs.lock = ui.lock.checked; prefs.upper = ui.upper.checked; savePrefs()
  const s = active?.player.status()
  const cur = active && playing.get(active.cfg.id)
  if (cur && s?.playing) playAnim(cur, { from: s.time })
}
ui.lock.onchange = replayWithOptions
ui.upper.onchange = replayWithOptions
ui.hold.onchange = () => { for (const c of cast) c.player.holdLastFrame = ui.hold.checked; prefs.hold = ui.hold.checked; savePrefs() }
ui.blink.onchange = () => { for (const c of cast) { c.blinking = ui.blink.checked; c.vrm.expressionManager?.setValue('blink', 0) } prefs.blink = ui.blink.checked; savePrefs() }

// hold R + two-finger swipe = turn / tilt the selected character · [ and ] = turn 10°
const isTyping = (t: EventTarget | null) => t instanceof HTMLTextAreaElement || (t instanceof HTMLInputElement && !['checkbox', 'range', 'color'].includes(t.type)) || (t instanceof HTMLElement && t.isContentEditable)
window.addEventListener('keydown', (e) => {
  if (isTyping(e.target)) return
  if (e.code === 'KeyR' && !e.ctrlKey && !e.metaKey) { stage.rotateHeld = true; return }
  if ((e.code === 'BracketLeft' || e.code === 'BracketRight') && active) {
    const wrap = (x: number) => ((x + 540) % 360) - 180
    active.cfg.rotY = Math.round(wrap(active.cfg.rotY + (e.code === 'BracketLeft' ? -10 : 10)))
    active.place(); ui.rotY.value = String(active.cfg.rotY); showPos(); saveCast(); e.preventDefault()
  }
})
window.addEventListener('keyup', (e) => { if (e.code === 'KeyR') stage.rotateHeld = false })
window.addEventListener('blur', () => { stage.rotateHeld = false })

// ---------- keyboard ----------
window.addEventListener('keydown', (e) => {
  const t = e.target as HTMLElement
  const typing = t instanceof HTMLTextAreaElement || (t instanceof HTMLInputElement && !['checkbox', 'range', 'color'].includes(t.type))
  const k = e.key
  if (typing) {
    if (t === ui.search && (k === 'ArrowDown' || k === 'ArrowUp' || k === 'Enter')) ui.search.blur()
    else { if (k === 'Escape') t.blur(); return }
  }
  if (t instanceof HTMLSelectElement) return

  // Blender numpad (and the number row, for laptops without a numpad)
  const num = e.code.startsWith('Numpad') ? e.code.slice(6) : e.code.startsWith('Digit') ? e.code.slice(5) : ''
  const S = Math.PI / 12 // 15°
  const views: Record<string, [View, View]> = { 1: ['front', 'back'], 3: ['right', 'left'], 7: ['top', 'bottom'] }
  if (views[num]) { stage.setView(views[num][e.ctrlKey ? 1 : 0]); e.preventDefault(); return }
  const orbit: Record<string, [number, number]> = { 4: [-S, 0], 6: [S, 0], 8: [0, -S], 2: [0, S] }
  if (orbit[num] && e.ctrlKey) { const [a, b] = orbit[num]; stage.nav('pan', -Math.sign(a) * 40, -Math.sign(b) * 40); e.preventDefault(); return }
  if (orbit[num]) { stage.orbitStep(...orbit[num]); e.preventDefault(); return }
  if (num === '5') { stage.toggleOrtho(); e.preventDefault(); return }
  if (num === '9') { stage.flipView(); e.preventDefault(); return }
  if (num === 'Decimal' || e.code === 'Period') { stage.focus(); e.preventDefault(); return }
  if (num === 'Add' || (e.code === 'Equal' && !e.shiftKey)) { stage.zoomStep(0.85); e.preventDefault(); return }
  if (num === 'Subtract' || e.code === 'Minus') { stage.zoomStep(1 / 0.85); e.preventDefault(); return }
  if (k === 'Home') { stage.focus(true); e.preventDefault(); return }

  // 3D room on: the arrow keys move you around the image (Shift = slide); otherwise they work the timeline / list
  if (k.startsWith('Arrow') && !seqFocused && stage.backdrop.depth && stage.hasDepthRoom) {
    const deg = Math.PI / 180
    if (e.shiftKey) { const d = 28; stage.nav('pan', k === 'ArrowLeft' ? d : k === 'ArrowRight' ? -d : 0, k === 'ArrowUp' ? d : k === 'ArrowDown' ? -d : 0) }
    else if (k === 'ArrowLeft' || k === 'ArrowRight') stage.orbitStep((k === 'ArrowLeft' ? -2 : 2) * deg, 0)
    else stage.zoomStep(k === 'ArrowUp' ? 0.96 : 1 / 0.96)
    e.preventDefault(); return
  }
  if (k === 'ArrowDown' || k === 'ArrowUp') {
    if (!shown.length) return
    selIndex = Math.max(0, Math.min(shown.length - 1, selIndex + (k === 'ArrowDown' ? 1 : -1)))
    markSel(); e.preventDefault(); return
  }
  if (k === 'Enter') { shown[selIndex] && playAnim(shown[selIndex]); e.preventDefault(); return }
  if (k === ' ' && e.shiftKey) { arrangeForRecording(); e.preventDefault(); return }
  if ((k === 'Delete' || k === 'Backspace') && seqFocused && seq.hasSelection) { seq.deleteSelected(); e.preventDefault(); return }
  if ((k === ',' || k === '.') && !e.ctrlKey && !e.metaKey && !e.altKey) { seq.stepFrame(k === ',' ? -1 : 1); e.preventDefault(); return }
  if (k === ' ') {
    if (seqFocused) { if (seq.playing) seq.stop(); else seq.play() }
    else ui.play.click()
    e.preventDefault(); return
  }
  if (k === 'ArrowLeft' || k === 'ArrowRight') { step((k === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 0.5 : 0.05)); e.preventDefault(); return }
  if (k === 'Escape') { ui.stop.click(); return }
  if (k === 'l' || k === 'L') { ui.loop.click(); return }
  if (k === 'c' || k === 'C') { if (!e.ctrlKey) copyTime(); return }
  if (k === '/') { ui.search.focus(); ui.search.select(); e.preventDefault() }
})

// ---------- start ----------
;(async () => {
  ui.lock.checked = prefs.lock ?? true
  ui.upper.checked = prefs.upper ?? false
  ui.hold.checked = prefs.hold ?? false
  ui.blink.checked = prefs.blink ?? true
  ui.grid.checked = prefs.grid ?? true; stage.showHelpers(ui.grid.checked)
  ui.guideChk.checked = prefs.guide ?? false; ui.guide.hidden = !ui.guideChk.checked
  ui.loop.classList.toggle('on', Boolean(prefs.loop))
  fillInspector()
  await Promise.all([listModels(), loadLibrary(), listBackdrops(), loadCues()])
  fetch('/api/voices/sync', { method: 'POST' }).catch(() => {})
  // Qwen forgets cloned voices on restart: re-teach it (call above)
  showTab(prefs.libTab === 'cues' ? 'cues' : 'anims')
  if (typeof prefs.bg === 'string' && prefs.bg.startsWith('img:')) { prefs.bgImage = prefs.bg.slice(4); prefs.bg = 'transparent' } // old flat-image setting
  setBg(prefs.bg || 'transparent')
  if (prefs.backdrop) stage.placeBackdrop(prefs.backdrop)
  if (prefs.bgImage) await setBackdropImage(prefs.bgImage); else showBackdropPlacement()
  // ?demo=room — open straight into the 3D room and sway the camera (for showing it off)
  if (new URLSearchParams(location.search).get('demo') === 'room') window.setTimeout(async () => {
    for (let i = 0; i < 60 && !active; i++) await new Promise(r => setTimeout(r, 500)) // wait for her to load
    if (!stage.hasBackdrop) return
    if (active) { active.cfg.y = 0; active.cfg.rotX = 0; active.place() }
    if (!stage.hasDepthRoom && !(await loadDepth(ui.bgImage.value))) return
    stage.backdrop.depth = true; stage.fitDepthRoom(feetOf()); showBackdropPlacement()
    await swayCamera(12)
  }, 1500)

  // bring back the saved cast (or start with Pinkie)
  const saved: CharacterConfig[] = (prefs.cast || []).filter((c: CharacterConfig) => models.some(m => m.name === c.model))
  if (saved.length) {
    for (const cfg of saved) await spawn({ ...newConfig(cfg.model), ...cfg, cues: cfg.cues ?? { ...DEFAULT_CUES } })
  }
  else {
    const first = models.find(m => /pinkie/i.test(m.name)) || models[0]
    if (first) await spawn(newConfig(first.name))
  }
  if (cast.length) {
    select(cast.find(c => c.cfg.id === prefs.active) || cast[0], true)
    for (const c of cast) if (prefs.chats?.[c.cfg.id]?.open) { openChat(c); if (prefs.chats[c.cfg.id].min) chats.get(c.cfg.id)!.el.classList.add('min') }
  }
  else ui.overlay.textContent = 'Click “+ Character”, or drop a .vrm file here'
  saveCast()
})()
