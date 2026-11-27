// The cue library: user-designed bracket codes. Typing [laugh] in any chat/script performs:
//   sound  — the voice's own tag (Chatterbox laughs in the cloned voice), words to say, or an audio clip
//   anim   — an animation from the library
//   face   — an expression held for a few seconds
// Saved on disk (studio/cues.json) so every character and every session shares it.
import type { CueAnim } from './character'

export type CueSound =
  | { kind: 'none' }
  | { kind: 'voice', tag: string, fallback: string } // tag for voices that support it, fallback words for those that don't
  | { kind: 'say', text: string }
  | { kind: 'clip', file: string, start?: number, trimIn?: number, dur?: number } // timing from the cue's sequencer

/** One face key: an expression (or wink / mouth shape / eye look) at a strength, from start for dur seconds. */
export interface FaceKey { name: string, start: number, dur: number, weight: number }

export interface CueDef {
  word: string
  /** character id that owns this code; missing = shared by every character */
  owner?: string
  /** plain words that also fire this cue when spoken (no brackets), e.g. ["hello", "hi there"] */
  triggers?: string[]
  sound: CueSound
  /** body animation; start = delay after the cue, from = trimmed off the clip's start, dur = how long it plays */
  anim?: CueAnim & { from?: number, start?: number, dur?: number }
  /** face animation: layered keys over time */
  faceAnim?: FaceKey[]
  /** older single-expression form (still read) */
  face?: { name: string, hold: number }
}

/** A cue's face keys (older single-expression cues become one key). */
export function faceKeys(def: CueDef | undefined): FaceKey[] {
  if (!def) return []
  if (def.faceAnim) return def.faceAnim
  return def.face && def.face.name !== 'neutral' ? [{ name: def.face.name, start: 0, dur: def.face.hold, weight: 1 }] : []
}

/** Sound tags Chatterbox Turbo performs in the cloned voice. */
export const VOICE_TAGS = ['[laugh]', '[chuckle]', '[sigh]', '[gasp]', '[cough]', '[sniff]', '[groan]', '[shush]', '[clear throat]']
/** Standard VRM expressions (models may add their own; the designer lists what the character really has). */
export const FACES = ['happy', 'angry', 'sad', 'relaxed', 'surprised', 'blink', 'blinkLeft', 'blinkRight', 'aa', 'ih', 'ou', 'ee', 'oh', 'lookUp', 'lookDown', 'lookLeft', 'lookRight']

const v = (tag: string, fallback: string): CueSound => ({ kind: 'voice', tag, fallback })
const face = (name: string, hold = 2.5) => ({ name, hold })

export const STARTER_CUES: CueDef[] = [
  { word: 'laugh', sound: v('[laugh]', 'Ha ha ha!'), face: face('happy', 3) },
  { word: 'giggle', sound: v('[chuckle]', 'Hehe!'), face: face('happy', 2.5) },
  { word: 'chuckle', sound: v('[chuckle]', 'Heh heh.'), face: face('happy', 2) },
  { word: 'sigh', sound: v('[sigh]', 'Haah…'), face: face('relaxed', 2.5) },
  { word: 'gasp', sound: v('[gasp]', 'Hah!'), face: face('surprised', 2) },
  { word: 'cough', sound: v('[cough]', 'Ahem.'), face: face('neutral', 1) },
  { word: 'sniff', sound: v('[sniff]', ''), face: face('sad', 2.5) },
  { word: 'groan', sound: v('[groan]', 'Ugh.'), face: face('angry', 2) },
  { word: 'shush', sound: v('[shush]', 'Shh.'), face: face('relaxed', 1.5) },
  { word: 'wave', sound: { kind: 'none' }, anim: { id: 'bundled/VRMA_02.vrma', type: 'vrma', label: 'Greet / wave' }, face: face('happy', 2.5) },
  { word: 'peace', sound: { kind: 'none' }, anim: { id: 'bundled/VRMA_03.vrma', type: 'vrma', label: 'Peace sign' }, face: face('happy', 2.5) },
  { word: 'point', sound: { kind: 'none' }, anim: { id: 'bundled/VRMA_04.vrma', type: 'vrma', label: 'Shoot / point up' } },
  { word: 'hip', sound: { kind: 'none' }, anim: { id: 'bundled/VRMA_06.vrma', type: 'vrma', label: 'Hand on hip (model pose)' } },
  { word: 'happy', sound: { kind: 'none' }, face: face('happy', 3) },
  { word: 'sad', sound: { kind: 'none' }, face: face('sad', 3) },
  { word: 'angry', sound: { kind: 'none' }, face: face('angry', 3) },
  { word: 'surprised', sound: { kind: 'none' }, face: face('surprised', 2.5) },
]

export const normWord = (w: string) => w.trim().toLowerCase().replace(/^\[|\]$/g, '').replace(/\s+/g, ' ')

/**
 * Find the cue for what was typed. Exact code first; otherwise the longest code contained in it,
 * so natural cues still work: [giggles] -> giggle, [sighs happily] -> sigh.
 */
export function resolveCue(lib: CueDef[], typed: string, owner?: string): CueDef | undefined {
  const w = normWord(typed)
  // a character's own codes win over shared ones
  const mine = lib.filter(c => owner && c.owner === owner)
  const shared = lib.filter(c => !c.owner)
  for (const pool of [mine, shared]) { const exact = pool.find(c => c.word === w); if (exact) return exact }
  for (const pool of [mine, shared]) {
    let best: CueDef | undefined
    for (const c of pool) if (c.word.length >= 3 && w.includes(c.word) && (!best || c.word.length > best.word.length)) best = c
    if (best) return best
  }
  return undefined
}

/** Codes a character can use: its own plus shared ones it hasn't replaced. */
export function codesFor(lib: CueDef[], owner?: string): CueDef[] {
  const mine = lib.filter(c => owner && c.owner === owner)
  return [...mine, ...lib.filter(c => !c.owner && !mine.some(m => m.word === c.word))]
}
export const cueKey = (c: Pick<CueDef, 'word' | 'owner'>) => `${c.owner ?? '*'}:${c.word}`

// ---------- shared, saved library ----------
let lib: CueDef[] = []
const listeners = new Set<() => void>()
export const cueLibrary = () => lib
export const onCuesChanged = (fn: () => void) => { listeners.add(fn); return () => listeners.delete(fn) }

export async function loadCues() {
  const r = await fetch('/api/cues').then(r => r.json()).catch(() => ({ items: null }))
  lib = Array.isArray(r.items) ? r.items : structuredClone(STARTER_CUES)
  if (!Array.isArray(r.items)) await saveCuesNow()
  listeners.forEach(f => f())
  return lib
}

let saveTimer = 0
async function saveCuesNow() {
  await fetch('/api/cues', { method: 'PUT', headers: { 'content-type': 'application/json' }, body: JSON.stringify(lib) }).catch(() => {})
}
export function setCues(next: CueDef[]) {
  lib = next
  listeners.forEach(f => f())
  clearTimeout(saveTimer)
  saveTimer = window.setTimeout(saveCuesNow, 300)
}
