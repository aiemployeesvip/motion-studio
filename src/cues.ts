import { codesFor, resolveCue, type CueDef } from './cuelib'

// Script -> spoken lines with timed cues. Same rules as Pinkie's echo-llm, so scripts behave identically:
//   [laugh] / [giggles] / [sighs happily] -> an emotion (face + optional gesture) at that point in the line
//   Sound cues ([laugh] [giggle] [sigh]) go to the voice per the character's setting (Qwen tag / spoken / off); other cues are silent.
//   A cue word the character has mapped to an animation (e.g. [dance]) plays that animation.

export type Emotion = 'greet' | 'peace' | 'happy' | 'surprised' | 'sad' | 'angry' | 'think' | 'relaxed'

const EMO_STEMS: [Emotion, string[]][] = [
  ['greet', ['wave', 'greet', 'hiya']],
  ['peace', ['peace']],
  ['happy', ['laugh', 'giggl', 'happ', 'smil', 'cheer', 'excit', 'joy', 'yay', 'grin', 'chuckl', 'hehe', 'haha', 'lol', 'delight', 'playful', 'warm', 'sweet']],
  ['surprised', ['surpris', 'gasp', 'shock', 'wow', 'omg', 'amaz', 'woah', 'whoa', 'stunned', 'astonish']],
  ['sad', ['cry', 'cri', 'sob', 'tear', 'sad', 'sniff', 'weep', 'frown', 'whimper', 'disappoint']],
  ['angry', ['angry', 'anger', 'mad', 'furious', 'annoy', 'grr', 'grumbl', 'pout', 'irritat', 'huff']],
  ['think', ['think', 'thought', 'ponder', 'wonder', 'hmm', 'curious', 'pensive', 'consider']],
  ['relaxed', ['sigh', 'relax', 'calm', 'chill', 'gentl', 'soft', 'phew', 'content', 'peace', 'serene']],
]
export function emotionFor(tag: string): Emotion | null {
  const s = tag.toLowerCase()
  for (const [emo, stems] of EMO_STEMS) if (stems.some(k => s.includes(k))) return emo
  return null
}

/** Which VRM face expression each emotion shows. */
export const EMOTION_FACE: Record<Emotion, string | null> = {
  greet: 'happy', peace: 'happy', happy: 'happy', surprised: 'surprised', sad: 'sad', angry: 'angry', think: null, relaxed: 'relaxed',
}

/** auto = the voice's own tag when the engine has one (Chatterbox), else the fallback words · spoken = always words · off = silent */
export type SoundCueMode = 'auto' | 'spoken' | 'off' | 'tag'

export interface Cue { word: string, emotion: Emotion | null, at: number, def?: CueDef } // at = 0..1 through the line
export interface Line { speak: string, caption: string, cues: Cue[] }

function clean(raw: string) {
  return raw
    .replace(/\b(?:[A-Za-z]\.){2,}/g, m => m.replace(/\./g, '')) // A.I. -> AI (keeps sentences whole)
    .replace(/<\|[^|]*\|>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

/** Split a message into sentences, each with its own spoken text, caption, and cue positions. */
export interface ParseOptions { lib: CueDef[], voiceTags: boolean, sounds: SoundCueMode, owner?: string }

const OPEN = '\u0001', CLOSE = '\u0002' // protects voice tags we insert from the bracket clean-up

/** Split a message into sentences, each with its own spoken text, caption, and cue positions. */
export function parseScript(text: string, opts: ParseOptions): Line[] {
  const sentences = clean(text).match(/[^.!?…]+(?:[.!?…]+["')\]]*|$)/g) || []
  const lines: Line[] = []
  let carry: Cue[] = [] // cues on a line with no words attach to the next one
  for (const raw of sentences) {
    const s = raw.trim()
    if (!s) continue
    const cues: { word: string, emotion: Emotion | null, idx: number, def?: CueDef }[] = []
    let speak = ''
    let caption = ''
    let last = 0
    for (const m of s.matchAll(/\[([^\]\n]{1,40})\]/g)) {
      const between = s.slice(last, m.index)
      speak += between; caption += between
      const word = m[1].trim().toLowerCase()
      const def = resolveCue(opts.lib, word, opts.owner)
      cues.push({ word, emotion: emotionFor(word), idx: speak.length, def })
      const snd = def?.sound
      if (snd && opts.sounds !== 'off') {
        if (snd.kind === 'voice') {
          const useTag = opts.voiceTags && opts.sounds !== 'spoken'
          const out = useTag ? snd.tag.replace(/^\[|\]$/g, '') : snd.fallback
          if (out) speak += useTag ? ` ${OPEN}${out}${CLOSE} ` : ` ${out} `
        }
        else if (snd.kind === 'say' && snd.text) speak += ` ${snd.text} `
      }
      last = (m.index ?? 0) + m[0].length
    }
    speak += s.slice(last); caption += s.slice(last)
    const tidy = (t: string) => t.replace(/\[[^\]]*\]?/g, ' ').replace(/[ \t]{2,}/g, ' ').replace(/\s+([,.!?;:…])/g, '$1').replace(/([!?])\1+/g, '$1').replace(/!([.?])/g, '!').trim()
    speak = tidy(speak).replace(new RegExp(`${OPEN}([^${CLOSE}]*)${CLOSE}`, 'g'), '[$1]') // only our own voice tags survive
    caption = tidy(caption.replace(new RegExp(`[${OPEN}${CLOSE}]`, 'g'), ''))
    // trigger words: plain words that fire a cue right where they're said (the word is still spoken)
    for (const def of codesFor(opts.lib, opts.owner)) {
      for (const t of def.triggers ?? []) {
        const word = t.trim()
        if (!word) continue
        const re = new RegExp(`(^|[^\\p{L}\\p{N}'])(${word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})(?=$|[^\\p{L}\\p{N}'])`, 'giu')
        for (const m of speak.matchAll(re)) cues.push({ word: def.word, emotion: null, idx: (m.index ?? 0) + m[1].length, def: { ...def, sound: def.sound.kind === 'clip' ? def.sound : { kind: 'none' } } })
      }
    }
    cues.sort((a, b) => a.idx - b.idx)
    const len = Math.max(1, speak.length)
    const lineCues: Cue[] = [...carry, ...cues.map(c => ({ word: c.word, emotion: c.emotion, def: c.def, at: Math.min(0.97, c.idx / len) }))]
    if (!/[a-z0-9]/i.test(speak.replace(/\[[a-z ]+\]/g, opts.voiceTags ? 'x' : ''))) {
      // nothing to voice: the cues still act (and any clip sounds play) at the start of the next line
      carry = lineCues.map(c => ({ ...c, at: 0 }))
      continue
    }
    carry = []
    // a line that is only a sound ("[laugh]") still gets voiced; its caption reads *laugh*
    lines.push({ speak, caption: /[a-z0-9]/i.test(caption) ? caption : cues.map(c => `*${c.word}*`).join(' '), cues: lineCues })
  }
  if (carry.length) lines.push({ speak: '', caption: '', cues: carry }) // cue-only message: act, say nothing
  return lines
}
