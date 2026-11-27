// Voice: text -> Qwen TTS (through the local proxy) -> played with Web Audio, with a live level for lip sync.

let ctx: AudioContext | undefined
export function audio() {
  ctx ??= new AudioContext()
  if (ctx.state === 'suspended') ctx.resume()
  return ctx
}

export interface VoiceInfo { name: string }

/** Voices the TTS server knows (built-in speakers + cloned voices like "pinkie"). */
export async function listVoices(base: string): Promise<VoiceInfo[]> {
  const r = await fetch(`${base}/v1/audio/voices`)
  if (!r.ok) throw new Error(`voice server HTTP ${r.status}`)
  const j = await r.json()
  const arr: unknown[] = Array.isArray(j) ? j : j.voices || j.data || j.items || []
  return arr.map((v: any) => ({ name: typeof v === 'string' ? v : v.name || v.id || v.voice_id || String(v) })).filter(v => v.name)
}

/** Same as synthesize, but also returns the WAV bytes (for Audio2Face). */
export async function synthesizeRaw(base: string, voice: string, text: string, signal?: AbortSignal): Promise<{ buf: AudioBuffer, wav: ArrayBuffer }> {
  const r = await fetch(`${base}/v1/audio/speech`, {
    method: 'POST', signal,
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'qwen-base', input: text, voice, response_format: 'wav' }),
  })
  if (!r.ok) {
    const why = await r.json().then(j => j.error as string).catch(() => '')
    throw new Error(why ? `Voice: ${why}` : `voice server HTTP ${r.status}`)
  }
  const wav = await r.arrayBuffer()
  return { buf: await audio().decodeAudioData(wav.slice(0)), wav }
}

export async function synthesize(base: string, voice: string, text: string, signal?: AbortSignal): Promise<AudioBuffer> {
  const r = await fetch(`${base}/v1/audio/speech`, {
    method: 'POST', signal,
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: 'qwen-base', input: text, voice, response_format: 'wav' }),
  })
  if (!r.ok) {
    const why = await r.json().then(j => j.error as string).catch(() => '')
    throw new Error(why ? `Voice: ${why}` : `voice server HTTP ${r.status}`)
  }
  return audio().decodeAudioData(await r.arrayBuffer())
}

/** Plays a buffer; `level()` gives the current loudness 0..1 for the mouth. */
export function play(buf: AudioBuffer, offset = 0) {
  const ac = audio()
  const src = ac.createBufferSource()
  src.buffer = buf
  const analyser = ac.createAnalyser()
  analyser.fftSize = 512
  src.connect(analyser).connect(ac.destination)
  const data = new Float32Array(analyser.fftSize)
  const done = new Promise<void>(res => { src.onended = () => res() })
  src.start(0, Math.max(0, Math.min(offset, buf.duration)))
  return {
    done,
    stop() { try { src.stop() } catch {} },
    level() {
      analyser.getFloatTimeDomainData(data)
      let sum = 0
      for (let i = 0; i < data.length; i++) sum += data[i] * data[i]
      return Math.min(1, Math.sqrt(sum / data.length) * 6)
    },
  }
}
