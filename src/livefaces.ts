// Live face: microphone -> 16 kHz chunks -> Audio2Face service -> the character's face, continuously.
import type { Character } from './character'

export async function startLiveFace(ch: Character, status: (s: string) => void): Promise<() => void> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } })
  const ac = new AudioContext()
  const src = ac.createMediaStreamSource(stream)
  const proc = ac.createScriptProcessor(2048, 1, 1)
  const ratio = ac.sampleRate / 16000
  let pending: number[] = []
  let busy = false
  let frames = 0, t0 = performance.now(), last = 0
  proc.onaudioprocess = (e) => {
    const x = e.inputBuffer.getChannelData(0)
    for (let i = 0; i < x.length / ratio; i++) {             // simple averaging downsample to 16 kHz
      const a = Math.floor(i * ratio), b = Math.min(x.length, Math.floor((i + 1) * ratio))
      let s = 0; for (let j = a; j < b; j++) s += x[j]
      pending.push(s / Math.max(1, b - a))
    }
    if (busy || pending.length < 800) return                // send ~50 ms at a time, never queue up
    const chunk = new Float32Array(pending); pending = []
    busy = true
    fetch(`/api/a2f/live?s=${encodeURIComponent(ch.cfg.id)}`, { method: 'POST', body: chunk.buffer })
      .then(r => r.json())
      .then((j) => {
        if (j.w) { ch.setLiveFace(j.names, j.w); frames++ }
        const now = performance.now()
        if (now - last > 1000) { status(`👄 live face · ${Math.round(frames * 1000 / (now - t0))} updates/s`); last = now }
      })
      .catch(() => status('👄 live face: Audio2Face service not reachable'))
      .finally(() => { busy = false })
  }
  src.connect(proc); proc.connect(ac.destination)
  status('👄 live face — talk into your mic')
  return () => { proc.disconnect(); src.disconnect(); stream.getTracks().forEach(t => t.stop()); ac.close() }
}
