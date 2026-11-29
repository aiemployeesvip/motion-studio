// Motion Studio dev server. Besides serving the app, it exposes the local animation library
// and model folder to the page:
//   GET  /api/anims            -> every .vrma / .fbx in the library roots
//   GET  /api/anim/<id>        -> one animation file
//   POST /api/anim?name=x.fbx  -> save a dropped animation into library/imported/
//   GET  /api/models           -> every .vrm in the models folder
//   GET  /api/model/<name>     -> one model file
//   POST /api/model?name=x.vrm -> save a dropped model into the models folder
//   GET  /api/backdrops / GET /api/backdrop/<name> / POST /api/backdrop?name=x.png -> backdrop images
//   GET/PUT /api/cues          -> the cue library ([laugh] = sound + animation + face), studio/cues.json
//   GET /api/sound/<n> · POST /api/sound?name= -> cue sound clips (studio/sounds)
//   /tts/*                     -> the local voice proxy (Qwen TTS), default http://127.0.0.1:8087
//   /tts2/*                    -> Chatterbox Turbo voice server (laughs/sighs in the cloned voice), :8089
import { defineConfig, type Plugin } from 'vite'
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync, createReadStream, unlinkSync, openSync } from 'node:fs'
import { basename, dirname, extname, join, relative, resolve, sep } from 'node:path'
import { homedir } from 'node:os'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { execFile, spawn, spawnSync } from 'node:child_process'

// app data: %APPDATA%\ai-staff (Windows), ~/Library/Application Support/ai-staff (macOS), ~/.local/share/ai-staff (Linux)
const DATA = process.env.MOTION_STUDIO_DATA || (process.platform === 'win32' ? join(process.env.APPDATA || join(homedir(), 'AppData', 'Roaming'), 'ai-staff')
  : process.platform === 'darwin' ? join(homedir(), 'Library', 'Application Support', 'ai-staff') : join(homedir(), '.local/share/ai-staff'))
const ROOTS: Record<string, string> = {
  bundled: process.env.MOTION_STUDIO_BUNDLED || join(homedir(), 'Downloads/airi/packages/stage-ui-three/src/assets/vrm/animations'),
  library: join(DATA, 'anim/library'),
}
const MODELS = join(DATA, 'studio/models')
const BACKDROPS = join(DATA, 'studio/backdrops')
const MOVES = join(DATA, 'studio/camera-moves')      // Create background: finished camera-move clips
const IMAGE_TYPES = new Set(['.png', '.jpg', '.jpeg', '.webp', '.gif'])
const MIME: Record<string, string> = { '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.gif': 'image/gif' }
const SOUNDS = join(DATA, 'studio/sounds')
const VOICES = join(DATA, 'studio/voices')              // cloned-voice reference clips (name.wav + name.txt)
const CB_VOICES = join(DATA, 'chatterbox/voices')       // Chatterbox reads its voices from here
const QWEN = process.env.MOTION_STUDIO_QWEN || 'http://127.0.0.1:8085'
mkdirSync(VOICES, { recursive: true }); mkdirSync(CB_VOICES, { recursive: true })

// ---- voice engines: status + start / stop (only one fits on an 8 GB GPU at a time) ----
const run = (cmd: string, args: string[]) => new Promise<string>(res => execFile(cmd, args, { timeout: 8000 }, (_e, out) => res(String(out || ''))))
const up = async (url: string) => { try { const r = await fetch(url, { signal: AbortSignal.timeout(1500) }); return r.ok } catch { return false } }
async function gpu() {
  const out = await run('nvidia-smi', ['--query-gpu=memory.used,memory.total,name', '--format=csv,noheader,nounits'])
  const [used, total, name] = out.split(',').map(s => s.trim())
  return used ? { used: Number(used), total: Number(total), name } : null
}
/** Which process is listening on a local port (Linux: ss, macOS: lsof, Windows: netstat). 0 if none. */
async function pidOnPort(port: number) {
  if (process.platform === 'win32') {
    const out = await run('netstat', ['-ano', '-p', 'tcp'])
    const line = out.split(/\r?\n/).find(l => new RegExp(`[:.]${port}\\s+\\S+\\s+LISTENING`, 'i').test(l))
    return line ? Number(line.trim().split(/\s+/).pop()) || 0 : 0
  }
  if (process.platform === 'darwin') return Number((await run('lsof', ['-nP', `-iTCP:${port}`, '-sTCP:LISTEN', '-t'])).trim().split('\n')[0]) || 0
  const m = /pid=(\d+)/.exec(await run('ss', ['-ltnpH', `sport = :${port}`]))
  return m ? Number(m[1]) : 0
}
const detached = (cmd: string, args: string[], cwd?: string) => spawn(cmd, args, { cwd, detached: true, stdio: 'ignore', windowsHide: true }).unref()
/** A virtual environment's Python: <venv>/Scripts/python.exe on Windows, <venv>/bin/python elsewhere. */
const venvPy = (venv: string) => process.platform === 'win32' ? join(venv, 'Scripts', 'python.exe') : join(venv, 'bin', 'python')
/** Start a long-running helper in the background with its output appended to a log file (no shell needed). */
function detachedLog(cmd: string, args: string[], log: string, cwd?: string, env?: Record<string, string>) {
  mkdirSync(dirname(log), { recursive: true })
  const fd = openSync(log, 'a')
  spawn(cmd, args, { cwd, detached: true, stdio: ['ignore', fd, fd], windowsHide: true, env: { ...process.env, ...env } }).unref()
}
/** Start the local ComfyUI (ai/start_comfy.py works on every OS). */
const startComfy = () => detached(venvPy(join(AI_HOME, 'ComfyUI/.venv')), [join(AI_DIR, 'start_comfy.py')], AI_DIR)
async function engineStatus() {
  const cb = await fetch('http://127.0.0.1:8089/health', { signal: AbortSignal.timeout(1500) }).then(r => r.json()).catch(() => null)
  return { qwen: { up: await up(`${QWEN}/v1/audio/voices`) }, chatterbox: { up: Boolean(cb), loaded: Boolean(cb?.loaded) }, gpu: await gpu() }
}
const waitFor = async (fn: () => Promise<boolean>, ms: number) => { const t = Date.now(); while (Date.now() - t < ms) { if (await fn()) return true; await new Promise(r => setTimeout(r, 1000)) } return false }

// ---- RGB MoCap bridge (toyxyz RGB MoCap: video -> pro motion capture). Customers install it themselves. ----
const RGB_DIR = process.env.RGBMOCAP_DIR || (process.platform === 'win32' ? 'C:\\RGBMoCap' : join(homedir(), 'RGBMoCap'))
const RGB_EXPORTS = join(DATA, 'studio/rgbmocap-exports')     // export FBX / BVH here from RGB MoCap
const RGB_INPUTS = join(RGB_DIR, 'inputs')
const RGB_LOG = join(DATA, 'logs/rgbmocap-install.log')
const RGB_MODELS_LOG = join(DATA, 'logs/rgbmocap-models.log')
mkdirSync(RGB_EXPORTS, { recursive: true })
const GVHMR_FILES: Record<string, string> = { gvhmr: 'gvhmr/gvhmr_siga24_release.ckpt', hmr2: 'hmr2/epoch=10-step=25000.ckpt', vitpose: 'vitpose/vitpose-h-multi-coco.pth', smplx: 'body_models/smplx/SMPLX_NEUTRAL.npz' }
let rgbJob: { kind: string, started: number, done?: boolean, ok?: boolean, error?: string } | null = null

/** Last progress line from RGB MoCap's installer (it prints @@SETUP@@{json}). */
function rgbInstallProgress() {
  if (!existsSync(RGB_LOG)) return null
  const tail = readFileSync(RGB_LOG, 'utf8').slice(-6000).trim().split('\n').reverse()
  for (const line of tail) {
    const m = line.match(/@@SETUP@@(\{.*\})/)
    if (m) { try { return JSON.parse(m[1]) } catch {} }
    if (/Installation failed/.test(line)) return { type: 'error', message: line }
    if (/[Ii]nstallation (complete|finished)|Setup complete/.test(line)) return { type: 'done', message: line }
  }
  return null
}
/** The private Python RGB MoCap installed for GVHMR (used to fetch model weights). Shallow search, cached. */
let rgbPy: string | null = null
function rgbPython() {
  if (rgbPy && existsSync(rgbPy)) return rgbPy
  const base = join(RGB_DIR, '.setup')
  if (!existsSync(base)) return null
  const tries: string[] = []
  const kids = (d: string) => { try { return readdirSync(d).map(n => join(d, n)).filter(p => statSync(p).isDirectory()) } catch { return [] } }
  for (const a of kids(base)) { tries.push(a); for (const b of kids(a)) { tries.push(b); for (const c of kids(b)) tries.push(c) } }
  const pick = tries.map(d => join(d, 'bin', 'python')).filter(p => existsSync(p))
  rgbPy = pick.find(p => /gvhmr/i.test(p)) ?? pick.find(p => /main|app|base/i.test(p)) ?? null
  return rgbPy
}
async function rgbStatus() {
  const installed = existsSync(join(RGB_DIR, process.platform === 'win32' ? 'RGBMoCap.cmd' : 'RGBMoCap.sh'))
  const models = Object.fromEntries(Object.entries(GVHMR_FILES).map(([k, rel]) => [k, existsSync(join(RGB_DIR, 'models', rel))]))
  const imported = new Set(readdirSync(join(ROOTS.library, 'rgbmocap')).filter(Boolean))
  const exports = readdirSync(RGB_EXPORTS).filter(f => /\.(fbx|bvh)$/i.test(f)).map(f => ({ name: f, imported: imported.has(f), mtime: statSync(join(RGB_EXPORTS, f)).mtimeMs })).sort((a, b) => b.mtime - a.mtime)
  return {
    dir: RGB_DIR, installed, platform: process.platform, cli: existsSync(join(RGB_DIR, 'RGBMoCapCLI.cmd')),
    install: rgbInstallProgress(), runtimeReady: Boolean(rgbPython()) || existsSync(join(RGB_DIR, '.setup', 'ready')),
    models, exportsDir: RGB_EXPORTS, exports, job: rgbJob,
    gpu: await gpu(),
  }
}
mkdirSync(join(ROOTS.library, 'rgbmocap'), { recursive: true })

// ---- AI motion generators (Kimodo / ARDY / MotionBricks): run in their own envs, 8 GB friendly ----
const AI_HOME = process.env.MOTION_AI_HOME || join(homedir(), 'motion-ai')
const AI_DIR = join(process.cwd(), 'ai')                      // our small adapter scripts
const AI_OUT = join(ROOTS.library, 'ai')
mkdirSync(AI_OUT, { recursive: true })
const AI_MODELS: Record<string, { python: string, script: string, vram: number }> = {
  kimodo: { python: venvPy(join(AI_HOME, 'kimodo/.venv')), script: join(AI_DIR, 'kimodo_gen.py'), vram: 3500 },
  ardy: { python: venvPy(join(AI_HOME, 'ardy/.venv')), script: join(AI_DIR, 'ardy_gen.py'), vram: 3500 },
  motionbricks: { python: venvPy(join(AI_HOME, 'motionbricks/.venv')), script: join(AI_DIR, 'bricks_gen.py'), vram: 2500 },
}
interface AiJob { id: string, model: string, prompt: string, status: 'running' | 'done' | 'error', pct: number, msg: string, log: string[], result?: string, error?: string, started: number }
const aiJobs = new Map<string, AiJob>()
let aiBusy = false

/** Make room on the GPU: unload Chatterbox, and pause Qwen if there still isn't enough free memory. */
async function freeVram(needMb: number) {
  await fetch('http://127.0.0.1:8089/unload').catch(() => {})
  const g = await gpu()
  if (!g || g.total - g.used >= needMb) return false
  const pid = await pidOnPort(8085)
  if (!pid) return false
  process.kill(pid)
  await waitFor(async () => !(await up(`${QWEN}/v1/audio/voices`)), 10000)
  return true // we paused Qwen; start it again afterwards
}

async function runAiJob(job: AiJob, args: string[]) {
  const m = AI_MODELS[job.model]
  aiBusy = true
  let pausedQwen = false
  try {
    job.msg = 'Making room on the graphics card…'
    pausedQwen = await freeVram(m.vram)
    const out = join(AI_OUT, `${job.id}.motion.json`)
    const code = await new Promise<number>((resolve) => {
      const c = spawn(m.python, [m.script, ...args, '--out', out], {
        cwd: join(AI_HOME, job.model), env: { ...process.env, TEXT_ENCODER_DEVICE: 'cpu', PYTHONUNBUFFERED: '1' }, stdio: ['ignore', 'pipe', 'pipe'],
      })
      const onLine = (buf: Buffer) => {
        for (const line of buf.toString().split('\n')) {
          if (!line.trim()) continue
          const p = line.match(/^@@P (\{.*\})/)
          if (p) { try { const j = JSON.parse(p[1]); job.pct = j.pct ?? job.pct; job.msg = j.msg ?? job.msg } catch {} }
          else { job.log.push(line.slice(0, 300)); if (job.log.length > 60) job.log.shift() }
        }
      }
      c.stdout.on('data', onLine); c.stderr.on('data', onLine)
      c.on('exit', code => resolve(code ?? 1)); c.on('error', (e) => { job.log.push(String(e)); resolve(1) })
    })
    if (code === 0 && existsSync(out)) { job.status = 'done'; job.pct = 100; job.msg = 'Done'; job.result = `library/ai/${job.id}.motion.json` }
    else { job.status = 'error'; job.error = job.log.slice(-4).join(' · ') || `exited with code ${code}` }
  }
  finally {
    aiBusy = false
    if (pausedQwen) { const script = join(homedir(), 'start-pinkie-voice.sh'); if (existsSync(script)) detached('bash', [script]) } // give Pinkie her voice back
  }
}

// ---- Room builder: grows the 3D room as you pan (FLUX.2 klein -> Depth Pro 2 -> align; no LaMa) ----
// Rule: while a room is being built NOTHING else is on the graphics card (voice, Chatterbox, Audio2Face get unloaded),
// and they come back after the builder has been idle for a while.
const ROOM_URL = 'http://127.0.0.1:8093'
let roomVoicePaused = false
// kept on globalThis so a config reload can't leave an old timer running that shuts the builder down mid-use
const G = globalThis as any
async function freeAllVramForRoom() {
  await fetch('http://127.0.0.1:8089/unload').catch(() => {})
  for (const port of [8085, 8091]) { // Qwen voice, Audio2Face service
    const pid = await pidOnPort(port)
    if (pid) { try { process.kill(pid) } catch {} if (port === 8085) roomVoicePaused = true }
  }
}
function restoreAfterRoom() {
  clearTimeout(G.__roomIdleTimer)
  G.__roomIdleTimer = setTimeout(async () => {
    // builder idle: free its models too, then give the voice back
    const p1 = await pidOnPort(8093); if (p1) { try { process.kill(p1) } catch {} }
    const p2 = await pidOnPort(8188); if (p2) { try { process.kill(p2) } catch {} }
    if (roomVoicePaused) { roomVoicePaused = false; const script = join(homedir(), 'start-pinkie-voice.sh'); if (existsSync(script)) detached('bash', [script]) }
  }, 3 * 60 * 1000)
}
async function ensureRoomServer() {
  if (!(await up(`${ROOM_URL}/health`))) {
    const py = venvPy(join(AI_HOME, 'ml-depth-pro-2/.venv'))
    const log = join(DATA, 'logs/room-server.log')
    detachedLog(py, [join(AI_DIR, 'room_server.py')], log, AI_DIR, { PYTORCH_CUDA_ALLOC_CONF: 'expandable_segments:True' })
  }
  return waitFor(() => up(`${ROOM_URL}/health`), 120000)
}
async function ensureRoomBuilder() {
  if (!(await up('http://127.0.0.1:8188/system_stats'))) {
    startComfy()
  }
  if (!(await up(`${ROOM_URL}/health`))) {
    const py = venvPy(join(AI_HOME, 'ml-depth-pro-2/.venv'))
    const log = join(DATA, 'logs/room-server.log')
    detachedLog(py, [join(AI_DIR, 'room_server.py')], log, AI_DIR, { PYTORCH_CUDA_ALLOC_CONF: 'expandable_segments:True' })
  }
  const ok1 = await waitFor(() => up(`${ROOM_URL}/health`), 120000)
  const ok2 = await waitFor(() => up('http://127.0.0.1:8188/system_stats'), 120000)
  return ok1 && ok2
}

// ---- ComfyUI bridge: run the user's ComfyUI workflows (API format) and bring results back ----
const COMFY_WF = join(DATA, 'studio/comfy-workflows')
mkdirSync(COMFY_WF, { recursive: true })
interface ComfyWorkflow { name: string, workflow: Record<string, any>, promptNode?: string, negativeNode?: string, seedNode?: string, sizeNode?: string }
/** Find the positive / negative prompt, seed and size nodes in an API-format workflow. */
function analyseWorkflow(wf: Record<string, any>) {
  const nodes = Object.entries(wf) as [string, any][]
  const sampler = nodes.find(([, n]) => /KSampler|SamplerCustom/i.test(n.class_type))
  const ref = (v: any) => (Array.isArray(v) ? String(v[0]) : undefined)
  let promptNode = sampler ? ref(sampler[1].inputs?.positive) : undefined
  let negativeNode = sampler ? ref(sampler[1].inputs?.negative) : undefined
  const isText = (id?: string) => id && typeof wf[id]?.inputs?.text === 'string'
  // follow simple chains (e.g. positive -> ConditioningCombine -> CLIPTextEncode)
  for (let i = 0; i < 4 && promptNode && !isText(promptNode); i++) promptNode = ref(Object.values(wf[promptNode]?.inputs ?? {}).find(Array.isArray))
  for (let i = 0; i < 4 && negativeNode && !isText(negativeNode); i++) negativeNode = ref(Object.values(wf[negativeNode]?.inputs ?? {}).find(Array.isArray))
  if (!isText(promptNode)) promptNode = nodes.find(([, n]) => typeof n.inputs?.text === 'string' && !/negative/i.test(n._meta?.title ?? ''))?.[0]
  const seedNode = nodes.find(([, n]) => typeof n.inputs?.seed === 'number' || typeof n.inputs?.noise_seed === 'number')?.[0]
  const sizeNode = nodes.find(([, n]) => typeof n.inputs?.width === 'number' && typeof n.inputs?.height === 'number')?.[0]
  return { promptNode: isText(promptNode) ? promptNode : undefined, negativeNode: isText(negativeNode) ? negativeNode : undefined, seedNode, sizeNode }
}
const wfPath = (name: string) => join(COMFY_WF, `${name.replace(/[^\w .()-]+/g, '_').slice(0, 80)}.json`)

/** Give a stored voice to Qwen (it forgets cloned voices when it restarts). */
async function registerQwen(name: string) {
  const wav = join(VOICES, `${name}.wav`), txt = join(VOICES, `${name}.txt`)
  if (!existsSync(wav)) return false
  const body = { name, ref_text: existsSync(txt) ? readFileSync(txt, 'utf8') : '', wav_b64: readFileSync(wav).toString('base64') }
  const r = await fetch(`${QWEN}/v1/audio/voices`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }).catch(() => null)
  return Boolean(r?.ok)
}
const CUES = join(DATA, 'studio/cues.json')
for (const d of [ROOTS.library, MODELS, BACKDROPS, SOUNDS]) mkdirSync(d, { recursive: true })
Object.assign(MIME, { '.wav': 'audio/wav', '.mp3': 'audio/mpeg', '.ogg': 'audio/ogg', '.webm': 'audio/webm', '.m4a': 'audio/mp4' })

const LABELS: Record<string, string> = {
  'VRMA_01.vrma': 'Show full body (turn)', 'VRMA_02.vrma': 'Greet / wave', 'VRMA_03.vrma': 'Peace sign',
  'VRMA_04.vrma': 'Shoot / point up', 'VRMA_05.vrma': 'Spin', 'VRMA_06.vrma': 'Hand on hip (model pose)',
  'VRMA_07.vrma': 'Squat', 'talking.vrma': 'Talking (open hands)', 'idle_loop.vrma': 'Idle (breathing loop)',
  'idle_2.vrma': 'Idle 2', 'idle_3.vrma': 'Idle 3', 'idle_4.vrma': 'Idle 4', 'idle_5.vrma': 'Idle 5',
}
const ANIM_TYPES = new Set(['.vrma', '.fbx', '.bvh', '.motion.json']) // .motion.json = studio recordings (mocap / AI motion)

function walk(dir: string, types: Set<string>, out: { p: string, size: number }[] = []) {
  if (!existsSync(dir)) return out
  for (const name of readdirSync(dir)) {
    const p = join(dir, name)
    const st = statSync(p)
    if (st.isDirectory()) walk(p, types, out)
    else if (types.has(extname(name).toLowerCase()) || (types.has('.motion.json') && name.endsWith('.motion.json'))) out.push({ p, size: st.size })
  }
  return out
}

function listAnims() {
  const items: object[] = []
  for (const [source, root] of Object.entries(ROOTS)) {
    for (const { p, size } of walk(root, ANIM_TYPES)) {
      const rel = relative(root, p).split(sep).join('/')
      const parts = rel.split('/')
      // library/mixamo/<category>/<file>  ·  library/imported/<file>  ·  bundled/<file>
      const category = source === 'bundled' ? 'airi' : parts.length >= 3 ? parts[parts.length - 2] : parts.length === 2 ? parts[0] : 'library'
      const file = basename(p)
      const label = LABELS[file] || file.replace(/\.(vrma|fbx|bvh|motion\.json)$/i, '').replace(/\s*\([0-9a-f]{6,}\)$/i, '').replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim()
      items.push({ id: `${source}/${rel}`, label, source, category, type: file.endsWith('.motion.json') ? 'motion' : extname(p).slice(1).toLowerCase(), size })
    }
  }
  return items
}

/** Audio type from the file's first bytes (recordings and downloads often have odd names). */
function sniffAudio(b: Buffer): string | null {
  if (b.length < 12) return null
  if (b.toString('ascii', 0, 4) === 'RIFF' && b.toString('ascii', 8, 12) === 'WAVE') return '.wav'
  if (b.toString('ascii', 0, 3) === 'ID3' || (b[0] === 0xff && (b[1] & 0xe0) === 0xe0)) return '.mp3'
  if (b.toString('ascii', 0, 4) === 'OggS') return '.ogg'
  if (b[0] === 0x1a && b[1] === 0x45 && b[2] === 0xdf && b[3] === 0xa3) return '.webm'
  if (b.toString('ascii', 4, 8) === 'ftyp') return '.m4a'
  return null
}

/** Image type from the file's first bytes. */
function sniffImage(b: Buffer): string | null {
  if (b.length < 12) return null
  if (b[0] === 0x89 && b.toString('ascii', 1, 4) === 'PNG') return '.png'
  if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return '.jpg'
  if (b.toString('ascii', 0, 4) === 'RIFF' && b.toString('ascii', 8, 12) === 'WEBP') return '.webp'
  if (b.toString('ascii', 0, 4) === 'GIF8') return '.gif'
  return null
}

function inside(root: string, rel: string) {
  const p = resolve(root, rel)
  return p.startsWith(resolve(root) + sep) && existsSync(p) ? p : null // blocks ../ traversal
}
function resolveAnim(id: string) {
  const [source, ...rest] = id.split('/')
  return ROOTS[source] ? inside(ROOTS[source], rest.join('/')) : null
}
const safeName = (s: string, ext: string) => {
  const n = basename(s).replace(/[^\w .()-]+/g, '_').slice(0, 120)
  return n.toLowerCase().endsWith(ext) ? n : `${n}${ext}`
}

const json = (res: ServerResponse, obj: unknown, code = 200) => {
  res.writeHead(code, { 'content-type': 'application/json', 'cache-control': 'no-store' })
  res.end(JSON.stringify(obj))
}
const sendFile = (res: ServerResponse, p: string) => {
  res.writeHead(200, { 'content-type': MIME[extname(p).toLowerCase()] || 'application/octet-stream', 'content-length': statSync(p).size, 'cache-control': 'no-store' })
  createReadStream(p).pipe(res)
}
async function readBody(req: IncomingMessage, limit = 300 * 1024 * 1024) {
  const chunks: Buffer[] = []
  let n = 0
  for await (const c of req) { n += c.length; if (n > limit) throw new Error('file too large'); chunks.push(c) }
  return Buffer.concat(chunks)
}

function studioApi(): Plugin {
  return {
    name: 'motion-studio-api',
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const url = new URL(req.url || '/', 'http://x')
        const path = decodeURIComponent(url.pathname)
        if (!path.startsWith('/api/')) return next()
        try {
          if (req.method === 'GET' && path === '/api/anims') return json(res, { items: listAnims() })
          if (req.method === 'GET' && path.startsWith('/api/anim/')) {
            const p = resolveAnim(path.slice('/api/anim/'.length))
            return p ? sendFile(res, p) : json(res, { error: 'not found' }, 404)
          }
          if (req.method === 'POST' && path === '/api/anim') {
            const raw = url.searchParams.get('name') || 'animation.fbx'
            const ext = raw.toLowerCase().endsWith('.motion.json') ? '.motion.json' : extname(raw).toLowerCase()
            if (!ANIM_TYPES.has(ext)) return json(res, { error: 'only .vrma, .fbx, .bvh or .motion.json' }, 400)
            const dir = join(ROOTS.library, url.searchParams.get('folder') === 'recorded' ? 'recorded' : 'imported'); mkdirSync(dir, { recursive: true })
            const name = safeName(raw.replace(/\.motion\.json$/i, ''), ext)
            writeFileSync(join(dir, name), await readBody(req))
            return json(res, { ok: true, id: `library/${url.searchParams.get('folder') === 'recorded' ? 'recorded' : 'imported'}/${name}` })
          }
          if (req.method === 'GET' && path === '/api/models') {
            return json(res, { items: walk(MODELS, new Set(['.vrm'])).map(({ p, size }) => ({ name: relative(MODELS, p).split(sep).join('/'), size })) })
          }
          if (req.method === 'GET' && path.startsWith('/api/model/')) {
            const p = inside(MODELS, path.slice('/api/model/'.length))
            return p ? sendFile(res, p) : json(res, { error: 'not found' }, 404)
          }
          if (req.method === 'POST' && path === '/api/model') {
            const name = safeName(url.searchParams.get('name') || 'model.vrm', '.vrm')
            writeFileSync(join(MODELS, name), await readBody(req))
            return json(res, { ok: true, name })
          }
          if (req.method === 'GET' && path === '/api/backdrops') {
            const items = walk(BACKDROPS, IMAGE_TYPES).map(({ p, size }) => ({ name: relative(BACKDROPS, p).split(sep).join('/'), size, mtime: statSync(p).mtimeMs }))
            return json(res, { items: items.sort((a, b) => b.mtime - a.mtime) })
          }
          if (req.method === 'GET' && path.startsWith('/api/backdrop/')) {
            const p = inside(BACKDROPS, path.slice('/api/backdrop/'.length))
            return p ? sendFile(res, p) : json(res, { error: 'not found' }, 404)
          }
          if (req.method === 'POST' && path === '/api/backdrop') {
            // Judge the image by its bytes, not its name (files like "backdrop for vtuber" have no extension).
            const body = await readBody(req, 60 * 1024 * 1024)
            const ext = sniffImage(body)
            if (!ext) return json(res, { error: 'that file is not a PNG, JPG, WebP or GIF image' }, 400)
            const raw = (url.searchParams.get('name') || 'backdrop').replace(/\.(png|jpe?g|webp|gif)$/i, '')
            const name = safeName(raw, ext)
            writeFileSync(join(BACKDROPS, name), body)
            return json(res, { ok: true, name })
          }
          if (path === '/api/prefs') { // studio settings live here, so they don't depend on which browser opens the studio
            const f = join(DATA, 'studio/prefs.json')
            if (req.method === 'GET') return json(res, existsSync(f) ? JSON.parse(readFileSync(f, 'utf8')) : {})
            if (req.method === 'PUT') { writeFileSync(f, (await readBody(req, 5 * 1024 * 1024)).toString('utf8')); return json(res, { ok: true }) }
          }
          // ---- cloned voices ----
          if (req.method === 'GET' && path === '/api/voices') {
            const items = readdirSync(VOICES).filter(f => f.endsWith('.wav')).map(f => f.slice(0, -4))
            return json(res, { items })
          }
          if (req.method === 'POST' && path === '/api/voices') {
            const b = JSON.parse((await readBody(req, 30 * 1024 * 1024)).toString('utf8'))
            const name = String(b.name || '').toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40)
            if (!name || !b.wav_b64) return json(res, { error: 'need a name and a recording' }, 400)
            const wav = Buffer.from(b.wav_b64, 'base64')
            if (sniffAudio(wav) !== '.wav') return json(res, { error: 'voice clip must be WAV' }, 400)
            writeFileSync(join(VOICES, `${name}.wav`), wav)
            writeFileSync(join(VOICES, `${name}.txt`), String(b.ref_text || ''))
            writeFileSync(join(CB_VOICES, `${name}.wav`), wav)      // Chatterbox: ready immediately
            const qwen = await registerQwen(name)                   // Qwen: only if it's running
            return json(res, { ok: true, name, chatterbox: true, qwen })
          }
          if (req.method === 'POST' && path === '/api/voices/sync') { // re-teach Qwen every stored voice
            const names = readdirSync(VOICES).filter(f => f.endsWith('.wav')).map(f => f.slice(0, -4))
            const done = []
            for (const n of names) if (await registerQwen(n)) done.push(n)
            return json(res, { ok: true, qwen: done })
          }
          // ---- ComfyUI bridge ----
          if (path === '/api/comfy/status' && req.method === 'GET') {
            const base = (url.searchParams.get('url') || 'http://127.0.0.1:8188').replace(/\/+$/, '')
            const r = await fetch(`${base}/system_stats`, { signal: AbortSignal.timeout(3000) }).then(r => r.json()).catch(() => null)
            return json(res, r ? { ok: true, version: r.system?.comfyui_version, python: r.system?.python_version, devices: (r.devices ?? []).map((d: any) => ({ name: d.name, vram: d.vram_total, free: d.vram_free })) } : { ok: false })
          }
          if (path === '/api/comfy/workflows' && req.method === 'GET') {
            const items = readdirSync(COMFY_WF).filter(f => f.endsWith('.json')).map((f) => { const w = JSON.parse(readFileSync(join(COMFY_WF, f), 'utf8')) as ComfyWorkflow; return { name: w.name, promptNode: w.promptNode, negativeNode: w.negativeNode, seedNode: w.seedNode, sizeNode: w.sizeNode, nodes: Object.keys(w.workflow).length } })
            return json(res, { items })
          }
          if (path === '/api/comfy/workflows' && req.method === 'POST') {
            const b = JSON.parse((await readBody(req, 20 * 1024 * 1024)).toString('utf8'))
            let wf = b.workflow
            if (wf?.nodes && wf?.links) return json(res, { error: 'That is the normal workflow file — in ComfyUI use “Save (API)” / “Export (API)” and add that file instead.' }, 400)
            if (!wf || typeof wf !== 'object' || !Object.values(wf).some((n: any) => n?.class_type)) return json(res, { error: 'not a ComfyUI API-format workflow' }, 400)
            const info = analyseWorkflow(wf)
            const item: ComfyWorkflow = { name: String(b.name || 'workflow').slice(0, 80), workflow: wf, ...info }
            writeFileSync(wfPath(item.name), JSON.stringify(item))
            return json(res, { ok: true, ...info })
          }
          if (path === '/api/comfy/workflows' && req.method === 'DELETE') {
            const f = wfPath(url.searchParams.get('name') || '')
            if (existsSync(f)) writeFileSync(f + '.deleted', readFileSync(f)), (await import('node:fs')).unlinkSync(f)
            return json(res, { ok: true })
          }
          if (path === '/api/comfy/run' && req.method === 'POST') {
            const b = JSON.parse((await readBody(req, 65536)).toString('utf8'))
            const base = String(b.url || 'http://127.0.0.1:8188').replace(/\/+$/, '')
            const f = wfPath(String(b.workflow || ''))
            if (!existsSync(f)) return json(res, { error: 'workflow not found' }, 404)
            const w = JSON.parse(readFileSync(f, 'utf8')) as ComfyWorkflow
            const wf = structuredClone(w.workflow)
            if (w.promptNode && b.prompt) wf[w.promptNode].inputs.text = String(b.prompt)
            if (w.negativeNode && typeof b.negative === 'string') wf[w.negativeNode].inputs.text = b.negative
            if (w.seedNode) { const k = 'seed' in wf[w.seedNode].inputs ? 'seed' : 'noise_seed'; wf[w.seedNode].inputs[k] = Number.isFinite(b.seed) && b.seed >= 0 ? b.seed : Math.floor(Math.random() * 2 ** 31) }
            if (w.sizeNode && b.width && b.height) { wf[w.sizeNode].inputs.width = b.width; wf[w.sizeNode].inputs.height = b.height }
            const q = await fetch(`${base}/prompt`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ prompt: wf, client_id: 'motion-studio' }) }).then(r => r.json()).catch(e => ({ error: String(e) }))
            if (!q.prompt_id) return json(res, { error: q.error?.message || q.error || 'ComfyUI refused the workflow', details: q.node_errors }, 502)
            // wait for the result (up to 10 minutes)
            const t0 = Date.now()
            let outputs: any = null
            while (Date.now() - t0 < 600000) {
              await new Promise(r => setTimeout(r, 1500))
              const h = await fetch(`${base}/history/${q.prompt_id}`).then(r => r.json()).catch(() => null)
              const entry = h?.[q.prompt_id]
              if (entry?.status?.status_str === 'error') return json(res, { error: 'ComfyUI reported an error running the workflow' }, 502)
              if (entry?.outputs && Object.keys(entry.outputs).length && entry.status?.completed !== false) { outputs = entry.outputs; break }
            }
            if (!outputs) return json(res, { error: 'timed out waiting for ComfyUI' }, 504)
            const files = Object.values(outputs).flatMap((o: any) => [...(o.images ?? []), ...(o.gifs ?? []), ...(o.videos ?? [])]) as { filename: string, subfolder: string, type: string }[]
            const saved: { name: string, kind: string }[] = []
            for (const file of files.filter(x => x.type === 'output')) {
              const data = Buffer.from(await (await fetch(`${base}/view?${new URLSearchParams({ filename: file.filename, subfolder: file.subfolder, type: file.type })}`)).arrayBuffer())
              const img = sniffImage(data)
              if (img && b.target === 'backdrop') {
                const name = safeName(`comfy ${String(b.prompt || w.name).slice(0, 40)} ${Date.now().toString(36)}`, img)
                writeFileSync(join(BACKDROPS, name), data); saved.push({ name, kind: 'backdrop' })
              }
              else {
                const dir = join(DATA, 'studio/comfy-outputs'); mkdirSync(dir, { recursive: true })
                writeFileSync(join(dir, basename(file.filename)), data); saved.push({ name: basename(file.filename), kind: img ? 'image' : 'file' })
              }
            }
            return json(res, { ok: true, saved, seconds: Math.round((Date.now() - t0) / 1000) })
          }

          // ---- Create background: picture (Z-Image Turbo) -> 2K 360 panorama -> camera move (CamTrol + Wan 1.3B) ----
          // One job at a time (they all need the GPU). ai/create_background.py prints "STEP i/n: ..." and "RESULT {json}".
          if (path.startsWith('/api/bg/')) {
            const job = G.__bgJob as any
            if (req.method === 'GET' && path === '/api/bg/job') return json(res, job ? { ...job, proc: undefined } : { none: true })
            if (req.method === 'GET' && path === '/api/bg/file') {
              const f = inside(MOVES, decodeURIComponent(url.searchParams.get('f') || ''))
              if (!f || !existsSync(f)) return json(res, { error: 'missing' }, 404)
              res.writeHead(200, { 'content-type': 'video/mp4', 'content-length': statSync(f).size }); return createReadStream(f).pipe(res)
            }
            if (req.method === 'GET' && path === '/api/bg/probe') {   // a clip's real frame rate, for frame-by-frame stepping
              const f = inside(MOVES, decodeURIComponent(url.searchParams.get('f') || ''))
              if (!f || !existsSync(f)) return json(res, { error: 'missing' }, 404)
              const r = spawnSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate', '-of', 'csv=p=0', f], { encoding: 'utf8' })
              const [n, d] = String(r.stdout || '').trim().split('/').map(Number)
              return json(res, { fps: n && d ? Math.round(n / d * 1000) / 1000 : null })
            }
            if (req.method === 'GET' && path === '/api/bg/motions') {   // every CamTrol camera motion (ai/camtrol_moves.json)
              return json(res, JSON.parse(readFileSync(join(AI_DIR, 'camtrol_moves.json'), 'utf8')))
            }
            if (req.method === 'GET' && path === '/api/bg/moves') {
              mkdirSync(MOVES, { recursive: true })
              return json(res, { items: readdirSync(MOVES).filter(f => f.endsWith('.mp4')).sort().reverse().slice(0, 12) })
            }
            if (req.method !== 'POST') return json(res, { error: 'not found' }, 404)
            if (job && !job.done) return json(res, { error: `Still working on: ${job.title}` }, 409)
            const b = JSON.parse((await readBody(req)).toString() || '{}')
            const slug = (t: string) => String(t).toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim().split(' ').slice(0, 5).join(' ') || 'background'
            let args: string[], title: string, result: Record<string, string> = {}
            if (path === '/api/bg/image') {
              if (!String(b.prompt || '').trim()) return json(res, { error: 'Describe the place first' }, 400)
              let name = `${slug(b.prompt)}.png`; for (let i = 2; existsSync(join(BACKDROPS, name)); i++) name = `${slug(b.prompt)} ${i}.png`
              args = ['image', join(BACKDROPS, name), '--prompt', String(b.prompt)]; title = 'Making the picture'; result = { backdrop: name }
            } else if (path === '/api/bg/pano') {
              const src = inside(BACKDROPS, String(b.name || ''))
              if (!src || !existsSync(src)) return json(res, { error: 'Pick or make a picture first' }, 400)
              const name = String(b.name).replace(/\.[^.]+$/, '') + ' 360 (2K).png'
              args = ['pano', src, join(BACKDROPS, name), '--room', join(BACKDROPS, '.depth', name.replace(/[\\/]/g, '__') + '.room.json'), '--prompt', String(b.prompt || '')]
              title = 'Making the 360° panorama'; result = { backdrop: name }
            } else if (path === '/api/bg/move') {
              if (!b.image) return json(res, { error: 'Frame a shot of the backdrop first' }, 400)
              // a catalog id or words like "zoom in then pan left" (create_background.py checks it)
              const move = String(b.move || 'pan_left').replace(/[^\w ,+&>→.-]/g, ' ').trim().slice(0, 120) || 'pan_left'
              const engine = b.engine === 'wan' ? 'wan' : 'fast'
              const scale = Math.min(2, Math.max(0.25, Number(b.scale) || 1)), seconds = Math.min(10, Math.max(2, Number(b.seconds) || 4))
              mkdirSync(MOVES, { recursive: true })
              const view = join(MOVES, `.view-${Date.now()}.png`); writeFileSync(view, Buffer.from(String(b.image), 'base64'))
              const out = `${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')} ${move.replace(/[^\w]+/g, ' ').trim().slice(0, 40)}.mp4`
              args = ['move', view, join(MOVES, out), '--move', move, '--engine', engine, '--scale', String(scale), '--seconds', String(seconds), '--prompt', String(b.prompt || '')]
              // ▭ things to add, each in a box drawn on the stage (painted into the starting picture, checked by the watcher)
              for (const ad of (Array.isArray(b.adds) ? b.adds : []).slice(0, 6)) {
                const what = String(ad?.what || '').replace(/[^\w ,.'-]/g, ' ').trim().slice(0, 60)
                const bx = (Array.isArray(ad?.box) ? ad.box : []).map((v: unknown) => Math.min(1, Math.max(0, Number(v) || 0)))
                if (what && bx.length === 4 && bx[2] > bx[0] && bx[3] > bx[1]) args.push('--add-shot', `${what}@${bx.map((v: number) => v.toFixed(4)).join(',')}`)
              }
              // 🎯 a clicked end spot, or ✈ a camera path flown with the keyboard (the fast engine only)
              const tu = Number(b.target?.[0]), tv = Number(b.target?.[1])
              if (Number.isFinite(tu) && Number.isFinite(tv)) args.push('--engine', 'fast', '--target', `${Math.min(1, Math.max(0, tu))},${Math.min(1, Math.max(0, tv))}`)
              else if (b.path && Array.isArray(b.path.t) && b.path.t.length >= 2 && b.path.t.length <= 200) {
                const keys = ['t', 'px', 'py', 'pz', 'yaw', 'pitch', 'roll'], clean: Record<string, number[]> = {}
                for (const k of keys) clean[k] = (Array.isArray(b.path[k]) ? b.path[k] : []).slice(0, 200).map((x: unknown) => Math.max(-1e3, Math.min(1e3, Number(x) || 0)))
                const pf = view.replace(/\.png$/, '.json'); writeFileSync(pf, JSON.stringify({ path: clean }))
                args.push('--engine', 'fast', '--path-file', pf)
              }
              title = 'Making the camera move'; result = { video: out }
            } else return json(res, { error: 'not found' }, 404)
            await freeAllVramForRoom()
            const rp = await pidOnPort(8093); if (rp) { try { process.kill(rp) } catch {} }   // the depth server would hold VRAM
            if (!(await up('http://127.0.0.1:8188/system_stats'))) startComfy()
            const j: any = G.__bgJob = { title, step: 'Starting the AI (ComfyUI)…', log: [], done: false, started: Date.now(), ...result }
            if (!(await waitFor(() => up('http://127.0.0.1:8188/system_stats'), 180000))) { Object.assign(j, { done: true, error: 'ComfyUI didn\'t start (see logs/comfyui.log)' }); return json(res, j) }
            const py = venvPy(join(AI_HOME, 'ComfyUI/.venv'))
            const p = spawn(py, ['-u', join(AI_DIR, 'create_background.py'), ...args], { cwd: AI_DIR })
            const onLine = (line: string) => {
              if (!line.trim()) return
              j.log.push(line); if (j.log.length > 60) j.log.shift()
              const m = line.match(/^STEP (\d+)\/(\d+): (.*)/); if (m) { j.step = m[3]; j.stepN = +m[1]; j.steps = +m[2] }
              if (line.startsWith('RESULT ')) { try { const r = JSON.parse(line.slice(7)); j.seconds = r.seconds } catch {} }
            }
            let buf = ''
            const feed = (d: Buffer) => { buf += d.toString(); const parts = buf.split('\n'); buf = parts.pop() || ''; parts.forEach(onLine) }
            p.stdout.on('data', feed); p.stderr.on('data', feed)
            p.on('close', (code) => {
              j.done = true
              if (code !== 0) { const last = j.log.filter((l: string) => l.startsWith('{')).pop() || j.log.slice(-1)[0] || ''; try { j.error = JSON.parse(last).error } catch { j.error = last || `stopped (${code})` } }
              restoreAfterRoom()
            })
            return json(res, { ok: true, ...result })
          }

          // ---- 360° panorama room box (ai/pano_room.py): walls / floor / ceiling distances for a backdrop ----
          if (req.method === 'GET' && path === '/api/panoroom') {
            const name = decodeURIComponent(url.searchParams.get('name') || '')
            const f = name && join(BACKDROPS, '.depth', name.replace(/[\\/]/g, '__') + '.room.json')
            if (!f || !existsSync(f)) return json(res, { none: true })
            return json(res, JSON.parse(readFileSync(f, 'utf8')))
          }
          // ---- 360° worlds: panorama + fused cube-face depth (ai/pano_depth.py), viewed in /world360.html ----
          if (req.method === 'GET' && path === '/api/world360') {
            const W = join(homedir(), 'motion-ai/worlds', (url.searchParams.get('w') || 'bedroom').replace(/[^a-z0-9_-]/gi, ''))
            const f = ({ pano: 'pano.png', depth: 'pano_depth.f32', meta: 'pano_depth.json' } as Record<string, string>)[url.searchParams.get('f') || '']
            if (!f || !existsSync(join(W, f))) return json(res, { error: 'missing' }, 404)
            res.writeHead(200, { 'content-type': f.endsWith('.png') ? 'image/png' : f.endsWith('.json') ? 'application/json' : 'application/octet-stream' })
            return createReadStream(join(W, f)).pipe(res)
          }

          // ---- 3D from exactly what the camera sees (the backdrop as the user framed it) ----
          if (path.startsWith('/api/depth/view')) {
            const name = decodeURIComponent(url.searchParams.get('name') || '')
            const img = name && inside(BACKDROPS, name)
            if (!img || !existsSync(img)) return json(res, { error: 'No such backdrop image' }, 404)
            const VD = join(BACKDROPS, '.depth', name.replace(/[\\/]/g, '__') + '.view')
            const files: Record<string, string> = { crop: 'crop.png', bg: 'bg.png', depth: 'depth.f32', bgdepth: 'bgdepth.f32' }
            if (req.method === 'GET' && path === '/api/depth/view') {
              if (!existsSync(join(VD, 'meta.json'))) return json(res, { none: true })
              return json(res, JSON.parse(readFileSync(join(VD, 'meta.json'), 'utf8')))
            }
            if (req.method === 'GET' && path === '/api/depth/view-file') {
              const f = files[url.searchParams.get('f') || '']
              if (!f || !existsSync(join(VD, f))) return json(res, { error: 'missing' }, 404)
              res.writeHead(200, { 'content-type': f.endsWith('.png') ? 'image/png' : 'application/octet-stream', 'cache-control': 'no-store' }); return res.end(readFileSync(join(VD, f)))
            }
            if (req.method === 'DELETE' && path === '/api/depth/view') {
              if (existsSync(VD)) for (const f of readdirSync(VD)) { try { unlinkSync(join(VD, f)) } catch {} }
              return json(res, { ok: true })
            }
            if (req.method === 'POST' && path === '/api/depth/view') {
              const body = JSON.parse((await readBody(req, 100 * 1024 * 1024)).toString())
              clearTimeout(G.__roomIdleTimer)
              await freeAllVramForRoom() // nothing else on the graphics card while building
              if (!(await ensureRoomServer())) { restoreAfterRoom(); return json(res, { error: 'The depth service did not start (see logs/room-server.log)' }, 503) }
              const r = await fetch(`${ROOM_URL}/viewdepth`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }).then(r => r.json()).catch(e => ({ error: String(e) }))
              restoreAfterRoom()
              if (r.error) return json(res, r, 500)
              mkdirSync(VD, { recursive: true })
              writeFileSync(join(VD, 'crop.png'), Buffer.from(r.image, 'base64'))
              writeFileSync(join(VD, 'depth.f32'), Buffer.from(r.depth, 'base64'))
              const meta = { box: r.box, W: r.W, H: r.H, gw: r.gw, gh: r.gh, focal: body.focal, cam: body.cam, fov: body.fov, target: body.target, seconds: r.seconds, made: Date.now() }
              writeFileSync(join(VD, 'meta.json'), JSON.stringify(meta))
              return json(res, meta)
            }
          }

          // ---- room builder: fill what a panned view can't see yet, and save it as a new piece of the room ----
          if (path.startsWith('/api/room/')) {
            const name = decodeURIComponent(url.searchParams.get('name') || '')
            const img = name && inside(BACKDROPS, name)
            if (!img || !existsSync(img)) return json(res, { error: 'No such backdrop image' }, 404)
            const PD = join(BACKDROPS, '.depth', name.replace(/[\\/]/g, '__') + '.patches')
            if (req.method === 'GET' && path === '/api/room/patches') {
              if (!existsSync(PD)) return json(res, { patches: [] })
              const items = readdirSync(PD).filter(f => f.endsWith('.json')).map(f => ({ index: Number(f.split('.')[0]), ...JSON.parse(readFileSync(join(PD, f), 'utf8')) })).sort((a, b) => a.index - b.index)
              return json(res, { patches: items })
            }
            if (req.method === 'GET' && path === '/api/room/patch-file') {
              const i = Number(url.searchParams.get('i')), kind = url.searchParams.get('f') || 'png'
              const f = join(PD, `${i}.${kind === 'f32' ? 'f32' : kind === 'mask' ? 'mask.png' : 'png'}`)
              if (!existsSync(f)) return json(res, { error: 'missing' }, 404)
              res.writeHead(200, { 'content-type': kind === 'f32' ? 'application/octet-stream' : 'image/png', 'cache-control': 'no-store' }); return res.end(readFileSync(f))
            }
            if (req.method === 'DELETE' && path === '/api/room/patches') {
              if (existsSync(PD)) for (const f of readdirSync(PD)) { try { unlinkSync(join(PD, f)) } catch {} }
              return json(res, { ok: true })
            }
            if (req.method === 'POST' && path === '/api/room/fixframe') { // "fix and sharpen" the frame the camera sees
              const j = JSON.parse((await readBody(req, 60 * 1024 * 1024)).toString())
              // the original framed picture (what "3D from this view" was made from), else the backdrop image itself
              const viewCrop = join(BACKDROPS, '.depth', name.replace(/[\\/]/g, '__') + '.view', 'crop.png')
              const body = JSON.stringify({ ...j, original: existsSync(viewCrop) ? viewCrop : img })
              clearTimeout(G.__roomIdleTimer)
              await freeAllVramForRoom()
              if (!(await ensureRoomBuilder())) { restoreAfterRoom(); return json(res, { error: 'The image model did not start (see logs/comfyui.log)' }, 503) }
              const r = await fetch(`${ROOM_URL}/fixframe`, { method: 'POST', headers: { 'content-type': 'application/json' }, body }).then(r => r.json()).catch(e => ({ error: String(e) }))
              restoreAfterRoom()
              return json(res, r, r.error ? 500 : 200)
            }
            if (req.method === 'POST' && path === '/api/room/extend') {
              const body = JSON.parse((await readBody(req, 200 * 1024 * 1024)).toString())
              clearTimeout(G.__roomIdleTimer)
              await freeAllVramForRoom()
              if (!(await ensureRoomBuilder())) { restoreAfterRoom(); return json(res, { error: 'The room builder did not start (see logs/room-server.log and comfyui.log)' }, 503) }
              const r = await fetch(`${ROOM_URL}/extend`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ ...body, style: img }) }).then(r => r.json()).catch(e => ({ error: String(e) }))
              restoreAfterRoom()
              if (r.error) return json(res, r, 500)
              mkdirSync(PD, { recursive: true })
              const index = Number.isInteger(body.index) ? body.index : readdirSync(PD).filter(f => f.endsWith('.json')).length
              writeFileSync(join(PD, `${index}.png`), Buffer.from(r.image, 'base64'))
              writeFileSync(join(PD, `${index}.f32`), Buffer.from(r.depth, 'base64'))
              writeFileSync(join(PD, `${index}.mask.png`), Buffer.from(r.mask, 'base64'))
              const meta = { w: r.w, h: r.h, focal: body.focal, cam: body.cam, final: body.flux !== false, seconds: r.seconds }
              writeFileSync(join(PD, `${index}.json`), JSON.stringify(meta))
              return json(res, { index, job: r.job, ...meta })
            }
          }

          // ---- Depth Pro 2 (Apple, research-only licence): backdrop image -> depth map + floor plane + lens, cached per image ----
          if (path.startsWith('/api/depth')) {
            const DEPTH = join(BACKDROPS, '.depth')
            const name = decodeURIComponent(url.searchParams.get('name') || '')
            const img = name && inside(BACKDROPS, name)
            if (!img || !existsSync(img)) return json(res, { error: 'No such backdrop image' }, 404)
            const key = join(DEPTH, name.replace(/[\\/]/g, '__'))
            if (req.method === 'GET' && (path === '/api/depth/bg-bin' || path === '/api/depth/bg-image')) {
              const f = path === '/api/depth/bg-bin' ? `${key}.bg.f32` : `${key}.bg.png`
              if (!existsSync(f)) return json(res, { error: 'no background layer' }, 404)
              res.writeHead(200, { 'content-type': path === '/api/depth/bg-bin' ? 'application/octet-stream' : 'image/png' }); return res.end(readFileSync(f))
            }
            if (req.method === 'GET' && path === '/api/depth/bin') {
              if (!existsSync(`${key}.f32`)) return json(res, { error: 'no depth yet' }, 404)
              res.writeHead(200, { 'content-type': 'application/octet-stream' }); return res.end(readFileSync(`${key}.f32`))
            }
            if (req.method === 'GET' && path === '/api/depth') {
              if (!existsSync(`${key}.json`) || statSync(`${key}.json`).mtimeMs < statSync(img).mtimeMs) return json(res, { cached: false })
              return json(res, { cached: true, ...JSON.parse(readFileSync(`${key}.json`, 'utf8')) })
            }
            if (req.method === 'POST' && path === '/api/depth') {
              const py = venvPy(join(AI_HOME, 'ml-depth-pro-2/.venv'))
              if (!existsSync(py)) return json(res, { error: 'Depth Pro 2 is not installed' }, 409)
              // building a room: nothing else on the graphics card (voice, Chatterbox, Audio2Face, idle builder)
              clearTimeout(G.__roomIdleTimer)
              await freeAllVramForRoom()
              for (const port of [8093, 8188]) { const pid = await pidOnPort(port); if (pid) { try { process.kill(pid) } catch {} } }
              mkdirSync(DEPTH, { recursive: true })
              const out = await new Promise<string>((ok) => {
                let o = ''
                const c = spawn(py, ['-I', join(AI_DIR, 'dp2_depth.py'), img, key, '--size', process.env.DEPTH_PRO_SIZE || 'L'], { stdio: ['ignore', 'pipe', 'ignore'], env: { ...process.env, PYTORCH_CUDA_ALLOC_CONF: 'expandable_segments:True' } })
                c.stdout.on('data', d => { o += d })
                c.on('close', () => ok(o))
              })
              const line = out.trim().split('\n').pop() || ''
              let meta: any
              try { meta = JSON.parse(line); writeFileSync(`${key}.json`, JSON.stringify(meta)) }
              catch { return json(res, { error: 'Depth failed' }, 500) }
              restoreAfterRoom()
              try { return json(res, { cached: true, ...meta }) }
              catch { return json(res, { error: 'Depth failed' }, 500) }
            }
          }

          // ---- Audio2Face-3D: speech audio -> ARKit-52 face weights (CPU, no graphics memory) ----
          if (req.method === 'GET' && path === '/api/a2f') {
            return json(res, { installed: existsSync(venvPy(join(AI_HOME, 'a2f-venv'))) && existsSync(join(AI_HOME, 'Audio2Face-3D-SDK/_data/audio2face-models/audio2face-3d-v2.3-mark/network.onnx')) })
          }
          if (req.method === 'POST' && (path === '/api/a2f' || path === '/api/a2f/live')) {
            const py = venvPy(join(AI_HOME, 'a2f-venv'))
            if (!existsSync(py)) return json(res, { error: 'Audio2Face is not installed' }, 409)
            const wav = await readBody(req, 50 * 1024 * 1024)
            // the always-on service (model stays loaded, GPU when available); start it on first use
            if (!(await up('http://127.0.0.1:8091/health'))) {
              detached(py, [join(AI_DIR, 'a2f_server.py')], AI_DIR)
              await waitFor(() => up('http://127.0.0.1:8091/health'), 30000)
            }
            const target = path === '/api/a2f/live' ? `http://127.0.0.1:8091/live?s=${encodeURIComponent(url.searchParams.get('s') || 'default')}` : 'http://127.0.0.1:8091/face'
            const r = await fetch(target, { method: 'POST', body: wav }).catch(() => null)
            if (r?.ok) { res.writeHead(200, { 'content-type': 'application/json' }); return res.end(Buffer.from(await r.arrayBuffer())) }
            if (path === '/api/a2f/live') return json(res, { error: 'Audio2Face live service not available' }, 503)
            const tmp = join(homedir(), '.cache', `a2f-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`)
            writeFileSync(`${tmp}.wav`, wav)
            const code = await new Promise<number>((resolve) => {
              const c = spawn(py, [join(AI_DIR, 'a2f_face.py'), `${tmp}.wav`, `${tmp}.json`, '--fps', '30'], { stdio: 'ignore' })
              c.on('exit', c2 => resolve(c2 ?? 1)); c.on('error', () => resolve(1))
            })
            const { unlinkSync } = await import('node:fs')
            try { unlinkSync(`${tmp}.wav`) } catch {}
            if (code !== 0 || !existsSync(`${tmp}.json`)) return json(res, { error: 'Audio2Face failed' }, 500)
            const out = readFileSync(`${tmp}.json`, 'utf8'); try { unlinkSync(`${tmp}.json`) } catch {}
            res.writeHead(200, { 'content-type': 'application/json' }); return res.end(out)
          }

          // ---- AI motion ----
          if (req.method === 'GET' && path === '/api/aimotion') {
            const models = Object.fromEntries(Object.entries(AI_MODELS).map(([k, m]) => [k, { installed: existsSync(m.python), adapter: existsSync(m.script) }]))
            return json(res, { models, busy: aiBusy, jobs: [...aiJobs.values()].slice(-10) })
          }
          if (req.method === 'POST' && path === '/api/aimotion/generate') {
            const b = JSON.parse((await readBody(req, 65536)).toString('utf8') || '{}')
            const m = AI_MODELS[b.model]
            if (!m) return json(res, { error: 'unknown model' }, 400)
            if (!existsSync(m.python) || !existsSync(m.script)) return json(res, { error: `${b.model} isn't installed yet` }, 409)
            if (aiBusy) return json(res, { error: 'another generation is running — one at a time on 8 GB cards' }, 409)
            const prompt = String(b.prompt || '').slice(0, 500)
            const slug = (prompt || b.model).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40) || b.model
            const id = `${b.model}-${slug}-${Date.now().toString(36)}`
            const job: AiJob = { id, model: b.model, prompt, status: 'running', pct: 0, msg: 'Starting…', log: [], started: Date.now() }
            aiJobs.set(id, job)
            const args = ['--prompt', prompt, '--duration', String(Math.max(1, Math.min(20, Number(b.duration) || 5))), '--seed', String(Number(b.seed) || 0), '--name', prompt || b.model]
            if (b.from) args.push('--from', String(b.from)); if (b.to) args.push('--to', String(b.to))
            runAiJob(job, args)
            return json(res, { ok: true, id })
          }
          if (req.method === 'GET' && path.startsWith('/api/aimotion/job/')) {
            const j = aiJobs.get(path.split('/').pop()!)
            return j ? json(res, j) : json(res, { error: 'no such job' }, 404)
          }

          // ---- RGB MoCap bridge ----
          if (req.method === 'GET' && path === '/api/rgbmocap') return json(res, await rgbStatus())
          if (req.method === 'POST' && path === '/api/rgbmocap/install') { // optional add-on: only after the user accepts the terms
            const b = JSON.parse((await readBody(req, 4096)).toString('utf8') || '{}')
            if (b.agree !== true) return json(res, { error: 'please accept the terms first' }, 400)
            if (rgbJob?.kind === 'install' && !rgbJob.done) return json(res, { ok: true, already: true })
            rgbJob = { kind: 'install', started: Date.now() }
            const win = process.platform === 'win32'
            const step = (cmd: string, args: string[], cwd?: string) => new Promise<number>((resolve) => {
              const c = spawn(cmd, args, { cwd, stdio: ['ignore', 'pipe', 'pipe'], shell: win })
              const log = (d: Buffer) => { try { writeFileSync(RGB_LOG, d, { flag: 'a' }) } catch {} }
              c.stdout.on('data', log); c.stderr.on('data', log); c.on('exit', code => resolve(code ?? 1)); c.on('error', () => resolve(1))
            })
            ;(async () => {
              writeFileSync(RGB_LOG, `Motion Studio: installing RGB MoCap into ${RGB_DIR}\n`)
              if (!existsSync(join(RGB_DIR, '.git'))) {
                const code = await step('git', ['clone', '--depth', '1', ...(win ? [] : ['-b', 'linux_support']), 'https://github.com/toyxyz/toyxyz_RGBMocap.git', RGB_DIR])
                if (code) { rgbJob = { ...rgbJob!, done: true, ok: false, error: 'download failed (is Git installed?)' }; return }
              }
              const code = win ? await step('cmd', ['/c', 'install.cmd'], RGB_DIR) : await step('sh', ['./install.sh', '--with-blender'], RGB_DIR)
              rgbJob = { ...rgbJob!, done: true, ok: code === 0, error: code ? 'setup failed — see the install log' : undefined }
            })()
            return json(res, { ok: true })
          }
          if (req.method === 'POST' && path === '/api/rgbmocap/models') { // fetch the GVHMR weights (8 GB-friendly pipeline)
            const py = rgbPython()
            if (!py) return json(res, { error: 'RGB MoCap is still installing — try again when setup finishes' }, 409)
            rgbJob = { kind: 'models', started: Date.now() }
            const child = spawn(py, ['-c', 'import sys\nfrom mocap.models import download\nfor k in ("hmr2","vitpose","gvhmr"):\n    print("downloading",k,flush=True); download(k); print("ok",k,flush=True)'], { cwd: RGB_DIR, stdio: ['ignore', 'pipe', 'pipe'] })
            const log = (b: Buffer) => { try { writeFileSync(RGB_MODELS_LOG, b, { flag: 'a' }) } catch {} }
            child.stdout.on('data', log); child.stderr.on('data', log)
            child.on('exit', (code) => { rgbJob = { ...rgbJob!, done: true, ok: code === 0, error: code ? `model download failed (see ${RGB_MODELS_LOG})` : undefined } })
            return json(res, { ok: true })
          }
          if (req.method === 'POST' && path === '/api/rgbmocap/smplx') { // the gated SMPL-X body model the user downloaded
            const body = await readBody(req, 2 * 1024 * 1024 * 1024)
            if (body.length < 1_000_000 || body[0] !== 0x50 || body[1] !== 0x4b) return json(res, { error: 'That is not SMPLX_NEUTRAL.npz (expected the v1.1 neutral NPZ, about 100 MB+)' }, 400)
            const dest = join(RGB_DIR, 'models', GVHMR_FILES.smplx)
            mkdirSync(join(dest, '..'), { recursive: true }); writeFileSync(dest, body)
            return json(res, { ok: true })
          }
          if (req.method === 'POST' && path === '/api/rgbmocap/open') { // hand a video to RGB MoCap
            const name = (url.searchParams.get('name') || 'clip').replace(/[^\w.-]+/g, '_').slice(0, 60)
            mkdirSync(RGB_INPUTS, { recursive: true })
            const video = join(RGB_INPUTS, name)
            writeFileSync(video, await readBody(req, 4 * 1024 * 1024 * 1024))
            const project = join(RGB_DIR, 'projects', name.replace(/\.[^.]+$/, '') + '_' + Date.now().toString(36))
            if (process.platform === 'win32') detached('cmd', ['/c', join(RGB_DIR, 'RGBMoCap.cmd'), '--video', video, '--project', project], RGB_DIR)
            else detached(join(RGB_DIR, 'RGBMoCap.sh'), ['--video', video, '--project', project], RGB_DIR)
            return json(res, { ok: true, video, project })
          }
          if (req.method === 'POST' && path === '/api/rgbmocap/import') { // copy an export into the animation library
            const f = basename(url.searchParams.get('file') || '')
            const src = join(RGB_EXPORTS, f)
            if (!/\.(fbx|bvh)$/i.test(f) || !existsSync(src)) return json(res, { error: 'export not found' }, 404)
            writeFileSync(join(ROOTS.library, 'rgbmocap', f), readFileSync(src))
            return json(res, { ok: true, id: `library/rgbmocap/${f}` })
          }

          // ---- engines ----
          if (req.method === 'GET' && path === '/api/engines') return json(res, await engineStatus())
          if (req.method === 'POST' && path.startsWith('/api/engines/')) {
            const [, , , name, action] = path.split('/')
            const cbDir = join(DATA, 'chatterbox')
            if (name === 'qwen' && action === 'start') {
              await fetch('http://127.0.0.1:8089/unload').catch(() => {}) // make room
              const script = join(homedir(), 'start-pinkie-voice.sh')
              if (existsSync(script)) detached('bash', [script])
              const ok = await waitFor(() => up(`${QWEN}/v1/audio/voices`), 120000)
              if (ok) for (const f of readdirSync(VOICES)) if (f.endsWith('.wav')) await registerQwen(f.slice(0, -4))
              return json(res, { ok, ...(await engineStatus()) })
            }
            if (name === 'qwen' && action === 'stop') {
              const pid = await pidOnPort(8085)
              if (pid) process.kill(pid)
              await waitFor(async () => !(await up(`${QWEN}/v1/audio/voices`)), 10000)
              return json(res, { ok: true, ...(await engineStatus()) })
            }
            if (name === 'chatterbox' && (action === 'start' || action === 'load')) {
              if (!(await up('http://127.0.0.1:8089/health')) && existsSync(venvPy(join(cbDir, 'venv')))) {
                detached(venvPy(join(cbDir, 'venv')), ['server.py'], cbDir)
                await waitFor(() => up('http://127.0.0.1:8089/health'), 30000)
              }
              if (action === 'load') {
                const pid = await pidOnPort(8085)            // Qwen and Chatterbox don't both fit: stop Qwen
                if (pid) { process.kill(pid); await waitFor(async () => !(await up(`${QWEN}/v1/audio/voices`)), 10000) }
                await fetch('http://127.0.0.1:8089/load', { signal: AbortSignal.timeout(180000) }).catch(() => {})
              }
              return json(res, { ok: true, ...(await engineStatus()) })
            }
            if (name === 'chatterbox' && action === 'unload') {
              await fetch('http://127.0.0.1:8089/unload').catch(() => {})
              return json(res, { ok: true, ...(await engineStatus()) })
            }
            return json(res, { error: 'unknown engine action' }, 400)
          }
          // ---- hearing / eyes helpers: forward to the configured servers (avoids browser CORS limits) ----
          if (req.method === 'POST' && path === '/api/forward') {
            const target = url.searchParams.get('to') || ''
            if (!/^https?:\/\//.test(target)) return json(res, { error: 'bad target' }, 400)
            const headers: Record<string, string> = {}
            for (const h of ['content-type', 'authorization']) { const v = req.headers[h]; if (typeof v === 'string') headers[h] = v }
            const r = await fetch(target, { method: 'POST', headers, body: await readBody(req, 40 * 1024 * 1024) }).catch(e => ({ ok: false, status: 502, text: async () => JSON.stringify({ error: String(e) }), headers: new Headers() } as any))
            res.writeHead(r.status, { 'content-type': r.headers.get?.('content-type') || 'application/json' })
            return res.end(Buffer.from(await (r.arrayBuffer ? r.arrayBuffer() : new TextEncoder().encode(await r.text()))))
          }
          if (req.method === 'POST' && path === '/api/log') { // input diagnostics from the page
            console.log('[input]', (await readBody(req, 4096)).toString('utf8'))
            return json(res, { ok: true })
          }
          if (req.method === 'GET' && path === '/api/cues') {
            return json(res, { items: existsSync(CUES) ? JSON.parse(readFileSync(CUES, 'utf8')) : null })
          }
          if (req.method === 'PUT' && path === '/api/cues') {
            const items = JSON.parse((await readBody(req, 5 * 1024 * 1024)).toString('utf8'))
            if (!Array.isArray(items)) return json(res, { error: 'expected a list' }, 400)
            writeFileSync(CUES, JSON.stringify(items, null, 1))
            return json(res, { ok: true, count: items.length })
          }
          if (req.method === 'GET' && path.startsWith('/api/sound/')) {
            const p = inside(SOUNDS, path.slice('/api/sound/'.length))
            return p ? sendFile(res, p) : json(res, { error: 'not found' }, 404)
          }
          if (req.method === 'POST' && path === '/api/sound') {
            const body = await readBody(req, 40 * 1024 * 1024)
            const ext = sniffAudio(body)
            if (!ext) return json(res, { error: 'that file is not WAV, MP3, OGG, WebM or M4A audio' }, 400)
            const raw = (url.searchParams.get('name') || 'sound').replace(/\.(wav|mp3|ogg|webm|m4a)$/i, '')
            const name = safeName(raw, ext)
            writeFileSync(join(SOUNDS, name), body)
            return json(res, { ok: true, name })
          }
          json(res, { error: 'not found' }, 404)
        }
        catch (e) { json(res, { error: String((e as Error).message || e) }, 500) }
      })
    },
  }
}

export default defineConfig({
  plugins: [studioApi()],
  server: {
    watch: { ignored: ['**/profile/**'] },
    proxy: {
      '/tts2': { target: process.env.MOTION_STUDIO_TTS2 || 'http://127.0.0.1:8089', changeOrigin: true, rewrite: p => p.replace(/^\/tts2/, '') },
      '/tts': { target: process.env.MOTION_STUDIO_TTS || 'http://127.0.0.1:8087', changeOrigin: true, rewrite: p => p.replace(/^\/tts/, '') },
    },
  },
})
