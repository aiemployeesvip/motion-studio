// Turns animation files into three.js clips that drive a VRM's normalized humanoid bones.
//   .vrma  -> official VRM Animation format (three-vrm-animation)
//   .fbx   -> Mixamo rig, retargeted bone-by-bone (works on any VRM 0.x or 1.0 model)
import type { VRM } from '@pixiv/three-vrm'
import { AnimationClip, Quaternion, QuaternionKeyframeTrack, Vector3, VectorKeyframeTrack } from 'three'
import { FBXLoader } from 'three/examples/jsm/loaders/FBXLoader.js'
import { BVHLoader } from 'three/examples/jsm/loaders/BVHLoader.js'
import type { Object3D } from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { createVRMAnimationClip, VRMAnimationLoaderPlugin, type VRMAnimation } from '@pixiv/three-vrm-animation'

export const MIXAMO_TO_VRM: Record<string, string> = {
  mixamorigHips: 'hips', mixamorigSpine: 'spine', mixamorigSpine1: 'chest', mixamorigSpine2: 'upperChest',
  mixamorigNeck: 'neck', mixamorigHead: 'head',
  mixamorigLeftShoulder: 'leftShoulder', mixamorigLeftArm: 'leftUpperArm', mixamorigLeftForeArm: 'leftLowerArm', mixamorigLeftHand: 'leftHand',
  mixamorigLeftHandThumb1: 'leftThumbMetacarpal', mixamorigLeftHandThumb2: 'leftThumbProximal', mixamorigLeftHandThumb3: 'leftThumbDistal',
  mixamorigLeftHandIndex1: 'leftIndexProximal', mixamorigLeftHandIndex2: 'leftIndexIntermediate', mixamorigLeftHandIndex3: 'leftIndexDistal',
  mixamorigLeftHandMiddle1: 'leftMiddleProximal', mixamorigLeftHandMiddle2: 'leftMiddleIntermediate', mixamorigLeftHandMiddle3: 'leftMiddleDistal',
  mixamorigLeftHandRing1: 'leftRingProximal', mixamorigLeftHandRing2: 'leftRingIntermediate', mixamorigLeftHandRing3: 'leftRingDistal',
  mixamorigLeftHandPinky1: 'leftLittleProximal', mixamorigLeftHandPinky2: 'leftLittleIntermediate', mixamorigLeftHandPinky3: 'leftLittleDistal',
  mixamorigRightShoulder: 'rightShoulder', mixamorigRightArm: 'rightUpperArm', mixamorigRightForeArm: 'rightLowerArm', mixamorigRightHand: 'rightHand',
  mixamorigRightHandThumb1: 'rightThumbMetacarpal', mixamorigRightHandThumb2: 'rightThumbProximal', mixamorigRightHandThumb3: 'rightThumbDistal',
  mixamorigRightHandIndex1: 'rightIndexProximal', mixamorigRightHandIndex2: 'rightIndexIntermediate', mixamorigRightHandIndex3: 'rightIndexDistal',
  mixamorigRightHandMiddle1: 'rightMiddleProximal', mixamorigRightHandMiddle2: 'rightMiddleIntermediate', mixamorigRightHandMiddle3: 'rightMiddleDistal',
  mixamorigRightHandRing1: 'rightRingProximal', mixamorigRightHandRing2: 'rightRingIntermediate', mixamorigRightHandRing3: 'rightRingDistal',
  mixamorigRightHandPinky1: 'rightLittleProximal', mixamorigRightHandPinky2: 'rightLittleIntermediate', mixamorigRightHandPinky3: 'rightLittleDistal',
  mixamorigLeftUpLeg: 'leftUpperLeg', mixamorigLeftLeg: 'leftLowerLeg', mixamorigLeftFoot: 'leftFoot', mixamorigLeftToeBase: 'leftToes',
  mixamorigRightUpLeg: 'rightUpperLeg', mixamorigRightLeg: 'rightLowerLeg', mixamorigRightFoot: 'rightFoot', mixamorigRightToeBase: 'rightToes',
}

const LOWER_BODY = ['hips', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'leftToes', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot', 'rightToes']

export async function loadVRMAClip(url: string, vrm: VRM): Promise<AnimationClip> {
  const loader = new GLTFLoader()
  loader.register(parser => new VRMAnimationLoaderPlugin(parser))
  const gltf = await loader.loadAsync(url)
  const anim = (gltf.userData.vrmAnimations as VRMAnimation[] | undefined)?.[0]
  if (!anim) throw new Error('no VRM animation in this file')
  return createVRMAnimationClip(anim, vrm)
}

/** Mixamo-style bone name -> VRM bone (accepts "mixamorig:Hips", "mixamorigHips" and plain "Hips", as RGB MoCap exports). */
function vrmBoneFor(rigName: string) {
  const plain = rigName.replace(/^mixamorig\d*[:_]?/i, '')
  return MIXAMO_TO_VRM[`mixamorig${plain}`]
}

/** Retarget a Mixamo-skeleton clip (FBX or BVH) onto the VRM's normalized bones (rest-pose corrected, hips height scaled). */
function retargetMixamo(source: AnimationClip, rig: Object3D, vrm: VRM): AnimationClip {
  const tracks: (QuaternionKeyframeTrack | VectorKeyframeTrack)[] = []
  const restInv = new Quaternion()
  const parentRest = new Quaternion()
  const q = new Quaternion()
  const v = new Vector3()
  rig.updateMatrixWorld(true)
  let rigHips: Object3D | undefined
  rig.traverse((o) => { if (!rigHips && vrmBoneFor(o.name) === 'hips') rigHips = o })
  const vrmHips = vrm.humanoid.getNormalizedBoneNode('hips')
  vrm.scene.updateMatrixWorld(true)
  // hips height in the clip's own units (first keyframe), so cm (Mixamo FBX) and BVH both scale right
  const hipsTrack = source.tracks.find(t => t.name.endsWith('.position') && vrmBoneFor(t.name.slice(0, t.name.lastIndexOf('.'))) === 'hips')
  const clipHipsY = Math.abs(hipsTrack?.values[1] ?? 0) || Math.abs(rigHips?.position.y ?? 0) || 1
  const hipsScale = vrmHips ? Math.abs(vrmHips.getWorldPosition(v).y - vrm.scene.getWorldPosition(new Vector3()).y) / clipHipsY : 1
  const isVrm0 = vrm.meta?.metaVersion === '0'

  for (const track of source.tracks) {
    const dot = track.name.lastIndexOf('.')
    const rigName = track.name.slice(0, dot).replace(/^.*[\[\]]/, '').replace(/^\.bones\[|\]$/g, '')
    const property = track.name.slice(dot + 1)
    const bone = vrmBoneFor(rigName)
    const nodeName = bone ? vrm.humanoid.getNormalizedBoneNode(bone as any)?.name : undefined
    let rigNode: Object3D | undefined
    rig.traverse((o) => { if (!rigNode && o.name === rigName) rigNode = o })
    if (!nodeName || !rigNode) continue
    if (property === 'position' && bone !== 'hips') continue

    rigNode.getWorldQuaternion(restInv).invert()
    rigNode.parent?.getWorldQuaternion(parentRest)

    if (track instanceof QuaternionKeyframeTrack) {
      const values = track.values.slice()
      for (let i = 0; i < values.length; i += 4) {
        q.fromArray(values, i).premultiply(parentRest).multiply(restInv)
        q.toArray(values, i)
      }
      tracks.push(new QuaternionKeyframeTrack(`${nodeName}.${property}`, track.times as any,
        Array.from(values, (x, i) => (isVrm0 && i % 2 === 0 ? -x : x))))
    }
    else if (track instanceof VectorKeyframeTrack) {
      tracks.push(new VectorKeyframeTrack(`${nodeName}.${property}`, track.times as any,
        Array.from(track.values, (x, i) => (isVrm0 && i % 3 !== 1 ? -x : x) * hipsScale)))
    }
  }
  return new AnimationClip(source.name || 'mixamo', source.duration, tracks)
}

/** Mixamo-skeleton .fbx (Mixamo downloads, RGB MoCap exports) -> clip on the VRM. */
export async function loadMixamoClip(url: string, vrm: VRM): Promise<AnimationClip> {
  const asset = await new FBXLoader().loadAsync(url)
  const source = AnimationClip.findByName(asset.animations, 'mixamo.com') ?? asset.animations[0]
  if (!source) throw new Error('no animation in this FBX')
  return retargetMixamo(source, asset, vrm)
}

/** Mixamo-skeleton .bvh (RGB MoCap "Generic" BVH export) -> clip on the VRM. */
export async function loadBVHClip(url: string, vrm: VRM): Promise<AnimationClip> {
  const { skeleton, clip } = await new BVHLoader().loadAsync(url)
  const root = skeleton.bones[0]
  // BVH tracks are named ".bones[Name].quaternion"; give them plain names
  for (const t of clip.tracks) t.name = t.name.replace(/^\.bones\[([^\]]+)\]/, '$1')
  return retargetMixamo(clip, root, vrm)
}

/** A studio recording (.motion.json): VRM humanoid bone rotations + face curves — plays on any VRM. */
export interface MotionFile {
  format: 'motion-studio/1'
  name: string
  fps: number
  duration: number
  bones: Record<string, { times: number[], quats: number[] }>
  expressions?: Record<string, { times: number[], values: number[] }>
  /** 'world' = each quaternion is the bone's world rotation relative to T-pose (AI generators); default 'local' */
  space?: 'local' | 'world'
  /** optional hips path in metres (AI generators): times + xyz */
  hipsPosition?: { times: number[], values: number[] }
}

export async function loadMotionClip(url: string, vrm: VRM): Promise<AnimationClip> {
  const m = await fetch(url).then(r => r.json()) as MotionFile
  if (m.space === 'world') toLocal(m, vrm)
  const tracks: (QuaternionKeyframeTrack | VectorKeyframeTrack)[] = []
  if (m.hipsPosition?.times.length) {
    const hips = vrm.humanoid.getNormalizedBoneNode('hips')
    vrm.scene.updateMatrixWorld(true)
    const vrmHipsY = hips ? hips.getWorldPosition(new Vector3()).y - vrm.scene.getWorldPosition(new Vector3()).y : 1
    const srcHipsY = Math.abs(m.hipsPosition.values[1]) || 1
    const k = vrmHipsY / srcHipsY
    if (hips) tracks.push(new VectorKeyframeTrack(`${hips.name}.position`, m.hipsPosition.times as any, m.hipsPosition.values.map(v => v * k) as any))
  }
  for (const [bone, t] of Object.entries(m.bones)) {
    const node = vrm.humanoid.getNormalizedBoneNode(bone as any)
    if (node && t.times.length) tracks.push(new QuaternionKeyframeTrack(`${node.name}.quaternion`, t.times as any, t.quats as any))
  }
  const clip = new AnimationClip(m.name || 'recording', m.duration, tracks)
  clip.userData = { expressions: m.expressions ?? {} } // the character plays these with the clip
  return clip
}

/** World-space (T-pose relative) rotations -> local rotations along this VRM's own bone hierarchy. */
function toLocal(m: MotionFile, vrm: VRM) {
  const names = Object.keys(m.bones)
  const nodeToBone = new Map<Object3D, string>()
  for (const b of names) { const n = vrm.humanoid.getNormalizedBoneNode(b as any); if (n) nodeToBone.set(n, b) }
  // nearest ancestor that this file animates (e.g. neck -> upperChest, or chest if the model has no upperChest)
  const parentOf: Record<string, string | null> = {}
  for (const b of names) {
    let p = vrm.humanoid.getNormalizedBoneNode(b as any)?.parent ?? null
    while (p && !nodeToBone.has(p)) p = p.parent
    parentOf[b] = p ? nodeToBone.get(p)! : null
  }
  const world = Object.fromEntries(names.map(b => [b, m.bones[b].quats]))
  const q = new Quaternion(), pq = new Quaternion()
  for (const b of names) {
    const par = parentOf[b]
    const src = world[b], out = new Array<number>(src.length)
    for (let i = 0; i < src.length; i += 4) {
      q.fromArray(src, i)
      if (par) { pq.fromArray(world[par], i).invert(); q.premultiply(pq) }
      q.toArray(out, i)
    }
    m.bones[b] = { times: m.bones[b].times, quats: out }
  }
  m.space = 'local'
}

/** Keep the character planted: drop the hips position track (no walking out of frame). */
export function lockInPlace(clip: AnimationClip) {
  clip.tracks = clip.tracks.filter(t => !t.name.endsWith('.position'))
}

/** Only animate spine, arms, hands, neck and head; legs stay in the base pose. */
export function upperBodyOnly(clip: AnimationClip, vrm: VRM) {
  const blocked = new Set(LOWER_BODY.map(b => vrm.humanoid.getNormalizedBoneNode(b as any)?.name).filter(Boolean))
  clip.tracks = clip.tracks.filter(t => !blocked.has(t.name.slice(0, t.name.lastIndexOf('.'))))
}
