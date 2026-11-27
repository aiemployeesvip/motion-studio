"""Motion Studio low-VRAM patch for SplatKit World (8 GB GPUs).

Applied by pipeline._load() to the saved graphs just after loading them; the graph files on disk stay untouched.

pano_v5_api.json      Krea 2 Turbo fp8 (13 GB)  ->  Krea 2 Turbo Q4_K_M GGUF (7.5 GB), same graph otherwise.
sk_dataset*_api.json  Wan 2.1 I2V 14B + Matrix-3D 14B LoRA + lightx2v + CLIP Vision
                      ->  Wan 2.2 TI2V 5B Q8 GGUF + 5B Turbo LoRA + Matrix-3D's 5B LoRA/extra condition
                          (ComfyUI-Matrix3D-5B node, one per camera), Wan22ImageToVideoLatent, Wan 2.2 VAE,
                          UMT5 Q8 GGUF, no CLIP Vision. The 5B runs at its training size 1408x704 and its frames
                          are scaled back to 1440x720 so HiRes composite / SphereSfM get what they expect.
Turn it off by deleting this file (or MOTION_STUDIO_LOWVRAM=0).
"""
import os

KREA_GGUF = 'krea2_turbo-Q4_K_M.gguf'
WAN5B_GGUF = 'Wan2.2-TI2V-5B-Q8_0.gguf'
TURBO_LORA = 'Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors'
PANO5B_LORA = 'pano_video_gen_720p_5b.safetensors'
UMT5_GGUF = 'umt5-xxl-encoder-Q8_0.gguf'
WAN22_VAE = 'wan2.2_vae.safetensors'
W5, H5 = 1408, 704
TURBO_STEPS = 4


def _new_id(g):
    return str(max(int(k) for k in g if k.isdigit()) + 1)


def transform(name, g):
    if os.environ.get('MOTION_STUDIO_LOWVRAM', '1') == '0':
        return g
    if name.startswith('pano_'):
        if g.get('11', {}).get('class_type') == 'UNETLoader':
            g['11'] = {'class_type': 'UnetLoaderGGUF', 'inputs': {'unet_name': KREA_GGUF}, '_meta': {'title': 'Krea 2 Turbo (Q4_K_M, low VRAM)'}}
        return g
    if not name.startswith('sk_dataset'):
        return g

    # ---- shared models ----
    g['4'] = {'class_type': 'UnetLoaderGGUF', 'inputs': {'unet_name': WAN5B_GGUF}, '_meta': {'title': 'Wan 2.2 TI2V 5B (Q8)'}}
    g.pop('5', None)                                               # Matrix-3D 14B LoRA -> applied per camera (5B) below
    g['7'] = {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': ['4', 0], 'lora_name': TURBO_LORA, 'strength_model': 1.0},
              '_meta': {'title': 'Wan 2.2 5B Turbo (speed)'}}
    g['9'] = {'class_type': 'CLIPLoaderGGUF', 'inputs': {'clip_name': UMT5_GGUF, 'type': 'wan'}, '_meta': {'title': 'UMT5-XXL (Q8)'}}
    g['12']['inputs']['vae_name'] = WAN22_VAE
    # no CLIP Vision in the 5B: drop the loader/encoder, give the bundle slot a harmless placeholder (never read)
    g.pop('13', None); g.pop('14', None)
    for n in g.values():
        if n['class_type'] == 'Bundle':
            for k, v in n['inputs'].items():
                if v == ['14', 0]:
                    n['inputs'][k] = ['3', 0]
    if g.get('55', {}).get('class_type') == 'PrimitiveInt':
        g['55']['inputs']['value'] = TURBO_STEPS

    # ---- per camera: 14B masked conditioning -> Matrix-3D 5B node + Wan22ImageToVideoLatent ----
    conds = [k for k, n in g.items() if n['class_type'] == 'SplatKit_WanI2VMaskedConditioning']
    for c in conds:
        ci = g[c]['inputs']
        render = ci['control_video'][0]
        length = int(g.get(render, {}).get('inputs', {}).get('length', 81))
        sampler = next(k for k, n in g.items() if n['class_type'] == 'KSampler' and n['inputs'].get('positive') == [c, 0])
        si = g[sampler]['inputs']
        vid = _new_id(g); g[vid] = {'class_type': 'ImageScale', 'inputs': {'image': ci['control_video'], 'upscale_method': 'lanczos', 'width': W5, 'height': H5, 'crop': 'disabled'}}
        msk = _new_id(g); g[msk] = {'class_type': 'ImageScale', 'inputs': {'image': ci['control_mask'], 'upscale_method': 'bilinear', 'width': W5, 'height': H5, 'crop': 'disabled'}}
        first = _new_id(g); g[first] = {'class_type': 'ImageFromBatch', 'inputs': {'image': [vid, 0], 'batch_index': 0, 'length': 1}}
        m3d = _new_id(g); g[m3d] = {'class_type': 'Matrix3D5BPanoFlyThrough', 'inputs': {'model': si['model'], 'vae': ci['vae'], 'lora_name': PANO5B_LORA,
                                                                                          'strength': 1.0, 'rendered_video': [vid, 0], 'rendered_mask': [msk, 0]},
                                    '_meta': {'title': 'Matrix-3D 5B pano fly-through'}}
        lat = _new_id(g); g[lat] = {'class_type': 'Wan22ImageToVideoLatent', 'inputs': {'vae': ci['vae'], 'width': W5, 'height': H5, 'length': length,
                                                                                         'batch_size': 1, 'start_image': [first, 0]}}
        si['model'] = [m3d, 0]; si['positive'] = ci['positive']; si['negative'] = ci['negative']; si['latent_image'] = [lat, 0]
        del g[c]
        # decoded 5B frames are 1408x704: scale back to 1440x720 for everything downstream
        dec = next(k for k, n in g.items() if n['class_type'] == 'VAEDecode' and n['inputs'].get('samples') == [sampler, 0])
        up = _new_id(g); g[up] = {'class_type': 'ImageScale', 'inputs': {'image': [dec, 0], 'upscale_method': 'lanczos', 'width': 1440, 'height': 720, 'crop': 'disabled'}}
        for k, n in g.items():
            if k == up or n['class_type'] == 'CreateVideo':   # the app's clip preview still reads the raw decode
                continue
            for a, v in n['inputs'].items():
                if v == [dec, 0]:
                    n['inputs'][a] = [up, 0]
    # ---- RAM: his 8K composite peaks near 90 GB of memory; on a 30 GB machine it gets the process OOM-killed.
    # With a 2K panorama the detail ceiling is 2048 px anyway, so composite at 4096 on a 2048 geometry grid.
    for n in g.values():
        if n['class_type'] == 'SplatKit_HiResComposite':
            n['inputs']['output_width'] = int(os.environ.get('MOTION_STUDIO_COMPOSITE_WIDTH', 2048))
            n['inputs']['geom_scale'] = 1
            n['inputs']['prefetch'] = False
    return g
