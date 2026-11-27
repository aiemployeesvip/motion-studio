"""Matrix-3D 5B panorama fly-through support for ComfyUI (Wan 2.2 TI2V 5B).

Skywork's Matrix-3D ships a 5B version of its panorama video model (pano_video_gen_720p_5b.safetensors, MIT):
a rank-48 LoRA on q/k/v/o/ffn.0/ffn.2 PLUS a new input layer, `patch_embedding_extra_concate`
(Conv3d 52 -> 3072, kernel 1x2x2). In their DiffSynth code (wan_video_dit_new.py / wan_video_new.py) the
model's first layer becomes

    patch_embedding(latents[48]) + patch_embedding_extra_concate(cond[52])

where cond = concat(mask[4], VAE(rendered fly-through)[48]):
  - the rendered fly-through (the panorama mesh rendered along the camera path, holes black) encoded by the
    Wan 2.2 VAE;
  - the render's visibility mask (1 = rendered, 0 = hole), per frame bilinear-resized to latent size
    (H/16, W/16), first frame repeated 4x, packed 4 frames per latent step -> 4 channels.
Their 5B run: 1408x704, 81 frames, start image = the render's first frame.

ComfyUI's Wan model has no such input, so this node:
  1. applies the LoRA part (ComfyUI already reads the `.lora_A.default.weight` key style),
  2. wraps the model's patch_embedding so it also adds the extra layer applied to the condition.
"""
import torch
import torch.nn.functional as F
import comfy.utils
import comfy.sd
import comfy.model_management
import folder_paths


class _ExtraConcatPatchEmbed(torch.nn.Module):
    """patch_embedding(x) + extra_conv(cond) — only when x is the main video latent (same frames/size as cond)."""

    def __init__(self, orig, extra_w, extra_b, cond):
        super().__init__()
        self.orig = orig
        self.extra_w = extra_w      # [3072, 52, 1, 2, 2] float32 (cpu until first use)
        self.extra_b = extra_b      # [3072]
        self.cond = cond            # [1, 52, T, h, w] float32

    # ComfyUI reads patch_embedding.weight to work out the model's input channels: it must see the original layer
    @property
    def weight(self): return self.orig.weight

    @property
    def bias(self): return self.orig.bias

    def forward(self, x, *args, **kwargs):
        out = self.orig(x, *args, **kwargs)
        c = self.cond
        if x.dim() != 5 or x.shape[2:] != c.shape[2:]:
            return out              # e.g. reference / context latents: leave alone
        dev = out.device
        if self.extra_w.device != dev:
            self.extra_w = self.extra_w.to(dev); self.extra_b = self.extra_b.to(dev); self.cond = self.cond.to(dev)
            c = self.cond
        extra = F.conv3d(c.to(dev, torch.float32), self.extra_w.float(), self.extra_b.float(), stride=self.extra_w.shape[2:])
        return out + extra.to(out.dtype).expand(out.shape[0], -1, -1, -1, -1)


def _mask_channels(mask_frames: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """mask frames [T, H, W] in 0..1 -> [4, T', h, w] exactly like Matrix-3D's WanVideoUnit_MaskVideo."""
    m = F.interpolate(mask_frames[:, None].float(), size=(h, w), mode='bilinear', align_corners=False)[:, 0]  # [T,h,w]
    m = torch.cat([m[:1].repeat(4, 1, 1), m[1:]], dim=0)          # first frame x4
    t4 = m.shape[0] // 4
    m = m[:t4 * 4].view(t4, 4, h, w).transpose(0, 1)               # [4, T', h, w]
    return m


class Matrix3D5BPanoFlyThrough:
    """Apply Matrix-3D's 5B panorama fly-through LoRA + extra conditioning layer to a Wan 2.2 TI2V 5B model."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "vae": ("VAE", {"tooltip": "Wan 2.2 VAE (wan2.2_vae)"}),
            "lora_name": (folder_paths.get_filename_list("loras"), {"tooltip": "pano_video_gen_720p_5b.safetensors"}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            "rendered_video": ("IMAGE", {"tooltip": "the fly-through rendered from the panorama mesh (holes black)"}),
            "rendered_mask": ("IMAGE", {"tooltip": "visibility mask video: white = rendered, black = hole"}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "Matrix-3D"

    def apply(self, model, vae, lora_name, strength, rendered_video, rendered_mask):
        sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", lora_name), safe_load=True)
        extra_w = sd.pop('patch_embedding_extra_concate.weight').float()
        extra_b = sd.pop('patch_embedding_extra_concate.bias').float()
        lora = {('diffusion_model.' + k if not k.startswith('diffusion_model.') else k): v for k, v in sd.items()}
        m, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0)

        # condition: VAE(rendered video) [48] + mask [4]
        frames = rendered_video[..., :3]
        lat = vae.encode(frames)                                   # [1, 48, T', H/16, W/16]
        if lat.dim() == 4: lat = lat.unsqueeze(0)
        _, _, tl, hl, wl = lat.shape
        mk = rendered_mask[..., 0] if rendered_mask.dim() == 4 else rendered_mask
        if mk.shape[0] != frames.shape[0]:
            raise ValueError(f'mask has {mk.shape[0]} frames, video has {frames.shape[0]}')
        msk = _mask_channels(mk.to(lat.device), hl, wl)
        if msk.shape[1] != tl:
            raise ValueError(f'mask packs to {msk.shape[1]} latent frames, video latent has {tl} (use 4k+1 frames, e.g. 81)')
        cond = torch.cat([msk.to(lat.dtype), lat[0]], dim=0)[None].float().cpu()  # [1, 52, T', h, w]
        if extra_w.shape[1] != cond.shape[1]:
            raise ValueError(f'extra layer expects {extra_w.shape[1]} channels, condition has {cond.shape[1]}')

        orig = m.get_model_object('diffusion_model.patch_embedding')
        if isinstance(orig, _ExtraConcatPatchEmbed): orig = orig.orig
        m.add_object_patch('diffusion_model.patch_embedding', _ExtraConcatPatchEmbed(orig, extra_w * 1.0, extra_b * 1.0, cond))
        return (m,)


NODE_CLASS_MAPPINGS = {"Matrix3D5BPanoFlyThrough": Matrix3D5BPanoFlyThrough}
NODE_DISPLAY_NAME_MAPPINGS = {"Matrix3D5BPanoFlyThrough": "Matrix-3D 5B Pano Fly-Through (LoRA + condition)"}
