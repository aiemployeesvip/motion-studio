"""Wan2.2-Fun-5B-Control-Camera support for ComfyUI.

ComfyUI knows the Wan 2.1 / 2.2-A14B Fun camera models (16-channel latent, camera adapter unshuffles 8x). The 5B model uses
the Wan 2.2 48-channel latent at 1/16 resolution: patch_embedding takes 100 channels (48 noise + 4 mask + 48 start-image
latent) and its camera adapter unshuffles 16x (conv in = 24 * 256 = 6144). This registers that model config and adds
Wan22FunCameraImageToVideo, which builds the 48-channel latent + mask. Camera embedding: reuse ComfyUI's WanCameraEmbedding.
"""
import torch, torch.nn as nn
import comfy.supported_models as sm, comfy.model_base as mb, comfy.latent_formats as lf, comfy.utils, comfy.model_management as mm
import node_helpers


class WAN22_5B_Camera(sm.WAN21_T2V):
    unet_config = {"image_model": "wan2.1", "model_type": "camera_2.2", "in_dim": 100}
    latent_format = lf.Wan22

    def __init__(self, unet_config):
        unet_config = dict(unet_config); unet_config["in_dim_control_adapter"] = 96   # conv in = 96*64 = 6144 = 24*16*16
        super().__init__(unet_config)

    def get_model(self, state_dict, prefix="", device=None):
        out = mb.WAN21_Camera(self, image_to_video=True, device=device)
        out.diffusion_model.control_adapter.pixel_unshuffle = nn.PixelUnshuffle(16)
        return out


if WAN22_5B_Camera not in sm.models:
    sm.models.insert(0, WAN22_5B_Camera)


class Wan22FunCameraImageToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"positive": ("CONDITIONING",), "negative": ("CONDITIONING",), "vae": ("VAE",),
                             "width": ("INT", {"default": 704, "min": 32, "max": 4096, "step": 32}),
                             "height": ("INT", {"default": 704, "min": 32, "max": 4096, "step": 32}),
                             "length": ("INT", {"default": 49, "min": 1, "max": 1024, "step": 4}),
                             "batch_size": ("INT", {"default": 1, "min": 1, "max": 16})},
                "optional": {"start_image": ("IMAGE",), "camera_conditions": ("WAN_CAMERA_EMBEDDING",)}}
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "run"
    CATEGORY = "conditioning/video_models"

    def run(self, positive, negative, vae, width, height, length, batch_size, start_image=None, camera_conditions=None):
        T = ((length - 1) // 4) + 1
        dev = mm.intermediate_device()
        latent = torch.zeros([batch_size, 48, T, height // 16, width // 16], device=dev)
        concat = lf.Wan22().process_out(torch.zeros([batch_size, 48, T, height // 16, width // 16], device=dev))
        if start_image is not None:
            start_image = comfy.utils.common_upscale(start_image[:length].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
            enc = vae.encode(start_image[:, :, :, :3])
            concat[:, :, :enc.shape[2]] = enc[:, :, :T]
            mask = torch.ones((1, 1, T * 4, height // 16, width // 16))
            mask[:, :, :start_image.shape[0] + 3] = 0.0
            mask = mask.view(1, T, 4, height // 16, width // 16).transpose(1, 2)
            positive = node_helpers.conditioning_set_values(positive, {"concat_latent_image": concat, "concat_mask": mask})
            negative = node_helpers.conditioning_set_values(negative, {"concat_latent_image": concat, "concat_mask": mask})
        if camera_conditions is not None:
            positive = node_helpers.conditioning_set_values(positive, {"camera_conditions": camera_conditions})
            negative = node_helpers.conditioning_set_values(negative, {"camera_conditions": camera_conditions})
        out = {"samples": latent}
        if start_image is not None:   # also pin frame 0 in the noise latent (like Wan22ImageToVideoLatent)
            nm = torch.ones([1, 1, T, height // 16, width // 16], device=dev); nm[:, :, :enc.shape[2]] = 0.0
            base = torch.zeros_like(latent); base[:, :, :enc.shape[2]] = enc[:, :, :T].to(dev)
            out = {"samples": lf.Wan22().process_out(base) * nm + base * (1 - nm), "noise_mask": nm}
        return (positive, negative, out)


class Wan22CamTrolLatent:
    """CamTrol-style init: the video latent starts as the VAE encoding of point-cloud renders along the camera path
    (sample with denoise < 1 so the model keeps the layout/motion and repairs holes); frame 0 = the real picture, locked."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",), "start_image": ("IMAGE",), "render_video": ("IMAGE",),
                             "width": ("INT", {"default": 832, "min": 32, "max": 4096, "step": 32}),
                             "height": ("INT", {"default": 480, "min": 32, "max": 4096, "step": 32})}}
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "run"
    CATEGORY = "latent/video"

    def run(self, vae, start_image, render_video, width, height):
        up = lambda im: comfy.utils.common_upscale(im.movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)[..., :3]
        vid = up(render_video); n = ((vid.shape[0] - 1) // 4) * 4 + 1; vid = vid[:n].clone()
        vid[0] = up(start_image[:1])[0]
        lat = vae.encode(vid)
        mask = torch.ones([1, 1, lat.shape[2], lat.shape[-2], lat.shape[-1]], device=lat.device); mask[:, :, 0] = 0.0
        return ({"samples": lat, "noise_mask": mask},)


class LoadFramesFromDir:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"directory": ("STRING", {"default": ""}), "pattern": ("STRING", {"default": "f*.png"})}}
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "image"

    def run(self, directory, pattern):
        import glob, numpy as np
        from PIL import Image
        fs = sorted(glob.glob(__import__("os").path.join(directory, pattern)))
        return (torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255 for f in fs])),)


NODE_CLASS_MAPPINGS = {"LoadFramesFromDir": LoadFramesFromDir, "Wan22FunCameraImageToVideo": Wan22FunCameraImageToVideo, "Wan22CamTrolLatent": Wan22CamTrolLatent}
NODE_DISPLAY_NAME_MAPPINGS = {"Wan22FunCameraImageToVideo": "Wan 2.2 Fun 5B Camera Image to Video", "Wan22CamTrolLatent": "Wan 2.2 CamTrol latent (renders as init)"}
