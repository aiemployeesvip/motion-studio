# Third-party notices

- **SplatKit World** by mickmumpitz (MIT License, Copyright (c) 2026 mickmumpitz).
  `ai/splatkit_lowvram.py` is a modified copy of its `lowvram.py`; `ai/world_*.py` drive its pipeline.
  https://github.com/mickmumpitz (see the SplatKit World repository for the full licence text).
- **MediaPipe** (Google), Apache License 2.0: files in `public/mediapipe/`.
- **three.js** (MIT), **@pixiv/three-vrm** (MIT), **Kalidokit** (MIT): npm dependencies.
- **ComfyUI** (GPL-3.0): the nodes in `comfy_nodes/` are plugins that run inside it.
- Camera trajectory/Plücker code paths are used through ComfyUI's built-in nodes (adapted there from CameraCtrl / VideoX-Fun).
- **Open-Frame-gen** by Prithivi Nair, Prajwal R, Madhav S and Rashmi N Ugarakhod (MIT License, Copyright (c) 2026).
  `ai/frame_gen.py` contains its Nano model code (`src/nano.py`); the weights (`nano_v17_best.pth`) download from
  https://github.com/Deadly-pro/Open-Frame-gen on first use.
- **CamTrol** (Chen Hou, Zhibo Chen, ICLR 2025, https://lifedecoder.github.io/CamTrol/): the camera motion list in
  `ai/camtrol_moves.json` follows its project page; the point-cloud renderer here is our own.
