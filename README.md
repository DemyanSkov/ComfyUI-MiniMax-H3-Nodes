# MiniMax H3 custom nodes for ComfyUI

Includes H3RD LongEdit 2.4.10 and H3 Exact Master Memory 0.11.3.

## Installation

Use a ComfyUI build with native MiniMax H3 support. Move any older standalone copies of these two packs outside `custom_nodes` first.

From your ComfyUI directory, activate the Python environment used by ComfyUI and run:

```bash
git clone https://github.com/DemyanSkov/ComfyUI-MiniMax-H3-Nodes.git custom_nodes/ComfyUI-MiniMax-H3-Nodes
python custom_nodes/ComfyUI-MiniMax-H3-Nodes/install.py
```

Restart ComfyUI and refresh your browser. Keep both packages inside the cloned folder.

## RunPod

Open a terminal in JupyterLab. Adjust the paths to match your pod. For example, if ComfyUI is in `/work/ComfyUI` and its Python environment is in `/work/ai/venv`, run:

```bash
cd /work/ComfyUI/custom_nodes
git clone https://github.com/DemyanSkov/ComfyUI-MiniMax-H3-Nodes.git
/work/ai/venv/bin/python ComfyUI-MiniMax-H3-Nodes/install.py
```

Restart ComfyUI and refresh your browser.

The installer checks PyAV, OpenCV and FFmpeg. It also installs OpenAI Whisper and downloads `small.en` under the current user account. Run it as the same user as ComfyUI. To skip Whisper, add `--skip-whisper` to the installer command.
