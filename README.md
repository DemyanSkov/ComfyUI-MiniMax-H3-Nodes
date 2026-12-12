# MiniMax H3 custom nodes for ComfyUI

These two custom node packs add unique controls for editing longer videos in MiniMax H3 workflows.

- **H3RD LongEdit 2.4.10** detects scene cuts, splits footage into segments, and lets you review or re-render individual segments before stitching them together.
- **H3 Exact Master Memory 0.11.3** carries visual references across segments to help keep faces and colors consistent. It uses the original audio timeline to guide generation and preserves the source soundtrack in the final video.

## Installation

1. Use a ComfyUI build with native MiniMax H3 support. If you already have standalone copies of either pack, move them outside `custom_nodes`.
2. Activate the Python environment that runs ComfyUI. From the ComfyUI directory, run these commands as the same user who runs ComfyUI.

   ```bash
   git clone https://github.com/DemyanSkov/ComfyUI-MiniMax-H3-Nodes.git custom_nodes/ComfyUI-MiniMax-H3-Nodes
   python custom_nodes/ComfyUI-MiniMax-H3-Nodes/install.py
   ```

   The installer checks PyAV, OpenCV and FFmpeg. It also installs OpenAI Whisper and downloads the `small.en` model for English word timing. To skip Whisper, append `--skip-whisper` to the second command.

3. Keep both packs in the cloned folder. Restart ComfyUI and refresh your browser.
