# MiniMax H3 custom nodes for ComfyUI

## Install locally or on RunPod

1. Select **Code → Download ZIP** on GitHub and extract the archive.
2. Copy both node folders directly into the `custom_nodes` directory of your active ComfyUI installation. On RunPod, this is often `/workspace/ComfyUI/custom_nodes/`. If you have older copies, move them outside `custom_nodes` first.
3. Check that each folder contains its own `__init__.py` file.

   ```text
   ComfyUI/custom_nodes/
   ├── ComfyUI-H3-ExactMasterMemory/
   │   └── __init__.py
   └── ComfyUI-H3RD-LongEdit/
       └── __init__.py
   ```

4. Activate the Python environment that runs ComfyUI and check the dependencies.

   ```bash
   python -c "import av, cv2; print(cv2.FaceDetectorYN, cv2.DISOpticalFlow_create)"
   ffmpeg -version
   ```

   If PyAV is missing, run `python -m pip install av`. If OpenCV is missing, run `python -m pip install opencv-python-headless`. Install FFmpeg through your system package manager if needed.

5. Optional — Install Whisper and download the English model. Run these commands in the same environment and under the same user account as ComfyUI.

   ```bash
   python -m pip install openai-whisper
   python -c "import whisper; whisper.load_model('small.en', device='cpu')"
   ```

6. Restart ComfyUI and refresh your browser.
