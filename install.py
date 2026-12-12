"""Install dependencies using the Python interpreter that runs ComfyUI."""
import argparse
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-whisper", action="store_true", help="Skip Whisper and small.en")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    print(f"Python: {sys.executable}", flush=True)
    for package in ("ComfyUI-H3-ExactMasterMemory", "ComfyUI-H3RD-LongEdit"):
        if not (root / package / "__init__.py").is_file():
            sys.exit(f"Incomplete checkout: missing {package}")
        if (root.parent / package / "__init__.py").is_file():
            sys.exit(f"Move the old {package} outside custom_nodes before installing.")
    if not find_spec("torch") or not find_spec("numpy"):
        sys.exit("Run this script with the Python interpreter used by ComfyUI.")

    packages = {"av": "av"}
    if not shutil.which("ffmpeg"):
        packages["imageio_ffmpeg"] = "imageio-ffmpeg"
    if not args.skip_whisper:
        packages["whisper"] = "openai-whisper"
    if not find_spec("cv2"):
        packages["cv2"] = "opencv-python-headless>=4.8"
    missing = [package for module, package in packages.items() if not find_spec(module)]
    if missing:
        # Keep the existing ComfyUI PyTorch and NumPy builds.
        with tempfile.TemporaryDirectory() as directory:
            constraints = Path(directory) / "constraints.txt"
            constraints.write_text("".join(f"{p}=={version(p)}\n" for p in ("numpy", "torch")))
            subprocess.run([sys.executable, "-m", "pip", "install", "-c", str(constraints), *missing], check=True)

    import av
    import cv2
    if not all(hasattr(cv2, key) for key in ("FaceDetectorYN", "DISOpticalFlow_create")):
        sys.exit("Update your OpenCV package to 4.8 or newer and rerun this script.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, "-version"], check=True, stdout=subprocess.DEVNULL)
    print(f"PyAV {av.__version__}, OpenCV {cv2.__version__}, FFmpeg {ffmpeg}")
    if not args.skip_whisper:
        import whisper
        whisper.load_model("small.en", device="cpu")
        print("Whisper small.en loaded successfully.")
    print("Dependencies ready. Restart ComfyUI and refresh your browser.")


if __name__ == "__main__":
    main()
