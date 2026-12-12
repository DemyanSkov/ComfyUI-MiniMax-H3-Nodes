# MiniMax H3 — ноды для ComfyUI

## Установка в ComfyUI и на RunPod

1. Скачайте репозиторий через **Code → Download ZIP** и распакуйте архив.
2. Скопируйте обе папки из архива прямо в `ComfyUI/custom_nodes/`. На RunPod используйте каталог активной установки ComfyUI, например `/workspace/ComfyUI/custom_nodes/`. Если ноды уже установлены, предварительно перенесите старые копии за пределы `custom_nodes`.
3. Проверьте структуру папок.

```text
ComfyUI/custom_nodes/
├── ComfyUI-H3-ExactMasterMemory/
│   └── __init__.py
└── ComfyUI-H3RD-LongEdit/
    └── __init__.py
```

4. В терминале с активированным окружением ComfyUI проверьте зависимости.

```bash
python -c "import av, cv2; print(cv2.FaceDetectorYN, cv2.DISOpticalFlow_create)"
ffmpeg -version
```

Если отсутствует PyAV, выполните `python -m pip install av`. Если отсутствует OpenCV, выполните `python -m pip install opencv-python-headless`. При отсутствии FFmpeg установите его через пакетный менеджер системы.

5. Для установки Whisper с английской моделью по желанию выполните в том же окружении от пользователя ComfyUI

```bash
python -m pip install openai-whisper
python -c "import whisper; whisper.load_model('small.en', device='cpu')"
```

6. Перезапустите ComfyUI и обновите страницу браузера.
