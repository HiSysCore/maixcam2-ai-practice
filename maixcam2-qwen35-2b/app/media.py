"""Capture one still or a short recording and run the corresponding board model."""

from io import BytesIO
from pathlib import Path
import os
import subprocess
import sys
from threading import Event, Lock
from time import monotonic


VISION_SIZE = 256
VISION_GRID = VISION_SIZE // 32
HIDDEN_WIDTH = 2048
ASR_ROOT = Path("/root/models/sensevoice-maixcam2")
ASR_MODEL = ASR_ROOT / "sensevoice_ax630c/sensevoice.axmodel"
MAX_RECORD_SECONDS = 12
SAMPLE_RATE = 16000


def image_pixels(source, size=VISION_SIZE):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(source) as original:
        frame = ImageOps.pad(ImageOps.exif_transpose(original).convert("RGB"), (size, size),
                             method=Image.Resampling.BICUBIC, color=(128, 128, 128))
    pixels = np.asarray(frame, dtype=np.float32) / 127.5 - 1
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


class BoardMedia:
    def __init__(self, model_root):
        vision_models = model_root / f"models/vision-{VISION_SIZE}"
        compiled = vision_models / "static"
        self.vision_model = compiled if (compiled / "projection97.axmodel").is_file() else vision_models / "native"
        self._closed = Event()
        self._process_lock = Lock()
        self._process = None

    def capture(self):
        from maix import camera, image

        sensor = camera.Camera(640, 480, image.Format.FMT_RGB888)
        try:
            # Let exposure settle before keeping the single frame shown in chat.
            frame = None
            for _ in range(6):
                if self._closed.is_set():
                    raise RuntimeError("应用正在退出。")
                frame = sensor.read(block_ms=500)
            if frame is None:
                raise RuntimeError("摄像头没有返回画面。")
            return bytes(frame.to_jpeg(quality=88).to_bytes())
        finally:
            sensor.close()

    def record(self, finish):
        from maix import audio

        recorder = audio.Recorder(sample_rate=SAMPLE_RATE, channel=1, block=False)
        buffer = bytearray()
        try:
            recorder.reset()
            end = monotonic() + MAX_RECORD_SECONDS
            while not self._closed.is_set() and monotonic() < end:
                finish.wait(0.05)
                buffer.extend(bytes(recorder.record(-1)))
                if finish.is_set():
                    break
        finally:
            recorder.finish()
        return bytes(buffer)

    def transcribe(self, pcm):
        if len(pcm) < SAMPLE_RATE // 2:
            raise ValueError("录音太短，请说完后再按结束。")
        if not ASR_MODEL.is_file():
            raise RuntimeError("板端的 SenseVoice 模型不可用。")
        return self._infer("speech", pcm).decode("utf-8").strip()

    def encode(self, jpeg):
        if not (self.vision_model / "parameters.npz").is_file():
            raise RuntimeError("板端的 Qwen 视觉模型尚未安装。")
        features = self._infer("vision", jpeg, str(self.vision_model))
        if len(features) != VISION_GRID**2 * HIDDEN_WIDTH * 2:
            raise RuntimeError("视觉模型输出尺寸有误。")
        return features

    def _infer(self, mode, data, *args):
        command = [sys.executable, str(Path(__file__).resolve()), mode, *args]
        with self._process_lock:
            if self._closed.is_set():
                raise RuntimeError("应用正在退出。")
            process = self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            result, log = process.communicate(data, timeout=90 if mode == "vision" else 45)
            if process.returncode:
                print(f"QWEN_MEDIA_ERROR {mode} {log.decode(errors='replace').strip()[-3000:]}", flush=True)
                raise RuntimeError("语音识别失败。" if mode == "speech" else "图片编码失败。")
            return result
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.communicate()
            raise RuntimeError("板端语音或视觉处理超时。") from exc
        finally:
            with self._process_lock:
                self._process = None

    def close(self):
        self._closed.set()
        with self._process_lock:
            process = self._process
            if process is not None and process.poll() is None:
                process.terminate()


def transcribe_pcm(data):
    import numpy as np

    waveform = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
    if not waveform.size or float(np.max(np.abs(waveform))) < 0.005:
        return b""
    # Use the model shipped with the board from a private process.
    sys.path.insert(0, str(ASR_ROOT))
    from SenseVoiceAx import SenseVoiceAx

    model = SenseVoiceAx(str(ASR_MODEL), max_len=256, beam_size=3, language="auto", use_itn=True)
    return "".join(model.infer_waveform(waveform)).encode("utf-8")


def vision_features(data, model_path):
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    import numpy as np
    from vision import image_features, to_bf16

    features = image_features(image_pixels(BytesIO(data)), model_path)
    features = np.ascontiguousarray(features, dtype=np.float32).reshape(VISION_GRID**2, HIDDEN_WIDTH)
    if not np.isfinite(features).all():
        raise RuntimeError("Invalid image features")
    return to_bf16(features).tobytes()


def main():
    # Native AXEngine messages go to stderr while stdout carries only the result.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as result:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        data = sys.stdin.buffer.read()
        if sys.argv[1] == "speech":
            output = transcribe_pcm(data)
        else:
            output = vision_features(data, sys.argv[2])
        result.write(output)


if __name__ == "__main__":
    main()
