"""The screen and LAN browser share a single in-memory conversation."""

from dataclasses import dataclass
import re
from threading import Event, Lock, Thread
from uuid import uuid4


MAX_TURNS = 12
MAX_TEXT_BYTES = 8192
VIEW_REQUEST = re.compile(
    r"(?:你)?(?:现在)?(?:能|可以)?看(?:到|见|得到)(?:了)?(?:些)?(?:什么|甚麼|啥)|"
    r"(?:看一下|看一眼|看看|描述一下|识别一下)(?:你)?(?:的)?(?:面前|前面|眼前|镜头|周围)|"
    r"(?:面前|前面|眼前|镜头里)(?:有|是)(?:什么|甚麼|啥)|"
    r"(?:用|打开|调用)(?:一下)?摄像头|"
    r"\b(?:what (?:do|can) you see|look in front of you|look through the camera|"
    r"what is in front of you|use the camera)\b", re.IGNORECASE)
NO_CAMERA = re.compile(r"(?:不用|不要|别|不需要)(?:再|去)?(?:拍照|.{0,5}摄像头)|"
                       r"\b(?:don't|do not) use the camera\b", re.IGNORECASE)


class BusyError(RuntimeError):
    pass


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class Frame:
    jpg: bytes
    features: bytes | None = None


class Conversation:
    def __init__(self, engine, media):
        self.engine = engine
        self.media = media
        self._lock = Lock()
        self._closed = Event()
        self._finish_recording = Event()
        self._worker = None
        self._phase = "idle"
        self._revision = 0
        self._notice = ""
        self._messages = []
        self._frames = {}
        self._pending = None

    def snapshot(self):
        with self._lock:
            return {"revision": self._revision, "phase": self._phase,
                    "model": self.engine.status(), "notice": self._notice,
                    "pending_frame": self._pending,
                    "messages": [message.copy() for message in self._messages]}

    def frame(self, frame_id):
        with self._lock:
            frame = self._frames.get(frame_id)
            return frame.jpg if frame is not None else None

    def _change(self, phase, notice=""):
        self._phase = phase
        self._notice = notice
        self._revision += 1

    def _require_idle(self, ready=False):
        if self._phase != "idle" or self._closed.is_set():
            raise BusyError("请等当前操作完成。")
        if ready and self.engine.status() != "ready":
            raise ModelUnavailable("模型还未就绪，请稍后再试。")

    def _launch(self, phase, action, *args, events=None):
        self._change(phase)
        self._worker = Thread(target=self._work, args=(action, args, events),
                              name=f"qwen-{phase}", daemon=True)
        self._worker.start()

    def _work(self, action, args, events):
        notice = ""
        try:
            action(*args)
        except Exception as exc:
            notice = str(exc) or "板端操作失败，请重试。"
            if not self._closed.is_set():
                print(f"QWEN_CHAT_ACTION_ERROR {type(exc).__name__}: {notice}", flush=True)
            if events is not None:
                events.put({"type": "error", "error": notice})
        finally:
            with self._lock:
                self._change("idle", notice)
            if events is not None:
                events.put(None)

    def _prune_frames(self):
        used = {message.get("frame") for message in self._messages}
        used.add(self._pending)
        self._frames = {key: frame for key, frame in self._frames.items() if key in used}

    def capture(self):
        with self._lock:
            self._require_idle()
            self._launch("capturing", self._capture_pending)

    def _capture_pending(self):
        jpg = self.media.capture()
        with self._lock:
            self._pending = uuid4().hex
            self._frames[self._pending] = Frame(jpg)
            self._prune_frames()

    def toggle_voice(self):
        with self._lock:
            if self._phase == "recording":
                self._finish_recording.set()
            else:
                self._require_idle(ready=True)
                self._finish_recording.clear()
                self._launch("recording", self._voice_turn)

    def _voice_turn(self):
        pcm = self.media.record(self._finish_recording)
        if self._closed.is_set():
            return
        with self._lock:
            self._change("transcribing")
        text = self.media.transcribe(pcm)
        if not any(character.isalnum() for character in text):
            raise ValueError("没有识别到语音，请重试。")
        self._answer(text, "voice", None)

    def submit(self, text, events=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("请输入消息。")
        text = text.strip()
        if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
            raise ValueError("这条消息太长，请缩短后再发。")
        with self._lock:
            self._require_idle(ready=True)
            self._launch("replying", self._answer, text, "web", events, events=events)

    def _answer(self, text, source, events):
        user = {"id": uuid4().hex, "role": "user", "content": text, "source": source}
        reply = {"id": uuid4().hex, "role": "assistant", "content": ""}
        with self._lock:
            if self._closed.is_set():
                return
            history = []
            for question, answer in zip(self._messages[::2], self._messages[1::2]):
                if answer["content"] and not answer.get("error"):
                    history.extend((question, answer))
            self._messages.extend((user, reply))
            self._messages = self._messages[-2 * MAX_TURNS:]
            frame_id = self._pending
            auto_capture = frame_id is None and VIEW_REQUEST.search(text) and not NO_CAMERA.search(text)
            self._change("capturing" if auto_capture else "replying")
        try:
            if auto_capture:
                jpg = self.media.capture()
                frame_id = uuid4().hex
                with self._lock:
                    self._frames[frame_id] = Frame(jpg)
            if frame_id:
                with self._lock:
                    user["frame"] = frame_id
                    self._change("encoding")
            prompt = [{"role": message["role"], "content": message["content"],
                       "image": message.get("frame")} for message in (*history, user)]
            ids, limit, dropped, spans = self.engine.prepare_turn(prompt)
            images = []
            for position, image_id in spans:
                frame = self._frames[image_id]
                if frame.features is None:
                    frame.features = self.media.encode(frame.jpg)
                images.append((position, frame.features))
            with self._lock:
                if frame_id == self._pending:
                    self._pending = None
                self._change("replying")
            if events is not None:
                events.put({"type": "start", "dropped_turns": dropped})
            with self.engine.request_lock:
                for event in self.engine.generate(ids, limit, images):
                    with self._lock:
                        if event["type"] == "delta":
                            reply["content"] += event["text"]
                        elif event["type"] == "replace":
                            reply["content"] = event["text"]
                        elif event["type"] == "done":
                            reply["metrics"] = {**event, "dropped_turns": dropped}
                        self._revision += 1
                    if events is not None:
                        events.put(event)
        except Exception as exc:
            with self._lock:
                reply["error"] = str(exc) or "模型没有返回回复。"
            raise
        finally:
            with self._lock:
                self._prune_frames()

    def clear(self):
        with self._lock:
            self._require_idle()
            self._messages.clear()
            self._frames.clear()
            self._pending = None
            self._change("idle")

    def close(self):
        self._closed.set()
        self._finish_recording.set()
        self.media.close()
        self.engine.close()
        with self._lock:
            worker = self._worker
        if worker is not None:
            worker.join(timeout=4)
