"""Keep the MaixCAM2 inference runner resident and stream its verified tokens."""

import json
import os
from pathlib import Path
from queue import Empty, Queue
import struct
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from uuid import uuid4

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from media import HIDDEN_WIDTH, VISION_GRID
from repeat_profile import StructurePolicy


APP_DIR = Path(__file__).resolve().parent
MODEL_ROOT = Path("/root/qwen35-2b-eval")
# The compiled AXModel has 256 positions and reserves four for the verifier.
CONTEXT = 252
MAX_REPLY = 96
MODEL_VOCABULARY = 248320
HISTORY_REPLY_RESERVE = 64
MIN_REPLY = 24
STOP_MARKERS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")
IMAGE_TOKEN = 248056


class ChatEngine:
    def __init__(self, model_root=MODEL_ROOT):
        self.model_root = Path(model_root)
        self.request_lock = Lock()
        self._process_lock = Lock()
        self._score_lock = Lock()
        self._stopping = Event()
        self._records = Queue()
        self._process = None
        self._phase = "loading"
        self._score_request = None
        self._media = TemporaryDirectory(prefix="qwen-media-")
        self.repeat_policy = None
        self.deployment_info = {}

    def start(self):
        Thread(target=self._run, name="qwen-runner", daemon=True).start()

    def status(self):
        if self._stopping.is_set():
            return "offline"
        if self._phase == "ready" and self.request_lock.locked():
            return "busy"
        return self._phase

    def _decoder(self):
        preset = APP_DIR / "model/frozen-deployment.json"
        if not preset.exists():
            return "models/speed-p4-buffered-eight", "models/speed-p4-append-eight"
        config = json.loads(preset.read_text(encoding="utf-8"))
        decoder = self.model_root / config["decoder_dir"]
        manifest = json.loads((decoder / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["checkpoint_step"] != config["checkpoint_step"]
                or manifest["attention_scales_sha256"] != config["attention_scales_sha256"]
                or len(manifest["layers"]) != 24):
            raise ValueError("Frozen decoder manifest does not match the installed chat profile.")
        self.repeat_policy = StructurePolicy(self.tokenizer, config["profile"])
        self.deployment_info = {"checkpoint_step": config["checkpoint_step"], "decode_profile": config["method"]}
        return str(decoder), str(decoder)

    def _answer_penalties(self, process, record):
        with self._score_lock:
            request = self._score_request
        if self.repeat_policy is None or request is None or request[0] != record["case"]:
            raise RuntimeError("Unexpected decoding score request.")
        rows = record["rows"]
        if not isinstance(rows, list) or not 1 <= len(rows) <= 4:
            raise ValueError("Unexpected decoder row count.")
        fields = ["scores", record["case"], str(len(rows))]
        for previous in rows:
            if (not isinstance(previous, list) or len(previous) > MAX_REPLY
                    or any(type(token) is not int or not 0 <= token < MODEL_VOCABULARY for token in previous)):
                raise ValueError("Invalid decoder prefix.")
            penalties = {} if request[1] else self.repeat_policy.penalties(previous)
            fields.append(str(len(penalties)))
            for token, penalty in sorted(penalties.items()):
                fields.extend((str(token), format(penalty, ".9g")))
        process.stdin.write(" ".join(fields) + "\n")
        process.stdin.flush()

    def _run(self):
        try:
            self.tokenizer = Tokenizer.from_file(str(APP_DIR / "model/tokenizer.json"))
            self.template = ImmutableSandboxedEnvironment().from_string(
                (APP_DIR / "model/chat_template.jinja").read_text(encoding="utf-8"))
            self.stop_ids = tuple(self.tokenizer.token_to_id(marker) for marker in STOP_MARKERS)
            if None in self.stop_ids:
                raise RuntimeError("Missing Qwen stop token")
            target_dir, append_dir = self._decoder()
            env = os.environ.copy()
            env.update({
                "LD_LIBRARY_PATH": "/opt/lib",
                "Q35_DRAFTS": "3",
                "Q35_MEDIA_DIR": self._media.name,
                "Q35_STOP_TOKENS": " ".join(map(str, self.stop_ids)),
                "Q35_PRESENCE_PENALTY": "0",
                "Q35_CACHED_SCORES": "1",
                "Q35_CACHED_RERANK": "1",
                "Q35_DRAFT_HISTORY": "1",
                "Q35_DRAFT_REPETITION": "1",
                "Q35_PIPELINED_HEAD": "1",
                "Q35_PIPELINED_COMMIT": "1",
                "Q35_RESIDENT_EMBEDDING": "1",
                # Limit the embedding cache to leave CMM headroom for the camera.
                "Q35_RESIDENT_EMBEDDING_MIB": "512",
                "Q35_TARGET32": "1",
                "Q35_CPU_GDN_FLUSH": "1",
                "Q35_GDN_APPEND_DIR": append_dir,
                "Q35_LATE_DRAFT_MODEL": "models/draft-speed-pruned-qat/mtp_w4_t1.axmodel",
                "Q35_LATE_HEAD_DIR": "models/head-draft-pruned-shortlist",
            })
            if self.repeat_policy is None:
                env["Q35_STOP_REPEATS"] = "1"
                env.pop("Q35_STRUCTURE_PROFILE", None)
            else:
                env["Q35_STRUCTURE_PROFILE"] = "1"
                env.pop("Q35_STOP_REPEATS", None)
            runner = APP_DIR / "bin/qwen_chat_runner"
            # The Maix app installer copies auxiliary files without execute bits.
            if not os.access(runner, os.X_OK):
                runner.chmod(0o755)
            args = [
                str(runner), ".", target_dir,
                "models/head-compact-pca512", "/dev/stdin", "models/draft-speed-dual4",
                "models/head-draft-board", "16",
            ]
            with self._process_lock:
                if self._stopping.is_set():
                    return
                process = self._process = subprocess.Popen(
                    args, cwd=self.model_root, env=env, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    encoding="utf-8", errors="replace", bufsize=1)
            with process.stdin, process.stdout:
                for line in process.stdout:
                    if not line.startswith('{"kind":'):
                        if line.strip():
                            print(line.rstrip(), flush=True)
                        continue
                    record = json.loads(line)
                    if record["kind"] == "loaded":
                        self._phase = "ready"
                        print(f"QWEN_MODEL_READY pid={process.pid} load_ms={record['ms']}", flush=True)
                    elif record["kind"] == "penalties":
                        self._answer_penalties(process, record)
                    elif record["kind"] in ("prompt", "round", "summary"):
                        self._records.put(record)
                code = process.wait()
                if not self._stopping.is_set():
                    raise RuntimeError(f"Inference runner exited with code {code}")
        except (OSError, ValueError, RuntimeError, TemplateError) as exc:
            if not self._stopping.is_set():
                print(f"QWEN_MODEL_ERROR {exc}", flush=True)
                self._phase = "error"
        finally:
            self._terminate()
            self._records.put(None)

    def prepare(self, messages):
        ids, limit, dropped, _ = self.prepare_turn(messages)
        return ids, limit, dropped

    def prepare_turn(self, messages):
        kept = messages
        while True:
            formatted = []
            images = []
            for message in kept:
                content = message["content"]
                if frame := message.get("image"):
                    images.append(frame)
                    content = [{"type": "image"}, {"type": "text", "text": content}]
                formatted.append({"role": message["role"], "content": content})
            prompt = self.template.render(
                messages=formatted, tools=None, add_generation_prompt=True, enable_thinking=False)
            ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
            available = CONTEXT - len(ids) - len(images) * (VISION_GRID**2 - 1)
            if len(kept) == 1 or available >= HISTORY_REPLY_RESERVE:
                break
            kept = kept[2:]
        if available < MIN_REPLY:
            raise ValueError("这条消息超过板端上下文容量，请缩短后再发。")
        spans = []
        if images:
            if ids.count(IMAGE_TOKEN) != len(images):
                raise ValueError("消息中包含保留的图像标记。")
            expanded = []
            image_ids = iter(images)
            for token in ids:
                if token == IMAGE_TOKEN:
                    spans.append((len(expanded), next(image_ids)))
                    expanded.extend([token] * VISION_GRID**2)
                else:
                    expanded.append(token)
            ids = expanded
        return ids, min(MAX_REPLY, available), (len(messages) - len(kept)) // 2, spans

    def generate(self, prompt_ids, max_reply, images=()):
        process = self._process
        if self._phase != "ready" or self._stopping.is_set() or process is None:
            raise RuntimeError("模型当前不可用。")
        request_id = uuid4().hex
        sidecar = Path(self._media.name) / f"{request_id}.vision"
        if self.repeat_policy is not None:
            with self._score_lock:
                self._score_request = (request_id, self.repeat_policy.protected(prompt_ids))
        try:
            if images:
                with sidecar.open("wb") as output:
                    output.write(struct.pack("<I", len(images)))
                    for start, features in images:
                        if len(features) != VISION_GRID**2 * HIDDEN_WIDTH * 2:
                            raise ValueError("图像特征尺寸有误。")
                        output.write(struct.pack("<III", start, VISION_GRID, VISION_GRID))
                        output.write(features)
            yield from self._generate_request(process, request_id, prompt_ids, max_reply)
        finally:
            if images:
                sidecar.unlink(missing_ok=True)
            with self._score_lock:
                self._score_request = None

    def _generate_request(self, process, request_id, prompt_ids, max_reply):
        incoming = DecodeStream(skip_special_tokens=True)
        generated_ids = []
        try:
            process.stdin.write(f"{request_id} {max_reply} " + " ".join(map(str, prompt_ids)) + "\n")
            process.stdin.flush()
        except (OSError, ValueError) as exc:
            raise RuntimeError("推理进程已停止。") from exc
        first_ms = None
        while True:
            try:
                record = self._records.get(timeout=30)
            except Empty as exc:
                self._phase = "error"
                self._terminate()
                raise RuntimeError("等待模型回复超时。") from exc
            if record is None or self._stopping.is_set():
                raise RuntimeError("推理进程已停止。")
            if record["case"] != request_id:
                self._phase = "error"
                self._terminate()
                raise RuntimeError("推理输出与当前请求不匹配。")
            kind = record["kind"]
            if kind == "summary":
                if record["finish_reason"] == "repeat":
                    kept_text = self.tokenizer.decode(
                        generated_ids[:record["keep_tokens"]], skip_special_tokens=True)
                    yield {"type": "replace", "text": kept_text.rstrip()}
                done = {"type": "done", "finish": record["finish_reason"],
                        "tokens": record["new_tokens"], "decode_tps": record["tokens_per_second"],
                        "first_ms": first_ms}
                if "penalized_scores" in record:
                    done["penalized_scores"] = record["penalized_scores"]
                yield done
                return
            if kind == "prompt":
                first_ms = record["ttft_ms"]
                ids = (record["id"],)
            else:
                ids = record["ids"]
            visible_ids = [token for token in ids if token not in self.stop_ids]
            generated_ids.extend(visible_ids)
            text = "".join(incoming.step(self.tokenizer, token) or "" for token in visible_ids)
            if text:
                yield {"type": "delta", "text": text}

    def _terminate(self):
        with self._process_lock:
            process = self._process
            if process is None or process.poll() is not None:
                return
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def close(self):
        self._stopping.set()
        self._records.put(None)
        self._terminate()
        self._media.cleanup()
