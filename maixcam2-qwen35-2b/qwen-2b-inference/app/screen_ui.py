"""Touch interface for the shared chat on the MaixCAM2 display."""

from io import BytesIO
from pathlib import Path
from time import monotonic, sleep

from maix import app, err, image


STATUS = {
    "loading": "正在加载模型", "ready": "模型就绪", "error": "模型启动失败",
    "capturing": "正在拍照", "recording": "正在录音", "transcribing": "正在识别语音",
    "encoding": "正在分析照片", "replying": "正在回复", "busy": "正在回复", "offline": "正在退出",
}
BACKGROUND = image.Color.from_rgb(240, 245, 247)
WHITE = image.COLOR_WHITE
INK = image.Color.from_rgb(21, 38, 54)
MUTED = image.Color.from_rgb(79, 99, 112)
ACCENT = image.Color.from_rgb(5, 105, 91)
USER = image.Color.from_rgb(217, 239, 231)
DISABLED = image.Color.from_rgb(224, 232, 235)
ERROR = image.Color.from_rgb(151, 43, 61)


class ChatScreen:
    def __init__(self, screen, touch, conversation, url):
        self.screen = screen
        self.touch = touch
        self.conversation = conversation
        self.url = url
        self.width, self.height = screen.width(), screen.height()
        self.margin = 12
        self.top = 55
        self.bottom = self.height - 55
        self.line = 23
        self.page = "chat"
        self.offset = 0
        self.max_offset = 0
        self.buttons = {}
        self._thumbs = {}
        self._wrapped = {}
        self._touch_error = ""
        self.font = "qwen_chat_cn"
        font_path = Path(app.get_font_path()) / "SourceHanSansCN-Regular.otf"
        if image.load_font(self.font, str(font_path), size=20) != err.Err.ERR_NONE:
            self.font = ""

    def _text(self, canvas, x, y, value, color=INK, scale=1):
        canvas.draw_string(x, y, value, color=color, scale=scale, font=self.font)

    def _size(self, value, scale=1):
        return image.string_size(value, scale=scale, font=self.font).width()

    def _wrap(self, text, limit):
        lines = []
        for paragraph in text.split("\n"):
            line = ""
            for char in paragraph:
                if line and self._size(line + char) > limit:
                    lines.append(line)
                    line = ""
                line += char
            lines.append(line)
        return lines

    def _button(self, canvas, action, label, box, color, enabled):
        x, y, width, height = box
        canvas.draw_rect(*box, color=color if enabled else DISABLED, thickness=-1)
        self._text(canvas, x + (width - self._size(label)) // 2, y + (height - 24) // 2,
                   label, WHITE if enabled else MUTED)
        if enabled:
            self.buttons[action] = box

    def _button_row(self, canvas, buttons):
        gap = 8
        width = (self.width - 2 * self.margin - (len(buttons) - 1) * gap) // len(buttons)
        for i, (action, label, color, enabled) in enumerate(buttons):
            x, y = self.margin + i * (width + gap), self.bottom + 5
            self._button(canvas, action, label, (x, y, width, 42), color, enabled)

    def _thumbnail(self, frame_id, bounds):
        from PIL import Image

        key = (frame_id, bounds)
        if key not in self._thumbs:
            jpg = self.conversation.frame(frame_id)
            if jpg is None:
                return None
            with Image.open(BytesIO(jpg)) as source:
                photo = source.convert("RGB")
                photo.thumbnail(bounds, Image.Resampling.BILINEAR)
            self._thumbs[key] = image.from_bytes(photo.width, photo.height,
                                                  image.Format.FMT_RGB888, photo.tobytes())
        return self._thumbs[key]

    def _history(self, canvas, state, bottom):
        width = self.width - 2 * self.margin
        height = bottom - self.top
        area = image.Image(width, height, bg=BACKGROUND)
        layout = []
        for message in state["messages"]:
            label = "Qwen" if message["role"] == "assistant" else "你"
            if message.get("source") == "voice":
                label = "你 · 语音"
            text = message["content"] or message.get("error") or (
                "没有可显示的回复。" if message.get("metrics") else "正在准备回复…")
            key = message["id"]
            cached = self._wrapped.get(key)
            if cached is None or cached[0] != text:
                cached = self._wrapped[key] = (text, self._wrap(text, width - 26))
            lines = cached[1]
            photo_height = 99 if message.get("frame") else 0
            row_height = 34 + photo_height + len(lines) * self.line
            layout.append((message, label, lines, photo_height, row_height))

        if not layout:
            for i, line in enumerate(self._wrap("可以拍一张照片，或直接语音提问。", width - 20)):
                self._text(area, 9, 12 + self.line * i, line, MUTED)
        total = sum(row[-1] + 7 for row in layout)
        self.max_offset = max(0, total - height)
        self.offset = min(self.offset, self.max_offset)
        y = -self.max_offset + self.offset
        for message, label, lines, photo_height, row_height in layout:
            if y + row_height > 0 and y < height:
                is_user = message["role"] == "user"
                area.draw_rect(0, y, width, row_height, color=USER if is_user else WHITE, thickness=-1)
                self._text(area, 10, y + 5, label, ACCENT if is_user else MUTED, 0.8)
                if photo_height and y + 26 + 96 > 0 and y + 26 < height:
                    photo = self._thumbnail(message["frame"], (128, 96))
                    if photo is not None:
                        area.draw_image(10, y + 26, photo)
                color = ERROR if message.get("error") else INK
                for i, line in enumerate(lines):
                    line_y = y + 26 + photo_height + self.line * i
                    if -self.line < line_y < height:
                        self._text(area, 10, line_y, line, color)
            y += row_height + 7
        canvas.draw_image(self.margin, self.top, area)
        ids = {message["id"] for message in state["messages"]}
        frames = {message.get("frame") for message in state["messages"]} | {state["pending_frame"]}
        self._wrapped = {id: item for id, item in self._wrapped.items() if id in ids}
        self._thumbs = {key: item for key, item in self._thumbs.items() if key[0] in frames}

    def _chat(self, canvas, state):
        phase = state["phase"]
        status = STATUS[phase if phase != "idle" else state["model"]]
        new_label = "新对话"
        new_width = self._size(new_label) + 24
        new_x = self.width - self.margin - new_width
        can_clear = phase == "idle" and bool(state["messages"] or state["pending_frame"])
        self._button(canvas, "new_chat", new_label, (new_x, 5, new_width, 39), INK, can_clear)
        self._text(canvas, new_x - 10 - self._size(status, 0.86), 18, status, MUTED, 0.86)
        pending = state["pending_frame"]
        if len(state["messages"]) >= 2 and pending == state["messages"][-2].get("frame") and phase != "idle":
            pending = None
        recent = state["messages"][-1] if state["messages"] else {}
        notice = self._touch_error or (state["notice"] if not recent.get("error") else "")
        bottom = self.bottom - 5 - (49 if pending else 0) - (25 if notice else 0)
        self._history(canvas, state, bottom)
        if pending:
            photo = self._thumbnail(pending, (56, 42))
            if photo is not None:
                canvas.draw_image(self.margin + 2, bottom + 3, photo)
            self._text(canvas, self.margin + 66, bottom + 11, "照片已就绪，随下一条消息发送", ACCENT, 0.8)
            bottom += 49
        if notice:
            self._text(canvas, self.margin + 3, bottom + 2,
                       self._wrap(notice, self.width - 2 * self.margin)[0], ERROR, 0.85)
        self._button_row(canvas, (
            ("capture", "摄像头采集", ACCENT, phase == "idle"),
            ("voice", "结束录音" if phase == "recording" else "语音输入", ACCENT,
             phase == "recording" or (phase == "idle" and state["model"] == "ready")),
            ("url", "网址", INK, True),
        ))

    def render(self, state):
        self.buttons.clear()
        canvas = image.Image(self.width, self.height, bg=BACKGROUND)
        canvas.draw_rect(0, 0, self.width, 49, color=WHITE, thickness=-1)
        self._text(canvas, self.margin + 2, 12, "Qwen 对话", INK, 1.15)
        if self.page == "url":
            self._text(canvas, self.margin + 5, self.top + 36, "在同一局域网的浏览器打开", MUTED)
            address = self.url or "请先在设置中连接 Wi-Fi 或网线"
            scale = min(1.17, (self.width - 2 * self.margin - 10) / self._size(address))
            self._text(canvas, self.margin + 5, self.top + 74, address, ACCENT, scale)
            self._button_row(canvas, (("back", "返回对话", INK, True), ("exit", "退出应用", ERROR, True)))
        else:
            self._chat(canvas, state)
        self.screen.show(canvas)

    def _hit(self, x, y):
        for action, (bx, by, bw, bh) in self.buttons.items():
            if bx <= x < bx+bw and by <= y < by+bh:
                return action
        return None

    def _activate(self, action):
        self._touch_error = ""
        try:
            if action == "capture":
                self.conversation.capture()
                self.offset = 0
            elif action == "voice":
                self.conversation.toggle_voice()
                self.offset = 0
            elif action == "new_chat":
                self.conversation.clear()
                self.offset = 0
            elif action == "url":
                self.page = "url"
            elif action == "back":
                self.page = "chat"
            elif action == "exit":
                app.set_exit_flag(True)
        except RuntimeError as exc:
            self._touch_error = str(exc)

    def run(self, stopping):
        self.touch.clear()
        held = False
        start_action = None
        start_y = last_x = last_y = 0
        last_draw = None
        next_draw = 0
        while not stopping.is_set() and not app.need_exit():
            state = self.conversation.snapshot()
            key = (state["revision"], state["model"], self.page, self.offset, self._touch_error)
            now = monotonic()
            if key != last_draw and now >= next_draw:
                self.render(state)
                last_draw = key
                next_draw = now + 0.1
            x, y, pressed = self.touch.read()
            if pressed:
                if not held:
                    start_action = self._hit(x, y)
                    start_y = y
                elif self.page == "chat" and self.top <= start_y < self.bottom:
                    self.offset = max(0, min(self.max_offset, self.offset + y - last_y))
                last_x, last_y = x, y
            elif held and start_action and self._hit(last_x, last_y) == start_action:
                self._activate(start_action)
            held = bool(pressed)
            sleep(0.035)
