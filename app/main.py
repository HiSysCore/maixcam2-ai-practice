"""Run one board conversation with a touchscreen and LAN browser interface."""

import json
import signal
import subprocess
import sys
from threading import Event

from conversation import Conversation
from engine import ChatEngine
from media import BoardMedia
import web_server


def lan_address():
    interfaces = json.loads(subprocess.check_output(
        ["ip", "-j", "-4", "address", "show", "up"], text=True))
    for name in ("wlan0", "eth0"):
        for interface in interfaces:
            if interface["ifname"] == name:
                for address in interface.get("addr_info", ()):
                    if address.get("scope") == "global":
                        return address["local"]
    raise RuntimeError("请在设置中连接 Wi-Fi 或网线。")


def start_web(conversation):
    try:
        ip = lan_address()
        server = web_server.start(ip, conversation)
        address = f"http://{ip}:{web_server.PORT}/"
        print(f"QWEN_CHAT_URL={address}", flush=True)
        return server, address
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"QWEN_CHAT_NETWORK_ERROR {exc}", flush=True)
        return None, None


def run_screen(stopping, conversation, address):
    from maix import app, display, touchscreen
    from screen_ui import ChatScreen

    app.set_app_id("qwen_chat")
    screen = display.Display()
    touch = None
    try:
        touch = touchscreen.TouchScreen()
        ChatScreen(screen, touch, conversation, address).run(stopping)
    finally:
        if touch is not None:
            touch.close()
        screen.close()


def main():
    stopping = Event()

    def exit_requested(_signal, _frame):
        stopping.set()

    signal.signal(signal.SIGTERM, exit_requested)
    signal.signal(signal.SIGINT, exit_requested)
    engine = ChatEngine()
    conversation = Conversation(engine, BoardMedia(engine.model_root))
    server = None
    try:
        server, address = start_web(conversation)
        engine.start()
        if "--headless" in sys.argv[1:]:
            stopping.wait()
        else:
            run_screen(stopping, conversation, address)
    finally:
        try:
            if server is not None:
                server.stop()
        finally:
            conversation.close()
            print("QWEN_CHAT_STOPPED", flush=True)


if __name__ == "__main__":
    main()
