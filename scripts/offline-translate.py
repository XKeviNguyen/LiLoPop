#!/usr/bin/env python3
"""Local-only bounded JSON-lines worker; never downloads or calls a service.

Usage: worker.py ROOT PARENT_PID. It runs ROOT/engine/llama-server on
ROOT/model.gguf and talks to it over a private Unix socket, so no network
socket is ever opened.
"""
import ctypes
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

LANGUAGES = {
    'en': 'English', 'ja': 'Japanese', 'vi': 'Vietnamese', 'zh': 'Chinese',
    'ko': 'Korean', 'es': 'Spanish', 'fr': 'French', 'de': 'German',
}
PROMPT = ('Translate the following text into {language}. Note that you should only output the '
          'translated result without any additional explanation:\n\n{text}')
MAX_TEXT_BYTES = 2048
MAX_OUTPUT_TOKENS = 256
CONTEXT_TOKENS = 2048
LOAD_SECONDS = 55
DECODE_SECONDS = 28
DIRECTORY_PREFIX = 'lcrt-translation-'


def die_with(parent):
    """Linux: end this process when its parent does, even without cleanup."""
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise RuntimeError('Cannot bind translation worker lifetime')
    if os.getppid() != parent:
        os._exit(1)


def socket_directory():
    """A directory only this user can enter, named after this process.

    The app ends this worker with SIGKILL, so directories left by workers that
    no longer run are removed here.
    """
    base = Path(os.environ.get('XDG_RUNTIME_DIR') or tempfile.gettempdir())
    for stale in base.glob(DIRECTORY_PREFIX + '*'):
        pid = stale.name.removeprefix(DIRECTORY_PREFIX).split('-')[0]
        if pid.isdigit() and not Path('/proc', pid).exists():
            shutil.rmtree(stale, ignore_errors=True)
    return Path(tempfile.mkdtemp(prefix=f'{DIRECTORY_PREFIX}{os.getpid()}-', dir=base))


class Connection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__('localhost', timeout=timeout)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class Engine:
    def __init__(self, root, path):
        self.socket = path
        # Four threads are under a fifth faster on an idle CPU, but on a busy
        # one they wait for each other: the first translation took 31 s, not 9.
        threads = min(2, len(os.sched_getaffinity(0)))
        worker = os.getpid()
        self.process = subprocess.Popen(
            [str(root / 'engine/llama-server'), '--model', str(root / 'model.gguf'),
             '--host', str(self.socket), '--threads', str(threads), '--parallel', '1',
             '--ctx-size', str(CONTEXT_TOKENS),
             # Without these the engine keeps a second copy of the weights and
             # of old prompts: 1.9 GB instead of 1.25 GB, at the same speed.
             '--no-repack', '--cache-ram', '0',
             '--offline', '--no-ui', '--no-slots', '--log-disable'],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            # The user's own LLAMA_* settings must not change this engine.
            env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C.UTF-8'},
            preexec_fn=lambda: die_with(worker))
        deadline = time.monotonic() + LOAD_SECONDS
        while not self.healthy():
            if self.process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('The translation engine did not start')
            time.sleep(.05)

    def healthy(self):
        try:
            return self.request('GET', '/health', None, 2)[0] == 200
        except OSError:
            return False

    def request(self, method, path, body, timeout):
        connection = Connection(self.socket, timeout)
        try:
            connection.request(method, path, body, {'Content-Type': 'application/json'})
            response = connection.getresponse()
            return response.status, response.read(65_536)
        finally:
            connection.close()

    def translate(self, target, text):
        if not text.strip() or len(text.encode('utf-8')) > MAX_TEXT_BYTES:
            raise ValueError('Invalid translation chunk')
        prompt = PROMPT.format(language=LANGUAGES[target], text=text.strip())
        status, body = self.request('POST', '/v1/chat/completions', json.dumps({
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0, 'max_tokens': MAX_OUTPUT_TOKENS,
        }), DECODE_SECONDS)
        if status != 200:
            raise RuntimeError('The translation engine refused a request')
        # One caption line, whatever the model's own layout.
        return ' '.join(json.loads(body)['choices'][0]['message']['content'].split())


def main():
    die_with(int(sys.argv[2]))
    directory = socket_directory()
    try:
        serve(Engine(Path(sys.argv[1]), directory / 'mt.sock'))
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def serve(engine):
    print(json.dumps({'ready': True}), flush=True)
    while line := sys.stdin.buffer.readline(8193):
        try:
            if len(line) > 8192 or not line.endswith(b'\n'):
                raise ValueError('Oversized worker request')
            request = json.loads(line)
            text = engine.translate(request['target'], request['text'])
            print(json.dumps({'text': text}, ensure_ascii=False), flush=True)
        except Exception:
            # No paths, transcript, or dependency internals in user errors.
            print(json.dumps({'error': 'Local translation failed. Reinstall LILOPOP if this persists.'}), flush=True)


if __name__ == '__main__':
    main()
