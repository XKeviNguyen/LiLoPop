"""Focused integrity checks; no model downloads needed."""
import importlib.util
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import io
import tarfile
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('prepare', Path(__file__).with_name('prepare-translation.py'))
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


WORKER = prepare.REPO / 'scripts/offline-translate.py'
# Stands in for llama-server: answers on the Unix socket it is given.
ENGINE = """#!/usr/bin/env python3
import http.server, json, os, socketserver, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
open(os.path.join(root, 'engine.pid'), 'w').write(str(os.getpid()))
class Handler(http.server.BaseHTTPRequestHandler):
    def address_string(self): return ''
    def log_message(self, *a): pass
    def answer(self, value):
        body = json.dumps(value).encode()
        self.send_response(200); self.send_header('Content-Length', str(len(body)))
        self.end_headers(); self.wfile.write(body)
    def do_GET(self): self.answer({'status': 'ok'})
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        text = request['messages'][0]['content']
        self.answer({'choices': [{'message': {'content': text.replace('into', 'INTO')}}]})
socketserver.UnixStreamServer(sys.argv[sys.argv.index('--host') + 1], Handler).serve_forever()
"""


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def archive(self, *members):
        path = self.root / 'engine.tar.gz'
        with tarfile.open(path, 'w:gz') as output:
            for name, content, link in members:
                info = tarfile.TarInfo(name)
                if link:
                    info.type, info.linkname = tarfile.SYMTYPE, link
                info.size = len(content)
                output.addfile(info, io.BytesIO(content))
        return path

    def test_cached_checksum_mismatch_is_fatal(self):
        (self.root / 'weights').write_bytes(b'bad')
        item = {'file': 'weights', 'size': 3, 'sha256': '0' * 64, 'url': 'must-not-download'}
        with self.assertRaisesRegex(RuntimeError, 'Checksum mismatch'):
            prepare.fetch(item, self.root / 'weights')

    def test_archive_yields_only_wanted_files_inside_the_destination(self):
        archive = self.archive(('../../server', b'code', None), ('b/lib.so.1.2', b'lib', None),
                               ('b/lib.so.1', b'', 'lib.so.1.2'), ('b/other', b'no', None))
        prepare.extract(archive, ['server', 'lib.so.1'], self.root / 'a/b/engine')
        engine = self.root / 'a/b/engine'
        self.assertEqual({path.name: path.read_bytes() for path in engine.iterdir()},
                         {'server': b'code', 'lib.so.1': b'lib'})
        self.assertFalse((self.root / 'a/server').exists())
        self.assertFalse((engine / 'lib.so.1').is_symlink())

    def test_archive_without_a_wanted_file_is_fatal(self):
        with self.assertRaisesRegex(RuntimeError, 'Missing from the engine archive'):
            prepare.extract(self.archive(('a', b'', None)), ['server'], self.root / 'engine')

    def test_staging_excludes_obsolete_assets(self):
        output = self.root / 'output'
        for name in ['model.gguf', 'worker.py', 'engine/llama-server', 'engine/libggml-cpu-x64.so',
                     'engine/obsolete.so', 'ja-en/model.bin', 'obsolete.bin']:
            (output / name).parent.mkdir(parents=True, exist_ok=True)
            (output / name).write_text('fixture')
        prepare.stage_bundle(output, self.root / 'stage')
        stage = self.root / 'stage'
        self.assertEqual({str(path.relative_to(stage)) for path in stage.rglob('*') if path.is_file()},
                         {'model.gguf', 'worker.py', 'engine/llama-server', 'engine/libggml-cpu-x64.so'})

    def start_worker(self, engine):
        """A worker over a fake engine, with its own runtime directory."""
        (self.root / 'engine').mkdir(exist_ok=True)
        (self.root / 'engine/llama-server').write_text(engine)
        (self.root / 'engine/llama-server').chmod(0o755)
        (self.root / 'run').mkdir(exist_ok=True)
        command = [sys.executable, '-I', '-u', str(WORKER), str(self.root), str(os.getpid())]
        return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True,
                                env={**os.environ, 'XDG_RUNTIME_DIR': str(self.root / 'run')})

    def assert_ends(self, pid):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                if Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] == 'Z':
                    return
            except FileNotFoundError:
                return
            time.sleep(.01)
        self.fail(f'process {pid} survived')

    def test_engine_that_cannot_load_never_reports_ready(self):
        output, _ = self.start_worker('#!/bin/sh\nexit 1\n').communicate(timeout=10)
        self.assertEqual(output, '')
        self.assertEqual(list((self.root / 'run').iterdir()), [])

    def test_worker_names_the_target_answers_on_one_line_and_survives_bad_requests(self):
        requests = [{'target': 'vi', 'text': '今日は'}, {'target': 'xx', 'text': 'a'},
                    {'target': 'en', 'text': 'x' * 2049}, {'target': 'zh', 'text': 'Hello'}]
        output, _ = self.start_worker(ENGINE).communicate(
            ''.join(json.dumps(request) + '\n' for request in requests), timeout=10)
        ready, first, unknown, oversized, last = map(json.loads, output.splitlines())
        self.assertEqual(ready, {'ready': True})
        self.assertTrue(first['text'].startswith('Translate the following text INTO Vietnamese.'))
        self.assertTrue(first['text'].endswith('explanation: 今日は'))
        self.assertEqual((list(unknown), list(oversized)), (['error'], ['error']))
        self.assertIn('INTO Chinese.', last['text'])
        self.assertEqual(list((self.root / 'run').iterdir()), [])

    def test_killing_the_worker_ends_the_engine_and_the_next_worker_cleans_up(self):
        worker = self.start_worker(ENGINE)
        self.addCleanup(worker.stdout.close)
        self.addCleanup(worker.stdin.close)
        self.assertIn('ready', worker.stdout.readline())
        left = list((self.root / 'run').iterdir())
        self.assertEqual([path.stat().st_mode & 0o777 for path in left], [0o700])
        worker.kill()
        worker.wait()
        self.assert_ends(int((self.root / 'engine.pid').read_text()))
        self.start_worker(ENGINE).communicate(timeout=10)
        self.assertEqual(list((self.root / 'run').iterdir()), [])

    def test_worker_dies_when_its_parent_exits(self):
        code = """import subprocess, sys, os
child = subprocess.Popen([sys.executable, '-I', '-u', sys.argv[1], sys.argv[2], str(os.getpid())],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
assert b'ready' in child.stdout.readline()
print(child.pid, flush=True)
sys.stdin.readline()
"""
        (self.root / 'engine').mkdir()
        (self.root / 'engine/llama-server').write_text(ENGINE)
        (self.root / 'engine/llama-server').chmod(0o755)
        parent = subprocess.Popen([sys.executable, '-c', code, str(WORKER), str(self.root)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  env={**os.environ, 'XDG_RUNTIME_DIR': str(self.root)})
        worker = int(parent.stdout.readline())
        parent.communicate(timeout=5)
        self.assert_ends(worker)
        self.assert_ends(int((self.root / 'engine.pid').read_text()))


if __name__ == '__main__':
    unittest.main()
