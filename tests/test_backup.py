"""Backup tests use synthetic files and fake API responses; no network or credentials."""
import hashlib
import json
from pathlib import Path
import random
import sys
import types
import zipfile

import pytest
from thesis.backup import KaggleBackup, _WORKER, decode_backup, restore_checkpoint, sha256, snapshot


def fixture_files(root):
    for name, text in {'thesis_results/cache/mask.npz': 'synthetic mask',
                       'thesis_results/manifest/config.json': '{}',
                       'thesis_pkg/thesis/module.py': '# synthetic code',
                       'feeder_ieee123/LICENSE.txt': 'original notice'}.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def test_snapshot_restores_bytes_and_excludes_auth_and_transfer(tmp_path):
    root = tmp_path / 'run'
    fixture_files(root)
    for name in ['.kaggle/access_token', 'backup_transfer/sdk_config/access_token',
                 'thesis_results/.env', 'thesis_results/cache/still.tmp.npz']:
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('credential-sentinel-do-not-upload')
    dest = root / 'backup_transfer/checkpoint.zip'
    random_state = random.getstate()
    manifest = snapshot(root, dest, 'simulation-complete')
    assert random.getstate() == random_state
    assert manifest['complete_experiment'] is False
    assert len(manifest['files']) == 4
    restored = tmp_path / 'restored'
    assert restore_checkpoint(dest, restored) == manifest
    for name in manifest['files']:
        assert (restored / name).read_bytes() == (root / name).read_bytes()
    with zipfile.ZipFile(dest) as z:
        assert all(b'credential-sentinel' not in z.read(name) for name in z.namelist())
    with pytest.raises(ValueError, match='empty'):
        restore_checkpoint(dest, restored)


def test_tampered_checkpoint_does_not_restore(tmp_path):
    root = tmp_path / 'run'
    fixture_files(root)
    dest = tmp_path / 'checkpoint.zip'
    snapshot(root, dest, 'test')
    tampered = tmp_path / 'tampered.zip'
    with zipfile.ZipFile(dest) as src, zipfile.ZipFile(tampered, 'w') as out:
        for name in src.namelist():
            out.writestr(name, b'changed' if name.endswith('mask.npz') else src.read(name))
    target = tmp_path / 'restore'
    with pytest.raises(ValueError, match='hash'):
        restore_checkpoint(tampered, target)
    assert not target.exists()


def test_verified_state_failure_retains_last_checkpoint_and_versions(tmp_path):
    root = tmp_path / 'run'
    fixture_files(root)
    calls = []
    def transport(folder, name, digest):
        assert set(p.name for p in folder.iterdir()) == {name, 'dataset-metadata.json'}
        meta = json.loads((folder / 'dataset-metadata.json').read_text())
        assert meta['id'].startswith('hadikrkc/thesis-smoke-')
        assert sha256(folder / name) == digest
        calls.append(name)
        return dict(verified=True, private=True, version=len(calls), sha256=digest)
    backup = KaggleBackup(root, 'hadikrkc', 'smoke', lambda: 'unused', transport=transport)
    first = backup.checkpoint('preflight')
    previous = backup.folder / first['last_file']
    assert previous.exists()
    def fail(*args):
        raise RuntimeError('synthetic transfer failure')
    backup.transport = fail
    with pytest.raises(RuntimeError):
        backup.checkpoint('models-trained')
    assert json.loads(backup.state_path.read_text()) == first
    assert previous.exists()
    backup.transport = transport
    latest = backup.checkpoint('models-trained')
    assert latest['sequence'] == 2 and latest['dataset'] == first['dataset']
    assert not previous.exists()
    resumed = KaggleBackup(root, 'hadikrkc', 'smoke', lambda: 'unused', transport=transport)
    assert resumed.state == latest
    with pytest.raises(ValueError, match='another owner or scale'):
        KaggleBackup(root, 'hadikrkc', 'full', lambda: 'unused')


def test_symlink_refused_disabled_backup_never_reads_secret(tmp_path):
    root = tmp_path / 'run'
    fixture_files(root)
    outside = tmp_path / 'secret'
    outside.write_text('do not upload')
    (root / 'thesis_results/linked').symlink_to(outside)
    with pytest.raises(ValueError, match='symlinks'):
        snapshot(root, tmp_path / 'backup.zip', 'test')
    def token():
        raise AssertionError('Local run must not read Secrets')
    b = KaggleBackup(root, 'hadikrkc', 'smoke', token, enabled=False)
    assert b.checkpoint('preflight') is None


def test_token_passed_only_to_child_and_raw_child_errors_hidden(monkeypatch, tmp_path, capsys):
    import os
    import subprocess
    root = tmp_path / 'run'
    fixture_files(root)
    token = 'synthetic-token-sentinel'
    before = os.environ.get('KAGGLE_API_TOKEN')
    seen = []
    def child(args, **kwargs):
        assert token not in repr(args)
        assert kwargs['env']['KAGGLE_API_TOKEN'] == token
        seen.append(1)
        return types.SimpleNamespace(returncode=1, stdout='not JSON ' + token, stderr=token)
    monkeypatch.setattr(subprocess, 'run', child)
    backup = KaggleBackup(root, 'hadikrkc', 'smoke', lambda: token)
    with pytest.raises(RuntimeError) as error:
        backup.checkpoint('preflight')
    assert seen == [1]
    assert token not in str(error.value) + repr(error.value) + capsys.readouterr().out
    assert os.environ.get('KAGGLE_API_TOKEN') == before
    with zipfile.ZipFile(backup.folder / 'checkpoint-0001.zip') as archive:
        assert all(token.encode() not in archive.read(name) for name in archive.namelist())


def test_progress_checkpoint_after_flush_preserves_cache_rows_and_rng(monkeypatch, tmp_path):
    import numpy as np
    import pandas as pd
    import torch
    from torch_geometric.data import Data
    from thesis import explain
    from thesis.config import make_config
    rows, events = [], []
    class Cache:
        def __init__(self, *args):
            self.index = pd.DataFrame()
        def contains(self, *args):
            return False
        def add(self, row):
            rows.append(row)
        def flush(self):
            self.index = pd.DataFrame(rows)
    model = object()
    fits = [dict(r=r, seed=r, model_hash='fixed',
                 explainer=types.SimpleNamespace(model=model, algorithm=object())) for r in range(5)]
    graphs = [Data(x=torch.zeros(130, 13), edge_index=torch.tensor([[0, 1], [1, 0]]),
                   y=torch.tensor([0]), base_id=f'b{i}', condition='clean', rep=0, config='nominal')
              for i in range(101)]
    cfg = make_config('smoke', out_dir=tmp_path)
    monkeypatch.setattr(explain, 'MaskCache', Cache)
    monkeypatch.setattr(explain, '_weights', lambda value: 'fixed')
    monkeypatch.setattr(explain, 'explain_gnn', lambda *args: {})
    monkeypatch.setattr(explain, 'explain_pg', lambda *args: {})
    indices = {f'b{i}': i for i in range(101)}
    def progress(stage):
        events.append((stage, len(rows)))
    py = random.getstate()
    numpy = np.random.get_state()
    tensor = torch.get_rng_state().clone()
    result = explain.cache_masks(cfg, model, graphs, fits, indices, progress=progress)
    assert events == [('explanations-100-of-101', 1000)]
    assert len(result) == 1010
    assert random.getstate() == py
    assert np.array_equal(np.random.get_state()[1], numpy[1])
    assert torch.equal(torch.get_rng_state(), tensor)
    expected = result.copy()
    rows.clear()
    baseline = explain.cache_masks(cfg, model, graphs, fits, indices)
    pd.testing.assert_frame_equal(expected, baseline)


@pytest.mark.parametrize('existing,private', [(False, True), (True, True), (True, False)])
def test_api_worker_private_create_version_and_download_hash(monkeypatch, tmp_path, capsys, existing, private):
    from requests.exceptions import HTTPError
    from requests import Response
    folder = tmp_path / 'upload'
    folder.mkdir()
    data = b'checkpoint payload'
    final = b'final archive payload'
    (folder / 'checkpoint-0001.zip').write_bytes(data)
    (folder / 'thesis_results.zip').write_bytes(final)
    digest = hashlib.sha256(data).hexdigest()
    final_digest = hashlib.sha256(final).hexdigest()
    calls = []
    remote = {}
    present = existing
    status_calls = 0
    def missing():
        response = Response()
        response.status_code = 403
        return HTTPError('private-error-sentinel', response=response)
    class API:
        def authenticate(self):
            pass
        def get_config_value(self, key):
            return 'hadikrkc'
        def build_kaggle_client(self):
            return self
        def __enter__(self):
            self.datasets = types.SimpleNamespace(dataset_api_client=self)
            return self
        def __exit__(self, *args):
            pass
        def get_dataset(self, request):
            if not present:
                raise AssertionError('Fresh Dataset must be created before privacy lookup (Kaggle returns 403)')
            return types.SimpleNamespace(is_private=private)
        def upload(self, path):
            nonlocal present
            present = True
            remote.update({p.name: p.read_bytes() for p in Path(path).iterdir() if p.is_file()})
            return types.SimpleNamespace(error='', status='ok')
        def dataset_create_new(self, path, **kwargs):
            assert kwargs['public'] is False
            calls.append('create')
            return self.upload(path)
        def dataset_create_version(self, path, notes, **kwargs):
            assert kwargs['delete_old_versions'] is False
            calls.append('version')
            return self.upload(path)
        def dataset_status(self, ref, format):
            nonlocal status_calls
            status_calls += 1
            if status_calls == 1:
                raise missing()  # Newly created private versions can briefly return 403.
            return json.dumps(dict(status='ready', current_version_number=3))
        def dataset_download_file(self, ref, name, path, **kwargs):
            assert ref.endswith('/3')
            calls.append(name)
            Path(path).mkdir(exist_ok=True)
            (Path(path) / name).write_bytes(remote[name])
    monkeypatch.setattr('time.sleep', lambda seconds: None)
    for name in ['kaggle', 'kaggle.api', 'kaggle.api.kaggle_api_extended', 'kagglesdk',
                 'kagglesdk.datasets', 'kagglesdk.datasets.types',
                 'kagglesdk.datasets.types.dataset_api_service']:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules['kaggle.api.kaggle_api_extended'].KaggleApi = API
    sys.modules['kagglesdk.datasets.types.dataset_api_service'].ApiGetDatasetRequest = type('Request', (), {})
    monkeypatch.setattr(sys, 'argv', ['worker', str(folder), 'hadikrkc/thesis-smoke-unique',
                                      'checkpoint-0001.zip', digest, final_digest, 'version' if existing else 'create'])
    if private:
        exec(_WORKER, {'__name__': '__main__'})
        report = json.loads(capsys.readouterr().out)
        assert report['verified'] is True and report['private'] is True
        assert status_calls == 2
        assert 'checkpoint-0001.zip' not in remote and 'thesis_results.zip' not in remote
        assert json.loads(remote['TRANSFER.json'])['encoding'] == 'base64'
        assert calls == [('version' if existing else 'create'), 'checkpoint-0001.zip.b64', 'thesis_results.zip.b64']
    else:
        with pytest.raises(SystemExit):
            exec(_WORKER, {'__name__': '__main__'})
        text = capsys.readouterr().out
        assert json.loads(text) == {'verified': False}
        assert 'private-error-sentinel' not in text
        assert calls == []


def test_decode_backup_roundtrip_hash_and_no_overwrite(tmp_path):
    import base64
    encoded = tmp_path / 'checkpoint.zip.b64'
    payload = b'PK synthetic archive bytes' * 100
    encoded.write_bytes(base64.encodebytes(payload))
    digest = hashlib.sha256(payload).hexdigest()
    target = tmp_path / 'checkpoint.zip'
    assert decode_backup(encoded, target, digest) == digest
    assert target.read_bytes() == payload
    with pytest.raises(ValueError, match='already exists'):
        decode_backup(encoded, target, digest)
    bad = tmp_path / 'bad.zip'
    with pytest.raises(ValueError, match='hash mismatch'):
        decode_backup(encoded, bad, 'wrong')
    assert not bad.exists()
