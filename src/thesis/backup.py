"""Synchronous, verified private-Dataset backups; no ML imports or RNG use.

Called only at completed stage/input boundaries. The token lives in a child
process environment, never in the run folder, archive, metadata or log.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def snapshot(run_dir, destination, stage):
    """Archive only experiment-owned folders, at a quiescent boundary."""
    run_dir, destination = Path(run_dir), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    inventory = {}
    partial = destination.with_suffix('.partial')
    roots = ('thesis_results', 'thesis_pkg', 'feeder_ieee123')
    with zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in roots:
            root = run_dir / name
            if root.is_symlink():
                raise ValueError('Backup roots must not be symlinks')
            if not root.is_dir():
                continue
            for path in sorted(root.rglob('*')):
                rel = path.relative_to(run_dir)
                if any(p.startswith('.') or p == '__pycache__' for p in rel.parts):
                    continue
                if path.is_symlink():
                    raise ValueError('Backup files must not be symlinks')
                if not path.is_file() or path.name.endswith(('.tmp', '.tmp.npz', '.partial', '.pyc')):
                    continue
                before = path.stat()
                digest = sha256(path)
                archive.write(path, rel.as_posix())
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise RuntimeError('Experiment file changed during backup')
                inventory[rel.as_posix()] = {'sha256': digest, 'bytes': after.st_size}
        manifest = {'schema': 1, 'stage': stage, 'complete_experiment': stage == 'final',
                    'created_utc': datetime.now(timezone.utc).isoformat(), 'files': inventory}
        archive.writestr('CHECKPOINT.json', json.dumps(manifest, indent=2))
    with zipfile.ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Checkpoint CRC failed')
        for name, record in inventory.items():
            with archive.open(name) as stream:
                h = hashlib.file_digest(stream, 'sha256').hexdigest()
            if h != record['sha256']:
                raise RuntimeError('Checkpoint source hash mismatch')
    os.replace(partial, destination)
    return manifest


# All HTTP/SDK activity is isolated from the scientific process. Nothing printed
# by the SDK (including exception bodies/HTTP headers) is forwarded to notebook output.
_WORKER = r'''
import base64, contextlib, io, json, os, sys, time
from pathlib import Path
from requests.exceptions import HTTPError
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
folder, ref, filename, digest, final_digest, mode = sys.argv[1:]
folder = Path(folder)
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        api = KaggleApi()
        api.authenticate()
        if api.get_config_value('username') != ref.split('/')[0]:
            raise RuntimeError('Token owner mismatch')
        def private():
            request = ApiGetDatasetRequest()
            request.owner_slug, request.dataset_slug = ref.split('/')
            with api.build_kaggle_client() as client:
                info = client.datasets.dataset_api_client.get_dataset(request)
            if not info.is_private:
                raise RuntimeError('Refusing non-private dataset')
        # Kaggle expands uploaded ZIP files. Base64 preserves the exact archive
        # bytes as an opaque file; the decoded original is verified on download.
        transfers = {filename: digest}
        if final_digest:
            transfers['thesis_results.zip'] = final_digest
        for original in transfers:
            source = folder / original
            with source.open('rb') as incoming, (folder / (original + '.b64')).open('wb') as outgoing:
                base64.encode(incoming, outgoing)
            source.unlink()  # Staging copy only; the local checkpoint is retained.
        (folder / 'TRANSFER.json').write_text(json.dumps({'encoding': 'base64', 'sha256': transfers}))
        def download_original(original, version):
            wire = original + '.b64'
            api.dataset_download_file(ref + '/' + str(version), wire,
                path=str(folder / 'download'), force=True, quiet=True, unzip=True)
            target = folder / 'download' / original
            with (folder / 'download' / wire).open('rb') as incoming, target.open('wb') as outgoing:
                base64.decode(incoming, outgoing)
            return target
        if mode == 'version':
            # Existing versions must be private before uploading any new file.
            private()
            response = api.dataset_create_version(str(folder), 'Verified checkpoint ' + filename,
                quiet=True, convert_to_csv=False, delete_old_versions=False)
        elif mode == 'create':
            # Kaggle may return 403 for a unique Dataset that does not exist yet.
            # Let create_new reject collisions; verify privacy after processing.
            response = api.dataset_create_new(str(folder), public=False,
                quiet=True, convert_to_csv=False)
        else:
            raise RuntimeError('Invalid backup mode')
        if getattr(response, 'error', None) or str(getattr(response, 'status', '')).lower() == 'error':
            raise RuntimeError('Dataset upload rejected')
        deadline = time.monotonic() + 240
        success = False
        while time.monotonic() < deadline:
            try:
                status = json.loads(api.dataset_status(ref, format='json'))
                state = str(status['status']).lower()
                if 'error' in state or 'fail' in state:
                    raise RuntimeError('Dataset processing failed')
                version = int(status['current_version_number'])
                if 'ready' in state and version > 0:
                    private()
                    target = download_original(filename, version)
                    import hashlib
                    if target.is_file():
                        with target.open('rb') as stream:
                            downloaded = hashlib.file_digest(stream, 'sha256').hexdigest()
                        if downloaded == digest:
                            if final_digest:
                                final_target = download_original('thesis_results.zip', version)
                                with final_target.open('rb') as stream:
                                    final_downloaded = hashlib.file_digest(stream, 'sha256').hexdigest()
                                if final_downloaded != final_digest:
                                    raise RuntimeError('Final archive round-trip hash mismatch')
                            success = True
                            break
            except HTTPError as error:
                if error.response is None or error.response.status_code not in (403, 404, 409, 429, 500, 502, 503, 504):
                    raise
            time.sleep(8)
        if not success:
            raise RuntimeError('Round-trip not verified within time budget')
    print(json.dumps({'verified': True, 'private': True, 'version': version, 'sha256': digest}))
except BaseException:
    # Never reveal token, HTTP responses, signed download URLs or raw exception text.
    print(json.dumps({'verified': False}))
    sys.exit(1)
'''


class KaggleBackup:
    def __init__(self, run_dir, owner, scale, token_provider, *, enabled=True, transport=None):
        self.run_dir = Path(run_dir)
        self.owner = owner
        self.enabled = enabled
        self.token_provider = token_provider
        self.transport = transport or self._publish
        self.folder = self.run_dir / 'backup_transfer'
        self.state_path = self.folder / 'state.json'
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
            if self.state['owner'] != owner or self.state['scale'] != scale:
                raise ValueError('Backup folder belongs to another owner or scale')
        else:
            stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
            self.state = {'owner': owner, 'scale': scale, 'sequence': 0,
                          'dataset': f'{owner}/thesis-{scale}-{stamp}-{uuid.uuid4().hex[:6]}'}

    def _publish(self, upload, name, digest):
        try:
            token = self.token_provider()
        except Exception:
            raise RuntimeError('Enable the KAGGLE_API_TOKEN secret for this notebook') from None
        if not isinstance(token, str) or not token.strip():
            raise RuntimeError('KAGGLE_API_TOKEN secret is empty or unavailable')
        # Do not mutate the notebook's environment or write authentication files.
        env = os.environ.copy()
        env['KAGGLE_API_TOKEN'] = token.strip()
        env['KAGGLE_CONFIG_DIR'] = str(self.folder / 'sdk_config')
        for key in ('KAGGLE_USERNAME', 'KAGGLE_KEY'):
            env.pop(key, None)
        try:
            final_digest = sha256(upload / 'thesis_results.zip') if (upload / 'thesis_results.zip').exists() else ''
            child = subprocess.run([sys.executable, '-c', _WORKER, str(upload),
                                    self.state['dataset'], name, digest, final_digest,
                                    'create' if self.state['sequence'] == 0 else 'version'], env=env,
                                   capture_output=True, text=True, timeout=540)
        except subprocess.TimeoutExpired:
            raise RuntimeError('Backup transfer timed out; last verified Dataset version is retained') from None
        finally:
            env.pop('KAGGLE_API_TOKEN', None)
            del token
        try:
            result = json.loads(child.stdout)
            if child.returncode or result.get('verified') is not True or result.get('private') is not True:
                raise ValueError()
        except (ValueError, TypeError):
            raise RuntimeError('Backup not verified. Check Internet, token access and Dataset status; '
                               'the current local checkpoint is preserved. No token was logged.') from None
        return result

    def checkpoint(self, stage, final_zip=None):
        if not self.enabled:
            return None
        self.folder.mkdir(parents=True, exist_ok=True)
        number = self.state['sequence'] + 1
        started = time.monotonic()
        name = f'checkpoint-{number:04d}.zip'
        local = self.folder / name
        snapshot(self.run_dir, local, stage)
        digest = sha256(local)
        # Fresh upload directory prevents credentials, old checkpoints or SDK
        # download caches from entering a Dataset version.
        with tempfile.TemporaryDirectory(prefix='upload-', dir=self.folder) as staging:
            import shutil
            upload = Path(staging)
            shutil.copy2(local, upload / name)
            if final_zip is not None:
                final_zip = Path(final_zip)
                with zipfile.ZipFile(final_zip) as archive:
                    if archive.testzip() is not None:
                        raise RuntimeError('Final results ZIP failed CRC')
                shutil.copy2(final_zip, upload / 'thesis_results.zip')
            meta = {'title': self.state['dataset'].split('/')[1], 'id': self.state['dataset'],
                    'licenses': [{'name': 'other'}],
                    'description': 'Private thesis checkpoints. ZIP archives use base64 transport (.zip.b64); decode before opening. '
                                   'Original feeder/code notices are retained. '
                                   'Intermediate checkpoints are incomplete, not final thesis results.'}
            (upload / 'dataset-metadata.json').write_text(json.dumps(meta))
            result = self.transport(upload, name, digest)
            if result.get('verified') is not True or result.get('private') is not True or result.get('sha256') != digest:
                raise RuntimeError('Backup verification result invalid')
        self.state.update(sequence=number, last_stage=stage, last_sha256=digest,
                          last_version=result['version'], last_file=name)
        temporary = self.state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.state, indent=2))
        os.replace(temporary, self.state_path)
        log_dir = self.run_dir / 'thesis_results/logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        receipt = dict(stage=stage, dataset=self.state['dataset'], version=result['version'],
                       file=name, sha256=digest, seconds=round(time.monotonic() - started, 3))
        with (log_dir / 'backup_receipts.jsonl').open('a') as stream:
            stream.write(json.dumps(receipt) + '\n')
        # Only remove a previous LOCAL checkpoint after a newer one was verified.
        for old in self.folder.glob('checkpoint-*.zip'):
            if old != local:
                old.unlink()
        print(f"BACKUP VERIFIED: {stage} | private Dataset {self.state['dataset']} "
              f"version {result['version']} | sha256 {digest}", flush=True)
        return dict(self.state)


def restore_checkpoint(archive_path, destination):
    """Verify manifest and restore into a new, empty RUN folder; never overwrite."""
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Restore destination must be empty')
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read('CHECKPOINT.json'))
        expected = set(manifest['files']) | {'CHECKPOINT.json'}
        if len(archive.namelist()) != len(expected) or set(archive.namelist()) != expected:
            raise ValueError('Unexpected checkpoint entries')
        for name, record in manifest['files'].items():
            path = Path(name)
            if path.is_absolute() or '..' in path.parts or path.parts[0] not in ('thesis_results', 'thesis_pkg', 'feeder_ieee123'):
                raise ValueError('Unsafe checkpoint path')
            data = archive.read(name)
            if len(data) != record['bytes'] or hashlib.sha256(data).hexdigest() != record['sha256']:
                raise ValueError('Checkpoint hash mismatch')
        destination.mkdir(parents=True, exist_ok=True)
        for name in manifest['files']:
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
    return manifest


def decode_backup(encoded_path, destination, expected_sha256=None):
    """Decode a Dataset .b64 file to a new ZIP; optionally verify its receipt hash."""
    import base64
    destination = Path(destination)
    if destination.exists():
        raise ValueError('Decode destination already exists')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        partial = Path(temporary.name)
        try:
            with Path(encoded_path).open('rb') as incoming:
                base64.decode(incoming, temporary)
            temporary.flush()
            digest = sha256(partial)
            if expected_sha256 is not None and digest != expected_sha256:
                raise ValueError('Decoded backup hash mismatch')
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
    os.replace(partial, destination)
    return digest
