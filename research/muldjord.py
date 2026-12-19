"""Muldjord (El Senator), CC BY-SA 3.0. External evaluation only."""
import hashlib
import io
import tarfile
from pathlib import Path
import soundfile as sf

SHA = '321c0f674d8d0d17981416eb46e030ef82b9420ac405febae753e66ed35468c7'
TITLES = ('armygeddon','chaos_god','internal_degeneration','mutilated_mime')


def external(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError('Unexpected Muldjord archive')
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
        for title in TITLES:
            def read(name):
                return archive.extractfile(f'fretsonfire-songs-muldjord-2.dfsg/{title}/{name}').read()
            b,sr = sf.read(io.BytesIO(read('song.ogg')),dtype='float32')
            g,rate = sf.read(io.BytesIO(read('guitar.ogg')),dtype='float32')
            if rate!=sr or g.shape!=b.shape or g.ndim!=2 or g.shape[1]!=2:
                raise ValueError('Unaligned tracks')
            yield title,rate,g,b,read('notes.mid')
