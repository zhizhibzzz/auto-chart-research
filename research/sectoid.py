"""Pinned Frets on Fire corpus. Keep all difficulties and stems in one split."""
import hashlib
import io
import tarfile
from pathlib import Path

import mido
import soundfile as sf

URL = ('https://deb.debian.org/debian/pool/main/f/fretsonfire-songs-sectoid/'
       'fretsonfire-songs-sectoid_1.dfsg.orig.tar.gz')
SHA = '9022f68edeab22a602cb22de02bd1fba0cacdff940ea7a9977f32a1a7e5e43c7'
SPLIT = {'Escape from chaosland':'train', 'Feelings':'train',
         'Metal madness':'validation', 'War of freedom':'test'}


def chart_times(raw, duration_ms):
    midi = mido.MidiFile(file=io.BytesIO(raw))
    result = {}
    elapsed = 0.
    for event in midi:
        elapsed += event.time * 1000
        if event.type != 'note_on' or not event.velocity:
            continue
        base = event.note // 12 * 12
        if base not in (60,72,84,96) or event.note-base > 4 or not 0 <= elapsed < duration_ms:
            raise ValueError('Unexpected note or timing')
        result.setdefault(base,set()).add(elapsed)
    if not result:
        raise ValueError('Empty chart')
    return {k:sorted(v) for k,v in sorted(result.items())}


def songs(path, split):
    if split not in SPLIT.values():
        raise ValueError(split)
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError('Unexpected Sectoid archive')
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as archive:
        for title,role in SPLIT.items():
            if role != split:
                continue
            def read(name):
                return archive.extractfile(f'fretsonfire-songs-sectoid-1.dfsg/{title}/{name}').read()
            guitar,rate = sf.read(io.BytesIO(read('guitar.ogg')),dtype='float32')
            backing,sr = sf.read(io.BytesIO(read('song.ogg')),dtype='float32')
            if rate != sr or guitar.shape != backing.shape or guitar.shape[1] != 2:
                raise ValueError('Unaligned stems')
            yield title,rate,guitar,backing,read('notes.mid')
