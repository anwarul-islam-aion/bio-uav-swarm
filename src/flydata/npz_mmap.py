"""Memory-map the members of an uncompressed (ZIP_STORED) .npz without loading them.

FlyMABe2022 v3 split files are 10-32 GB of stored .npy members; np.load would read each
member fully into RAM. Here every stored member is opened as np.memmap at its data offset.
Members with object dtype are refused (no unpickling); string arrays ('<U..') map fine.
Read-only.
"""
from __future__ import annotations

import struct
import zipfile

import numpy as np


def _data_offset(f, info: zipfile.ZipInfo) -> int:
    f.seek(info.header_offset)
    h = f.read(30)
    sig, _, _, method, _, _, _, _, _, nlen, elen = struct.unpack("<IHHHHHIIIHH", h)
    if sig != 0x04034B50:
        raise ValueError(f"bad local header for {info.filename}")
    if method != 0:
        raise ValueError(f"{info.filename} is compressed (method {method}); cannot memory-map")
    return info.header_offset + 30 + nlen + elen


def open_npz(path) -> dict[str, np.memmap]:
    out = {}
    with zipfile.ZipFile(path) as z, open(path, "rb") as f:
        for info in z.infolist():
            if not info.filename.endswith(".npy"):
                continue
            off = _data_offset(f, info)
            f.seek(off)
            version = np.lib.format.read_magic(f)
            reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = reader(f)
            if dtype.hasobject:
                raise ValueError(f"{info.filename}: object dtype refused (would need unpickling)")
            out[info.filename[:-4]] = np.memmap(path, dtype=dtype, mode="r", offset=f.tell(), shape=shape,
                                                order="F" if fortran else "C")
    return out
