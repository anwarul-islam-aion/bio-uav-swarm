"""Load .npy files that hold pickled Python objects without executing arbitrary code.

np.load(allow_pickle=True) runs any callable named in the pickle. Downloaded files are
untrusted, so object arrays are unpickled here with an allow-list of NumPy and builtin
constructors only; anything else raises.
"""
from __future__ import annotations

import collections
import io
import pickle

import numpy as np

ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set"),
    ("builtins", "frozenset"), ("builtins", "str"), ("builtins", "int"), ("builtins", "float"),
    ("builtins", "bytes"), ("builtins", "bytearray"), ("builtins", "complex"), ("builtins", "slice"),
    ("collections", "OrderedDict"),
}


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            if module == "collections":
                return getattr(collections, name)
            if module == "builtins":
                return __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
            if module.startswith("numpy.core."):           # numpy >= 2: numpy.core is a thin alias
                module = "numpy._core." + module[len("numpy.core."):]
            mod = __import__(module, fromlist=[name])
            return getattr(mod, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_npy(path):
    """Plain arrays load memory-mapped; object arrays go through RestrictedUnpickler."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = reader(f)
        if not dtype.hasobject:
            return np.load(path, mmap_mode="r", allow_pickle=False)
        obj = RestrictedUnpickler(io.BufferedReader(f)).load()
    return obj.item() if isinstance(obj, np.ndarray) and obj.shape == () else obj
