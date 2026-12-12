"""Choice of the array library: numpy (CPU) or cupy (GPU). The rest of the code writes `backend.xp`."""
import numpy as np

xp = np
on_gpu = False


def use_gpu(wanted=True):
    """Enables the GPU if `wanted` and if cupy works. Returns True if the GPU is actually used."""
    global xp, on_gpu
    xp, on_gpu = np, False
    if wanted:
        try:
            import cupy
            cupy.zeros(1).sum()                 # checks that a device is really reachable
            xp, on_gpu = cupy, True
        except Exception as error:              # cupy missing, driver missing, no device...
            print(f"[GPU unavailable, running on CPU] {type(error).__name__}: {error}")
    return on_gpu


def to_numpy(array):
    """Brings an array back to the CPU, whether it comes from numpy or cupy."""
    return array.get() if hasattr(array, "get") else np.asarray(array)
