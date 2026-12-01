"""Fingerprint of a dataset file in the LeWM h5 layout: counts and hashes that must agree between two
copies of the same data, also when the files were written with another compression.
Usage: python data_fingerprint.py <file.h5> [...]   -> one tab-separated line per file."""
import hashlib, sys
import h5py, numpy as np
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass
def sha(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]
print("file\tbytes\tepisodes\trows\tpixels\taction\tsha1_ep_len\tsha1_action\tsha1_frames_first_mid_last")
import os
for path in sys.argv[1:]:
    with h5py.File(path, "r") as h:
        ep_len = h["ep_len"][:].astype(np.int64)
        n = int(ep_len.sum())
        act = h["action"][:].astype(np.float32)
        px = h["pixels"]
        frames = np.stack([px[0], px[n // 2], px[n - 1]])
        print("\t".join([os.path.basename(path), str(os.path.getsize(path)), str(len(ep_len)), str(n), "x".join(map(str, px.shape[1:])) + ":" + str(px.dtype),
                         "x".join(map(str, act.shape[1:])) + ":" + str(h["action"].dtype), sha(ep_len), sha(np.nan_to_num(act, nan=-9999.0)), sha(frames)]), flush=True)
