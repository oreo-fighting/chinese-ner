# -*- coding: utf-8 -*-
"""Compare two project dirs: same / different / only-in-one (ignores data/ and checkpoints/)."""
import os, sys, hashlib

SKIP_DIRS = {"data", "checkpoints", "logs", "__pycache__", ".ipynb_checkpoints", ".git"}


def walk(root):
    out = {}
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in SKIP_DIRS]
        for f in fn:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, root)
            with open(p, "rb") as fh:
                out[rel] = hashlib.md5(fh.read()).hexdigest()
    return out


a, b = sys.argv[1], sys.argv[2]
A, B = walk(a), walk(b)
same = [k for k in A if k in B and A[k] == B[k]]
diff = [k for k in A if k in B and A[k] != B[k]]
onlya = [k for k in A if k not in B]
onlyb = [k for k in B if k not in A]
print("A=%s  B=%s" % (a, b))
print("same=%d different=%d onlyA=%d onlyB=%d" % (len(same), len(diff), len(onlya), len(onlyb)))
print("\n[DIFFERENT]")
for k in sorted(diff):
    print("  ", k)
print("[ONLY A]")
for k in sorted(onlya):
    print("  ", k)
print("[ONLY B]")
for k in sorted(onlyb):
    print("  ", k)