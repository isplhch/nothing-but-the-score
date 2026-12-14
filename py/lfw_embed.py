#!/usr/bin/env python3
"""512-d FaceNet embeddings of the LFW verification pairs (run by ./run.sh lfw).

Writes data/lfw_pairs_facenet.npz (emb1, emb2, issame, fold). LFW and the model weights are downloaded
into data/.
"""
import argparse
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="use only the first K pairs (smoke test)")
    ap.add_argument("--lfw_home", default="", help="existing lfw_home directory (skips the download)")
    a = ap.parse_args()
    data = os.path.join(os.path.abspath(a.root), "data")
    os.makedirs(data, exist_ok=True)
    os.environ["TORCH_HOME"] = os.path.join(data, "torch")          # facenet-pytorch caches weights under TORCH_HOME
    os.environ["SCIKIT_LEARN_DATA"] = os.path.join(data, "sklearn")

    import numpy as np
    import torch
    from PIL import Image
    from facenet_pytorch import MTCNN, InceptionResnetV1

    # LFW files
    if a.lfw_home:
        home = a.lfw_home
    else:
        from sklearn.datasets import fetch_lfw_pairs
        fetch_lfw_pairs(subset="10_folds", data_home=os.path.join(data, "sklearn"), funneled=True, resize=0.1,
                        download_if_missing=True)                     # tiny resize: we only need the files on disk
        home = os.path.join(data, "sklearn", "lfw_home")
    img_dir = next((os.path.join(home, d) for d in ("lfw_funneled", "lfw-funneled", "lfw") if os.path.isdir(os.path.join(home, d))), None)
    pairs_txt = os.path.join(home, "pairs.txt")
    if img_dir is None or not os.path.exists(pairs_txt):
        sys.exit(f"[lfw] LFW files not found under {home}")
    lines = [l.strip().split() for l in open(pairs_txt) if l.strip()]
    nfold, per = int(lines[0][0]), int(lines[0][1])
    body = lines[1:]
    pairs = []
    for i, t in enumerate(body):
        fold = i // (2 * per)
        if len(t) == 3:
            pairs.append(((t[0], int(t[1])), (t[0], int(t[2])), True, fold))
        elif len(t) == 4:
            pairs.append(((t[0], int(t[1])), (t[2], int(t[3])), False, fold))
    if a.limit:
        step = max(1, len(pairs) // a.limit)
        pairs = pairs[::step][: a.limit]
    print(f"[lfw] {len(pairs)} pairs ({nfold} folds of {per} + {per}), images from {img_dir}", flush=True)

    # model
    if a.device == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    else:
        dev = a.device
    if dev == "cuda":
        try:                                                          # e.g. a GPU newer than the installed wheel
            torch.zeros(1, device="cuda").sum().item()
        except Exception as ex:                                       # noqa: BLE001
            print(f"[lfw] CUDA not usable ({ex}); falling back to CPU", flush=True)
            dev = "cpu"
    print(f"[lfw] device {dev}, torch {torch.__version__}", flush=True)
    mtcnn = MTCNN(image_size=160, margin=14, post_process=True, device="cpu")   # detection on CPU: small images
    net = InceptionResnetV1(pretrained="vggface2").eval().to(dev)

    def path(name, k):
        return os.path.join(img_dir, name, f"{name}_{k:04d}.jpg")

    keys = sorted({p for pr in pairs for p in pr[:2]})
    emb, nofail = {}, 0
    t0 = time.time()
    batch, bkeys = [], []

    def flush():
        if not batch:
            return
        with torch.no_grad():
            v = net(torch.stack(batch).to(dev)).cpu().numpy().astype(np.float32)
        for kk, vv in zip(bkeys, v):
            emb[kk] = vv
        batch.clear()
        bkeys.clear()

    for i, k in enumerate(keys):
        img = Image.open(path(*k)).convert("RGB")
        face = mtcnn(img)
        if face is None:                                              # fallback: central crop, same normalization
            nofail += 1
            w, h = img.size
            c = img.crop(((w - 160) // 2, (h - 160) // 2, (w + 160) // 2, (h + 160) // 2))
            face = (torch.tensor(np.asarray(c), dtype=torch.float32).permute(2, 0, 1) - 127.5) / 128.0
        batch.append(face)
        bkeys.append(k)
        if len(batch) == 64:
            flush()
        if (i + 1) % 1000 == 0:
            print(f"[lfw] {i + 1}/{len(keys)} images, {time.time() - t0:.0f} s", flush=True)
    flush()
    e1 = np.stack([emb[p[0]] for p in pairs])
    e2 = np.stack([emb[p[1]] for p in pairs])
    same = np.array([p[2] for p in pairs])
    fold = np.array([p[3] for p in pairs])
    out = os.path.join(data, "lfw_pairs_facenet.npz")
    np.savez_compressed(out, emb1=e1, emb2=e2, issame=same, fold=fold)
    print(f"[lfw] {len(keys)} images embedded in {time.time() - t0:.0f} s; MTCNN found no face in {nofail}; wrote {out}", flush=True)


if __name__ == "__main__":
    main()
