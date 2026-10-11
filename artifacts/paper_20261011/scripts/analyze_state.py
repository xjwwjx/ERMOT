#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""状态演化分析：漂移 / 单步更新幅度 / 有效秩 / 跨层 CKA / 消失-重现间隔。

用法:
    analyze_state.py <root> <cell> [<cell> ...] [--max-expr N] [--out report.json]

约定：<root>/<cell>/state/results_epoch*/<video>/<expr>/*.pt
每个 .pt 含: frame, n, obj_idxes(n,), state_in(n,256), state_out(n,256), l1/l2/l3(n,256)  (fp16)

状态定义（与论文叙事对齐）：
    state_in (t)  = ETTL 更新**前**的 output_embedding（上一帧末状态经 QIM 传递而来）
    state_out(t)  = ETTL 更新**后**的 output_embedding（本帧用于预测的状态）
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import torch

KEYS = ["state_in", "state_out", "l1", "l2", "l3"]
DT_LIST = [1, 2, 4, 8, 16]


# ---------------------------------------------------------------- 装载
def pack_expression(files):
    """把单表达式的逐帧小文件拼成紧凑数组。"""
    files = sorted(files)
    frames, idx_list, off = [], [], [0]
    buf = {k: [] for k in KEYS}
    for p in files:
        d = torch.load(p, map_location="cpu", weights_only=False)
        idx = d["obj_idxes"].numpy()
        frames.append(int(d["frame"]))
        idx_list.append(idx)
        for k in KEYS:
            if k in d:
                buf[k].append(d[k].float().numpy())
        off.append(off[-1] + idx.shape[0])
    out = {
        "frames": np.asarray(frames, dtype=np.int32),
        "idx": np.concatenate(idx_list) if idx_list else np.zeros(0, dtype=np.int64),
        "off": np.asarray(off, dtype=np.int64),
    }
    for k in KEYS:
        out[k] = np.concatenate(buf[k]) if buf[k] else np.zeros((0, 256), dtype=np.float32)
    return out


def load_cell(cell_dir, max_expr=None):
    """返回 {expr_key: packed}。"""
    root = os.path.join(cell_dir, "state")
    groups = defaultdict(list)
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(".pt"):
                rel = os.path.relpath(dp, root)
                groups[rel].append(os.path.join(dp, f))
    keys = sorted(groups)
    if max_expr:
        keys = keys[:max_expr]
    out = {}
    for i, k in enumerate(keys):
        out[k] = pack_expression(groups[k])
        if (i + 1) % 20 == 0:
            print("    packed %d/%d" % (i + 1, len(keys)), flush=True)
    return out


# ---------------------------------------------------------------- 指标
def cos_dist(a, b, eps=1e-8):
    """1 - cos(a,b)，对 scale 不敏感。"""
    na = np.linalg.norm(a, axis=-1, keepdims=True)
    nb = np.linalg.norm(b, axis=-1, keepdims=True)
    return 1.0 - (a * b).sum(-1) / (np.maximum(na * nb, eps).squeeze(-1))


def rel_l2(a, b, eps=1e-8):
    """||a-b|| / (||a||+||b||)/2 —— 归一化后的相对位移。"""
    num = np.linalg.norm(a - b, axis=-1)
    den = 0.5 * (np.linalg.norm(a, axis=-1) + np.linalg.norm(b, axis=-1)) + eps
    return num / den


def effective_rank(X, eps=1e-12):
    """exp(熵(归一化奇异值)) —— Roy & Vetterli 的有效秩。X: (K,D), K>=2。"""
    if X.shape[0] < 2:
        return np.nan
    s = np.linalg.svd(X, compute_uv=False)
    s = s[s > eps]
    if s.size == 0:
        return np.nan
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def participation_ratio(X, eps=1e-12):
    if X.shape[0] < 2:
        return np.nan
    s2 = np.linalg.svd(X, compute_uv=False) ** 2
    return float((s2.sum() ** 2) / (np.maximum((s2 ** 2).sum(), eps)))


def cka(X, Y, eps=1e-9):
    """线性 CKA，X:(K,Dx) Y:(K,Dy)，K>=2 且需中心化。"""
    if X.shape[0] < 2:
        return np.nan
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    xty = np.linalg.norm(X.T @ Y, "fro") ** 2
    xtx = np.linalg.norm(X.T @ X, "fro")
    yty = np.linalg.norm(Y.T @ Y, "fro")
    return float(xty / (xtx * yty + eps))


def per_frame_rows(pk):
    """yield (frame, idx_array, {key: (K,D)})，只含 K>=1 的帧。"""
    off, frames, idx = pk["off"], pk["frames"], pk["idx"]
    for i in range(len(frames)):
        a, b = int(off[i]), int(off[i + 1])
        K = b - a
        if K <= 0:
            continue
        yield i, int(frames[i]), idx[a:b], {k: pk[k][a:b] for k in KEYS}


# ---------------------------------------------------------------- 主分析
def analyze(cell, data):
    res = {"cell": cell, "n_expr": len(data)}
    n_pair = {dt: 0 for dt in DT_LIST}
    acc = {dt: [] for dt in DT_LIST}
    upd = []
    er = {k: [] for k in KEYS}
    pr = {k: [] for k in KEYS}
    cka_acc = defaultdict(list)
    sanity = []
    er_norm = []
    er_by_k = defaultdict(list)
    kbin = defaultdict(list)
    kpf, nfr, ntot = [], 0, 0
    life_frames = []          # 每个对象的存活帧数
    life_drift = []           # 每个对象首末状态 cos 距离

    for expr, pk in data.items():
        rows = list(per_frame_rows(pk))
        nfr += len(rows)
        # obj -> {frame_idx: row_position}
        pos = defaultdict(dict)
        for fi, fr, idxs, blk in rows:
            for j, k in enumerate(idxs.tolist()):
                pos[k][fi] = j

        for fi, fr, idxs, blk in rows:
            K = idxs.shape[0]
            kpf.append(K)
            ntot += K
            # 单步更新幅度 state_in -> state_out（逐对象展开）
            upd.extend(rel_l2(blk["state_in"], blk["state_out"]).tolist())
            for k in KEYS:
                er[k].append(effective_rank(blk[k]))
                pr[k].append(participation_ratio(blk[k]))
            for a, b in [("l1", "l2"), ("l2", "l3"), ("l1", "l3"),
                         ("state_in", "state_out")]:
                cka_acc["%s|%s" % (a, b)].append(cka(blk[a], blk[b]))
            # 健全性自检：l3 就是 state_out（同一张量，仅 reshape），CKA 应恒为 1
            sanity.append(float(cka(blk["l3"], blk["state_out"])))
            # 逐帧：有效秩 / K、按 K 分箱
            e = effective_rank(blk["state_out"])
            if np.isfinite(e):
                er_norm.append(e / max(K, 1))
                kb = "2-3" if K <= 3 else "4-8" if K <= 8 else "9-16" if K <= 16 else "17+"
                er_by_k[kb].append(e)
                kbin[kb].append(K)

        # 漂移 vs Δt（同一 obj 在同一表达式内的两帧）
        for k, fmap in pos.items():
            fs = sorted(fmap)
            fset = set(fs)
            for fi in fs:
                for dt in DT_LIST:
                    if (fi + dt) not in fset:
                        continue
                    a = pk["state_out"][pk["off"][fi] + fmap[fi]]
                    b = pk["state_out"][pk["off"][fi + dt] + fmap[fi + dt]]
                    acc[dt].append(float(cos_dist(a[None], b[None])[0]))
                    n_pair[dt] += 1
            # 对象寿命：存活帧数 + 首末状态漂移
            # （注：obj_idx 是递增计数器，对象离开再回来会拿到**新 id**，不会复用
            #   ⇒ 不存在"消失-重现"配对，原 gap 指标恒为 0，已弃用）
            if len(fs) >= 2:
                life_frames.append(len(fs))
                a = pk["state_out"][pk["off"][fs[0]] + fmap[fs[0]]]
                b = pk["state_out"][pk["off"][fs[-1]] + fmap[fs[-1]]]
                life_drift.append(float(cos_dist(a[None], b[None])[0]))

    def ms(v):
        v = np.asarray([x for x in v if np.isfinite(x)], dtype=np.float64)
        if v.size == 0:
            return None
        return {"mean": float(v.mean()), "std": float(v.std()),
                "median": float(np.median(v)), "n": int(v.size)}

    res["n_frames"] = nfr
    res["n_state_rows"] = ntot
    res["K_per_frame"] = ms(kpf)
    res["update_magnitude_in_to_out"] = ms(upd)
    res["drift_vs_dt"] = {
        str(dt): {"cos_dist": ms(acc[dt]), "n_pairs": n_pair[dt]} for dt in DT_LIST}
    res["effective_rank"] = {k: ms(er[k]) for k in KEYS}
    res["participation_ratio"] = {k: ms(pr[k]) for k in KEYS}
    res["cka"] = {k: ms(v) for k, v in cka_acc.items()}
    res["sanity_cka_l3_stateout"] = ms(sanity)
    res["effective_rank_over_K"] = ms(er_norm)
    res["er_by_Kbin"] = {b: ms(v) for b, v in er_by_k.items()}
    res["K_per_bin"] = {b: ms(v) for b, v in kbin.items()}
    res["object_lifetime_frames"] = ms(life_frames)
    res["object_lifetime_first_last_cos"] = ms(life_drift)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--max-expr", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    reports = []
    for c in a.cells:
        d = os.path.join(a.root, c)
        if not os.path.isdir(os.path.join(d, "state")):
            print("[SKIP] %s 无 state/" % d)
            continue
        print("=== cell %s ===" % c, flush=True)
        data = load_cell(d, a.max_expr)
        print("    expressions=%d" % len(data), flush=True)
        reports.append(analyze(c, data))

    # ---------------- 打印 ----------------
    print("\n" + "=" * 78)
    print("%-26s %s" % ("metric", "  ".join("%-16s" % r["cell"] for r in reports)))
    print("=" * 78)

    def line(name, fn):
        print("%-26s %s" % (name, "  ".join("%-16s" % fn(r) for r in reports)))

    def fmt(m, p=4):
        return "—" if m is None else ("%.*f±%.*f" % (p, m["mean"], p, m["std"]))

    line("exprs", lambda r: str(r["n_expr"]))
    line("frames", lambda r: str(r["n_frames"]))
    line("state rows", lambda r: str(r["n_state_rows"]))
    line("K / frame", lambda r: fmt(r["K_per_frame"], 2))
    line("ETTL update |in→out|", lambda r: fmt(r["update_magnitude_in_to_out"]))
    print("-" * 78)
    print("状态漂移  cos_distance(state_out[t], state_out[t+Δt])")
    for dt in DT_LIST:
        def f(r, dt=dt):
            d = r["drift_vs_dt"][str(dt)]
            return "—" if d["cos_dist"] is None else "%s (n=%d)" % (fmt(d["cos_dist"]), d["n_pairs"])
        line("  Δt=%d" % dt, f)
    print("-" * 78)
    for k in KEYS:
        line("eff.rank %s" % k, lambda r, k=k: fmt(r["effective_rank"][k], 2))
    for k in KEYS:
        line("part.ratio %s" % k, lambda r, k=k: fmt(r["participation_ratio"][k], 2))
    print("-" * 78)
    for key in ["l1|l2", "l2|l3", "l1|l3", "state_in|state_out"]:
        line("CKA %s" % key,
             lambda r, key=key: fmt(r["cka"].get(key), 4))
    line("CKA l3|state_out(自检)", lambda r: fmt(r["sanity_cka_l3_stateout"], 4))
    print("-" * 78)
    line("eff.rank / K", lambda r: fmt(r["effective_rank_over_K"], 3))
    for b in ["2-3", "4-8", "9-16", "17+"]:
        line("  eff.rank @K=%s" % b,
             lambda r, b=b: (fmt(r["er_by_Kbin"][b], 2) if r["er_by_Kbin"].get(b) else "—"))
    print("-" * 78)
    line("对象寿命(帧)", lambda r: fmt(r["object_lifetime_frames"], 1))
    line("对象首末状态 cos 距", lambda r: fmt(r["object_lifetime_first_last_cos"]))
    print("=" * 78)

    if a.out:
        json.dump(reports, open(a.out, "w"), ensure_ascii=False, indent=1)
        print("saved -> %s" % a.out)


if __name__ == "__main__":
    main()
