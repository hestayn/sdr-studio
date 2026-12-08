#!/usr/bin/env python3
"""SDR Studio - spektrumdan otomatik sinyal tespiti ve gürültü tabanı kestirimi."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy import ndimage
from scipy import signal as sps

from sdr_antenna import find_bands


def estimate_floor(db: np.ndarray, f0: float, f1: float):
    """
    Blok blok düşük yüzdelik (%20) ile gürültü tabanı eğrisi çıkarır.
    Yoğun bantlarda (FM gibi) ortanca yukarı kayacağı için düşük yüzdelik kullanılır.
    Dönüş: (taban dizisi [db ile aynı uzunlukta], blok merkez frekansları Hz, blok değerleri)
    """
    n = len(db)
    nblk = int(np.clip(n // 400, 1, 64))
    edges = np.linspace(0, n, nblk + 1).astype(int)
    cen, val = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < 4:
            continue
        cen.append((a + b) / 2.0)
        val.append(np.percentile(db[a:b], 20) + 1.0)
    cen = np.array(cen)
    val = np.array(val)
    if len(val) >= 3:
        val = ndimage.uniform_filter1d(val, 3, mode="nearest")
    floor = np.interp(np.arange(n), cen, val)
    binw = (f1 - f0) / n
    return floor.astype(np.float32), f0 + (cen + 0.5) * binw, val


def _guess(bw_khz: float, band_mode: str) -> str:
    if band_mode and band_mode != "-":
        return band_mode
    if bw_khz >= 1500:
        return "dijital (geniş)"
    if bw_khz >= 120:
        return "WFM"
    if bw_khz >= 25:
        return "dijital/NFM"
    return "NFM"


def detect_signals(db: np.ndarray, f0: float, f1: float, min_snr: float = 10.0,
                   max_signals: int = 250) -> Dict:
    """db: dBFS dizisi (f0..f1 Hz arası eşit aralıklı). SNR = tepe - yerel gürültü tabanı."""
    n = len(db)
    binw = (f1 - f0) / n
    floor, fc_hz, fc_db = estimate_floor(db, f0, f1)
    sm = ndimage.uniform_filter1d(db.astype(np.float32), 3)
    snr = sm - floor
    out: List[dict] = []
    idx, _ = sps.find_peaks(snr, height=min_snr, prominence=max(3.0, min_snr * 0.5))
    if len(idx):
        w = sps.peak_widths(snr, idx, rel_height=0.5)[0] * binw          # Hz
        for i, wd in zip(idx, w):
            fhz = f0 + (i + 0.5) * binw
            out.append(dict(f=fhz, db=float(sm[i]), snr=float(snr[i]), bw=float(max(wd, binw))))
        # çok tepeli (modülasyonlu) sinyalleri birleştir: komşu tepeler bant genişliğinin yarısından yakınsa
        out.sort(key=lambda s: s["f"])
        merged: List[dict] = []
        for s in out:
            if merged:
                p = merged[-1]
                gap = s["f"] - p["f"]
                if gap < max(0.5 * max(s["bw"], p["bw"]), 25e3):
                    if s["snr"] > p["snr"]:
                        s["bw"] = max(s["bw"], p["bw"], gap + 0.5 * (s["bw"] + p["bw"]) / 2)
                        merged[-1] = s
                    else:
                        p["bw"] = max(p["bw"], s["bw"])
                    continue
            merged.append(s)
        out = merged
    for s in out:
        mhz = s["f"] / 1e6
        bands = find_bands(mhz)
        s["band"] = bands[0][2] if bands else "-"
        s["mode"] = _guess(s["bw"] / 1e3, bands[0][3] if bands else "-")
    out.sort(key=lambda s: -s["snr"])
    return dict(sigs=out[:max_signals], total=len(out), fc_mhz=fc_hz / 1e6, fc_db=fc_db,
                floor_med=float(np.median(floor)), occupancy=float(np.mean(snr > 6.0) * 100.0))
