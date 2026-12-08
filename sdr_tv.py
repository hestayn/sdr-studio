#!/usr/bin/env python3
"""
SDR Studio - Analog TV (PAL B/G, negatif modülasyon) siyah-beyaz video çözücü.

RTL-SDR en çok ~2.4 MHz kanal yakalar, PAL videosu ~5 MHz'dir. Bu yüzden görüntü
taşıyıcısı bandın alt ucuna yerleştirilir ve videonun ilk ~2 MHz'i alınır
(düşük çözünürlüklü, renksiz ama okunabilir görüntü). Renk (4.43 MHz) ve ses (+5.5 MHz)
bant dışında kalır.

Kullanım:  dec = TvDecoder(sr);  fields = dec.process(iq_complex64)  -> [uint8 (288, 128), ...]
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

LINE_HZ = 15625.0
CARRIER_OFFSET_MHZ = 0.9        # görüntü taşıyıcısı merkezin bu kadar altında olur
ACTIVE_START_US = 11.0
ACTIVE_US = 52.0
FIELD_ROWS = 288
SKIP_LINES = 19                 # dikey senkrondan sonra görüntü başlayana kadar


class TvDecoder:
    def __init__(self, sr: float, invert: bool = False):
        self.sr = float(sr)
        self.T = self.sr / LINE_HZ
        self.invert = invert           # True: pozitif modülasyon (nadir)
        self.buf = np.zeros(0, np.float32)
        self.next_t: Optional[float] = None
        self.lo, self.hi = None, None
        self.coast = 0
        self.cur: List[np.ndarray] = []
        self.vcount = 0
        self.locked = False
        self.line_q = 0.0              # kilit kalitesi 0..1 (bulunan senkron oranı)
        self._off = ACTIVE_START_US * 1e-6 * self.sr
        self._span = ACTIVE_US * 1e-6 * self.sr
        # genişlik örnekleme hızına göre ölçeklenir: daha yüksek SR -> daha fazla yatay piksel
        # (gerçek yakalanan video bant genişliğini olduğu gibi kullanır, gereksiz enterpolasyon yapmaz)
        self.width = int(np.clip(round(self._span), 64, 400))
        self._pos = (np.arange(self.width) * (self._span / self.width)).astype(np.float32)

    # ------------------------------------------------------------------ #
    def process(self, iq: np.ndarray) -> List[np.ndarray]:
        e = np.abs(iq).astype(np.float32)
        self.buf = np.concatenate((self.buf, e))
        need = int(self.sr * 0.10)
        fields: List[np.ndarray] = []
        if len(self.buf) < need:
            return fields
        buf = self.buf
        # seviye normalizasyonu: senkron ucu = 1, beyaz ~ 0
        hi = float(np.percentile(buf[::7], 99.8))
        lo = float(np.percentile(buf[::7], 0.5))
        if self.hi is None:
            self.lo, self.hi = lo, hi
        else:
            self.lo += 0.2 * (lo - self.lo)
            self.hi += 0.2 * (hi - self.hi)
        span = max(self.hi - self.lo, 1e-6)
        n = (buf - self.lo) / span
        if self.invert:
            n = 1.0 - n
        s = (n[:-2] + n[1:-1] + n[2:]) / 3.0
        s = np.concatenate(([s[0]], s, [s[-1]]))
        thr = 0.86
        above = s > thr
        edges = np.flatnonzero(above[1:] & ~above[:-1]) + 1

        T = self.T
        end_limit = len(buf) - T - self._off - self._span - 8
        if self.next_t is None or self.coast > 60:
            t0 = self._acquire(edges)
            if t0 is None:
                self.buf = buf[-int(self.sr * 0.02):]
                self.next_t = None
                self.locked = False
                return fields
            self.next_t = float(t0)
            self.coast = 0

        t = self.next_t
        found = 0
        total = 0
        starts = []
        while t < end_limit:
            j = np.searchsorted(edges, t - 6)
            if j < len(edges) and abs(edges[j] - t) <= 6:
                err = edges[j] - t
                t = t + 0.5 * err
                T += 0.002 * err
                self.coast = 0
                found += 1
            else:
                self.coast += 1
            total += 1
            starts.append(t)
            t += T
        self.T = float(np.clip(T, self.sr / LINE_HZ * 0.995, self.sr / LINE_HZ * 1.005))
        self.line_q = found / max(total, 1)
        self.locked = self.line_q > 0.5

        starts_a = np.array(starts, np.float64)
        if len(starts_a):
            # satır başına video örnekleri (doğrusal interpolasyon)
            pos = starts_a[:, None] + self._off + self._pos[None, :]
            i0 = np.floor(pos).astype(np.int64)
            fr = (pos - i0).astype(np.float32)
            vid = n[i0] * (1 - fr) + n[i0 + 1] * fr
            if vid.shape[1] >= 5:
                # ucuz gürültü azaltma + kenar belirginleştirme (satır başına birkaç numpy işlemi, CPU maliyeti düşük)
                pad = np.pad(vid, ((0, 0), (1, 1)), mode="edge")
                blur = (pad[:, :-2] + vid + pad[:, 2:]) / 3.0
                den = 0.65 * vid + 0.35 * blur
                vid = den + 0.5 * (den - blur)
            # sinyal oranı: satır boyunca senkron seviyesinde geçen kesir (dikey senkron tespiti)
            cs = np.concatenate(([0], np.cumsum(above, dtype=np.int64)))
            a = starts_a.astype(np.int64)
            b = np.minimum(a + int(self.T), len(buf) - 1)
            frac = (cs[b] - cs[a]) / np.maximum(b - a, 1)

            lo_v, hi_v = np.percentile(vid, 2), np.percentile(vid, 98)
            br = np.clip((hi_v - vid) / max(hi_v - lo_v, 1e-6), 0, 1) ** 0.9
            br8 = (br * 255).astype(np.uint8)
            for k in range(len(starts_a)):
                if frac[k] > 0.35:
                    self.vcount += 1
                    continue
                if self.vcount >= 2:                       # dikey senkron bitti -> alan sınırı
                    if len(self.cur) >= SKIP_LINES + FIELD_ROWS:
                        fields.append(np.stack(self.cur[SKIP_LINES:SKIP_LINES + FIELD_ROWS]))
                    self.cur = []
                self.vcount = 0
                self.cur.append(br8[k])
                if len(self.cur) > 340:                    # senkron kaybı: taşmayı önle
                    self.cur = self.cur[-340:]

        consumed = int(t - 2 * T)
        consumed = max(0, min(consumed, len(buf)))
        self.buf = buf[consumed:]
        self.next_t = t - consumed
        return fields

    # ------------------------------------------------------------------ #
    def _acquire(self, edges: np.ndarray) -> Optional[float]:
        """Ardışık, T aralıklı en çok kenarı veren başlangıç kenarını bul."""
        T = self.T
        best, best_cnt = None, 0
        for e0 in edges[:80]:
            cnt, t = 0, float(e0)
            for _ in range(40):
                t += T
                j = np.searchsorted(edges, t - 5)
                if j < len(edges) and abs(edges[j] - t) <= 5:
                    cnt += 1
                    t = float(edges[j])
            if cnt > best_cnt:
                best, best_cnt = float(e0), cnt
        return best if best_cnt >= 25 else None


def analyze_tv(row: np.ndarray, f0: float, f1: float) -> List[dict]:
    """
    470-694 MHz süpürme satırından UHF kanallarını sınıflandır.
    Dönüş: [{ch, lo, vision, sound, kind('analog'|'dijital'|'boş'), snr, snd}] kanal sırasıyla.
    """
    n = len(row)
    bw = (f1 - f0) / n

    def sl(a_mhz, b_mhz):
        a = max(0, int((a_mhz * 1e6 - f0) / bw))
        b = min(n, int((b_mhz * 1e6 - f0) / bw))
        return row[a:b] if b > a else np.zeros(1, np.float32)

    out = []
    for ch in range(21, 49):
        lo = 306 + 8 * ch - 4
        if lo * 1e6 < f0 or (lo + 8) * 1e6 > f1:
            continue
        seg = sl(lo, lo + 8)
        if len(seg) < 8:
            continue
        floor = float(np.percentile(seg, 20))
        med = float(np.median(seg))
        vis = float(sl(lo + 1.15, lo + 1.35).max())
        snd = float(sl(lo + 6.65, lo + 6.85).max())
        snr = vis - floor
        # yan kanalların tabanına göre düz yükselme = dijital blok
        side = np.concatenate((sl(lo - 12, lo - 8), sl(lo + 16, lo + 20)))
        side_floor = float(np.percentile(side, 20)) if len(side) > 8 else floor
        if snr > 20 and snd - floor > 6:
            kind = "analog"
        elif med - side_floor > 8:
            kind = "dijital"
        else:
            kind = "boş"
        out.append(dict(ch=ch, lo=lo, vision=lo + 1.25, sound=lo + 6.75, kind=kind,
                        snr=float(snr), snd=float(snd - floor), level=vis))
    return out
