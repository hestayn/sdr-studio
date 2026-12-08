#!/usr/bin/env python3
"""
SDR Studio - telsizci (amatör telsiz) çözücüleri. Girdi: demodüle edilmiş ses (float32, 48 kHz).

  CwDecoder      Mors (otomatik ton ve hız takibi)
  RttyDecoder    RTTY / Baudot (varsayılan 45.45 baud, 170 Hz kaydırma; USB/LSB'de dinlenir)
  AprsDecoder    Packet / APRS, AFSK 1200 baud (Bell 202) + AX.25 + CRC  (144.800 MHz NFM)
  DtmfDecoder    Tuş sesleri

Her çözücü: feed(audio) -> str (yeni çözülen metin, yoksa "")
Not: Yalnızca açık, herkese yönelik amatör/telemetri protokolleri çözülür.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy import signal as sps

FS = 48000


# --------------------------------------------------------------------------- #
#  CW
# --------------------------------------------------------------------------- #
MORSE = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G", "....": "H",
    "..": "I", ".---": "J", "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O", ".--.": "P",
    "--.-": "Q", ".-.": "R", "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
    "-.--": "Y", "--..": "Z", "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
    ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9", ".-.-.-": ".", "--..--": ",",
    "..--..": "?", "-..-.": "/", "-...-": "=", ".-.-.": "+", "-....-": "-", ".--.-.": "@", "...-.-": "<SK>",
    "-.--.": "(", "-.--.-": ")", ".-...": "<AS>", "-.-.-": "<KA>", "...-.": "<SN>", "........": "<HH>",
}


class CwDecoder:
    BLK = 240  # 5 ms

    def __init__(self, fs: int = FS):
        self.fs = fs
        self.tone = None            # Hz
        self.acc = np.zeros(0, np.float32)
        self.ph = 0.0
        self.env_lp = 0.0
        self.noise = 0.0
        self.sig = 0.0
        self.nblk = 0
        self.on = False
        self.run = 0                # blok sayısı
        self.sym = ""
        self.unit = 12.0            # nokta uzunluğu (blok)
        self.hist: List[float] = []
        self.since_tone_check = 0
        self.word_sent = True
        self.wpm = 0.0

    def _find_tone(self, buf: np.ndarray):
        n = len(buf)
        w = np.hanning(n)
        sp = np.abs(np.fft.rfft(buf * w)) ** 2
        f = np.fft.rfftfreq(n, 1 / self.fs)
        m = (f > 300) & (f < 1500)
        if not m.any():
            return
        i = np.argmax(sp[m])
        peak = sp[m][i]
        if peak > 60 * np.median(sp[m]) + 1e-12:
            ft = f[m][i]
            if self.tone is None or abs(ft - self.tone) > 40:
                self.tone = ft
            else:
                self.tone = 0.7 * self.tone + 0.3 * ft

    def feed(self, audio: np.ndarray) -> str:
        self.acc = np.concatenate((self.acc, audio.astype(np.float32)))
        self.since_tone_check += len(audio)
        out = ""
        if self.tone is None or self.since_tone_check > self.fs:
            if len(self.acc) >= 8192:
                self._find_tone(self.acc[-8192:])
                self.since_tone_check = 0
            if self.tone is None:
                self.acc = self.acc[-16384:]
                return ""
        nblk = len(self.acc) // self.BLK
        if nblk == 0:
            return ""
        x = self.acc[:nblk * self.BLK]
        self.acc = self.acc[nblk * self.BLK:]
        t = (np.arange(len(x)) + self.ph)
        self.ph += len(x)
        z = x * np.exp(-2j * np.pi * self.tone / self.fs * t)
        env = np.abs(z.reshape(nblk, self.BLK).mean(axis=1))      # blok başına zarf
        for e in env:
            out += self._step(float(e))
        return out

    def _step(self, e: float) -> str:
        # eşik: gürültü ve sinyal tepe takibi
        self.nblk += 1
        if self.nblk <= 60:                                     # başlangıçta gürültü tabanını öğren
            self.noise += (e - self.noise) / self.nblk
            self.sig = max(self.sig, self.noise)
            return ""
        if e > self.sig:
            self.sig += 0.3 * (e - self.sig)
        else:
            self.sig += 0.0015 * (e - self.sig)
        if e < self.noise:
            self.noise += 0.3 * (e - self.noise)
        else:
            self.noise += 0.0015 * (e - self.noise)
        if self.sig < 6 * self.noise or self.sig < 2e-4:
            thr = 1e9                                           # sinyal yok
        else:
            thr = self.noise + 0.45 * (self.sig - self.noise)
        state = e > thr
        out = ""
        if state == self.on:
            self.run += 1
            # uzun sessizlik: sözcük sonu
            if not self.on and self.sym and self.run > 2.2 * self.unit:
                out += self._flush_sym()
            if not self.on and not self.word_sent and self.run > 5.5 * self.unit:
                out += " "
                self.word_sent = True
            if self.on and self.run > 12 * self.unit:           # takılı taşıyıcı
                self.run = int(12 * self.unit)
            return out
        # geçiş
        d = self.run
        if self.on:                                             # işaret bitti
            if d >= 2:                                          # <10 ms: parazit
                if d < 2.0 * self.unit:
                    self.sym += "."
                    self._learn(d, False)
                else:
                    self.sym += "-"
                    self._learn(d, True)
        else:                                                   # sessizlik bitti
            if d >= 2.0 * self.unit and self.sym:
                out += self._flush_sym()
                if d >= 5.0 * self.unit and not self.word_sent:
                    out += " "
                    self.word_sent = True
        self.on = state
        self.run = 1
        return out

    def _learn(self, d: int, dah: bool):
        u = d / 3.0 if dah else float(d)
        self.hist.append(u)
        self.hist = self.hist[-12:]
        if len(self.hist) >= 3:
            self.unit = float(np.clip(np.median(self.hist), 3, 60))
        self.wpm = 1.2 / (self.unit * 0.005)

    def _flush_sym(self) -> str:
        ch = MORSE.get(self.sym, "¿" if len(self.sym) > 1 else "")
        self.sym = ""
        if ch:
            self.word_sent = False
        return ch


# --------------------------------------------------------------------------- #
#  RTTY
# --------------------------------------------------------------------------- #
LTRS = "\0E\nA SIU\rDRJNFCKTZLWHYPQOBG\0MXV\0"
FIGS = "\0" + "3\n- \x0787\r$4',!:(5\")2#6019?&\0./;\0"


class RttyDecoder:
    def __init__(self, fs: int = FS, baud: float = 45.45, mark: Optional[float] = None,
                 space: Optional[float] = None, shift: float = 170.0):
        self.fs = fs
        self.baud = baud
        self.shift = shift
        self.mark, self.space = mark, space
        self.sps = fs / baud
        self.fig = False
        self.sig_acc = np.zeros(0, np.float32)
        self.since = 0
        self.t0 = 0
        self.sos = sps.butter(4, baud * 0.9, btype="low", fs=fs, output="sos")
        self.zm = self.zs = None
        self.B = np.zeros(0, np.int8)
        self.p = 0.0
        self.invert = False

    def _find_pair(self, buf: np.ndarray):
        n = len(buf)
        spc = np.abs(np.fft.rfft(buf * np.hanning(n))) ** 2
        f = np.fft.rfftfreq(n, 1 / self.fs)
        k = int(round(self.shift / (f[1] - f[0])))
        sm = np.convolve(spc, np.ones(3), "same")
        m = (f > 300) & (f < 3000)
        idx = np.flatnonzero(m)
        idx = idx[idx + k < len(spc)]
        score = np.minimum(sm[idx], sm[idx + k])         # iki ton da güçlü olmalı
        j = np.argmax(score)
        if score[j] < 40 * np.median(sm[m]):
            return False
        lo, hi = f[idx[j]], f[idx[j] + k]
        new = (lo, hi) if not self.invert else (hi, lo)   # amatör RTTY, USB: alçak ton = mark
        if self.mark is None or abs(new[0] - self.mark) > 20 or abs(new[1] - self.space) > 20:
            self.mark, self.space = new
            self.zm = self.zs = None
            self.B = np.zeros(0, np.int8)
            self.p = 0.0
        return True

    def feed(self, audio: np.ndarray) -> str:
        x = audio.astype(np.float32)
        self.sig_acc = np.concatenate((self.sig_acc, x))[-16384:]
        self.since += len(x)
        if self.mark is None or self.since > 2 * self.fs:
            if len(self.sig_acc) >= 16384:
                self._find_pair(self.sig_acc)
                self.since = 0
        if self.mark is None:
            self.t0 += len(x)
            return ""
        t = np.arange(len(x)) + self.t0
        self.t0 += len(x)
        if self.zm is None:
            self.zm = sps.sosfilt_zi(self.sos).astype(np.complex64) * 0
            self.zs = sps.sosfilt_zi(self.sos).astype(np.complex64) * 0
        zm, self.zm = sps.sosfilt(self.sos, x * np.exp(-2j * np.pi * self.mark / self.fs * t), zi=self.zm)
        zs, self.zs = sps.sosfilt(self.sos, x * np.exp(-2j * np.pi * self.space / self.fs * t), zi=self.zs)
        bit = (np.abs(zm) > np.abs(zs)).astype(np.int8)
        if self.invert:
            bit = 1 - bit
        self.B = np.concatenate((self.B, bit))
        B = self.B
        L = len(B)
        out = ""
        sp_ = self.sps
        p = int(self.p)
        while True:
            if p + 8 * sp_ >= L:
                break
            seg = B[p:int(p + 3 * sp_ * 20)]
            j = np.flatnonzero((seg[1:] == 0) & (seg[:-1] == 1))
            if len(j) == 0:
                p = max(p, L - int(8 * sp_))
                break
            e = p + int(j[0]) + 1
            if e + 7 * sp_ >= L:
                p = e - 1
                break
            vals = [int(B[int(e + (1.5 + k) * sp_)]) for k in range(5)]
            stop = int(B[int(e + 6.5 * sp_)])
            start_mid = int(B[int(e + 0.5 * sp_)])
            if stop == 1 and start_mid == 0:
                out += self._baudot(sum(v << n for n, v in enumerate(vals)))
                p = int(e + 6.6 * sp_)
            else:
                p = e + 1
        keep = max(p - 2, 0)
        self.B = B[keep:]
        self.p = p - keep
        return out

    def _baudot(self, v: int) -> str:
        if v == 31:
            self.fig = False
            return ""
        if v == 27:
            self.fig = True
            return ""
        c = (FIGS if self.fig else LTRS)[v]
        return "" if c in "\0\x07" else c


# --------------------------------------------------------------------------- #
#  AFSK 1200 / AX.25 / APRS
# --------------------------------------------------------------------------- #
def _crc16_x25(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc ^ 0xFFFF


def _call(b: bytes) -> str:
    cs = "".join(chr(c >> 1) for c in b[:6]).strip()
    ssid = (b[6] >> 1) & 0x0F
    return cs + (f"-{ssid}" if ssid else "")


def parse_ax25(frame: bytes) -> Optional[str]:
    if len(frame) < 17:
        return None
    dst = _call(frame[0:7])
    src = _call(frame[7:14])
    i = 14
    path = []
    last = frame[13]
    while not (last & 1) and i + 7 <= len(frame) and len(path) < 8:
        p = frame[i:i + 7]
        path.append(_call(p) + ("*" if p[6] & 0x80 else ""))
        last = p[6]
        i += 7
    if i + 2 > len(frame):
        return None
    info = frame[i + 2:].decode("latin-1", errors="replace")
    info = "".join(ch if ch.isprintable() else "·" for ch in info)
    return f"{src}>{dst}" + ("," + ",".join(path) if path else "") + f":{info}"


class AprsDecoder:
    BAUD = 1200.0

    def __init__(self, fs: int = FS):
        self.fs = fs
        self.sps = fs / self.BAUD
        self.acc = np.zeros(0, np.float32)
        self.prev_tail = np.zeros(0, np.float32)
        n = int(round(self.sps))
        # 1200/2200 Hz için karşılaştırma çekirdekleri (1 bit uzunluğu)
        t = np.arange(n) / fs
        self.k1 = np.exp(-2j * np.pi * 1200 * t)
        self.k2 = np.exp(-2j * np.pi * 2200 * t)
        self.bp = sps.butter(4, [900, 2500], btype="band", fs=fs, output="sos")
        self.zi = sps.sosfilt_zi(self.bp) * 0
        self.reset_state()
        self.count = 0

    def reset_state(self):
        self.lastbit = 1
        self.ones = 0
        self.cur: List[int] = []
        self.inframe = False
        self.pll = 0.0
        self.prev_sym = 1

    def feed(self, audio: np.ndarray) -> str:
        x, self.zi = sps.sosfilt(self.bp, audio.astype(np.float32), zi=self.zi)
        x = np.concatenate((self.prev_tail, x))
        n = len(self.k1)
        if len(x) < 4 * n:
            self.prev_tail = x
            return ""
        # kayan ilintilemeler: her örnekte son bit uzunluğunda pencere
        c1 = np.convolve(x, self.k1[::-1], "valid")
        c2 = np.convolve(x, self.k2[::-1], "valid")
        d = np.abs(c1) - np.abs(c2)             # >0: 1200 (mark/1), <0: 2200
        d = d / (np.abs(c1) + np.abs(c2) + 1e-9)
        # zaman geri kazanımı (DPLL): d işaret değişiminde faz sıfırlanır
        sym = (d > 0).astype(np.int8)
        res = []
        pll = self.pll
        prev = self.prev_sym
        step = 1.0 / self.sps
        # ilintileme penceresi gecikmesi nedeniyle örnekleme noktası pencere sonundadır
        for s in sym:
            pll += step
            if s != prev:
                pll = 0.5 * 0.7 + pll * 0.3 if abs(pll - 0.5) < 0.25 else 0.5   # geçiş bit sınırıdır
            prev = s
            if pll >= 1.0:
                pll -= 1.0
                res.append(int(s))
        self.pll = pll
        self.prev_sym = prev
        self.prev_tail = x[-(n - 1):]
        out = ""
        for bit in res:
            r = self._bit(bit)
            if r:
                out += r + "\n"
        return out

    def _bit(self, sym: int) -> str:
        # NRZI: değişim yok = 1, değişim = 0
        b = 1 if sym == self.lastbit else 0
        self.lastbit = sym
        if b == 1:
            self.ones += 1
            if self.inframe:
                if self.ones > 6:
                    self.inframe = False
                    self.cur = []
                else:
                    self.cur.append(1)
            return ""
        # b == 0
        ones = self.ones
        self.ones = 0
        if ones == 6:                            # bayrak 0x7E
            res = ""
            if self.inframe and len(self.cur) >= 136 + 6:
                self.cur = self.cur[:-6]                 # bayrağın 6 biri
                res = self._finish()
            self.inframe = True
            self.cur = []
            return res
        if ones == 5:                            # bit doldurma: 0'ı at
            return ""
        if ones > 6:
            self.inframe = False
            self.cur = []
            return ""
        if self.inframe:
            self.cur.append(0)
        return ""

    def _finish(self) -> str:
        bits = self.cur
        # bayrak biti 0111110: '1'ler zaten cur'a eklendi (5 adet) -> sondaki 5 biti at
        nb = len(bits) - len(bits) % 8
        # sondaki bayrak öncesi 5 bir cur içinde değil: _bit bayrak dalına girerken ones==6 olduğundan
        # bu bitler cur'a yazılmadı. cur doğrudan veri bitleridir.
        if nb < 136:
            return ""
        data = bytearray()
        for i in range(0, nb, 8):
            v = 0
            for k in range(8):
                v |= bits[i + k] << k
            data.append(v)
        for cand in (bytes(data), ):
            if _crc16_x25(cand) == 0xF0B8 or (_crc16_x25(cand[:-2]).to_bytes(2, "little") == cand[-2:]):
                s = parse_ax25(cand[:-2])
                if s:
                    self.count += 1
                    return s
        return ""


# --------------------------------------------------------------------------- #
#  DTMF
# --------------------------------------------------------------------------- #
class DtmfDecoder:
    ROWS = (697, 770, 852, 941)
    COLS = (1209, 1336, 1477, 1633)
    KEYS = ("123A", "456B", "789C", "*0#D")
    N = 960                      # 20 ms

    def __init__(self, fs: int = FS):
        self.fs = fs
        self.acc = np.zeros(0, np.float32)
        n = np.arange(self.N)
        self.ref = {f: np.exp(-2j * np.pi * f / fs * n) for f in self.ROWS + self.COLS}
        self.win = np.hanning(self.N)
        self.last = ""
        self.cnt = 0
        self.gap = 0

    def feed(self, audio: np.ndarray) -> str:
        self.acc = np.concatenate((self.acc, audio.astype(np.float32)))
        out = ""
        while len(self.acc) >= self.N:
            x = self.acc[:self.N] * self.win
            self.acc = self.acc[self.N:]
            tot = float(np.sum(x * x)) + 1e-12
            pw = {f: abs(np.dot(x, r)) ** 2 for f, r in self.ref.items()}
            r = max(self.ROWS, key=lambda f: pw[f])
            c = max(self.COLS, key=lambda f: pw[f])
            tone = pw[r] + pw[c]
            ok = (tone > 0.35 * tot * self.N / 2 * 0.5
                  and pw[r] > 3 * max(pw[f] for f in self.ROWS if f != r)
                  and pw[c] > 3 * max(pw[f] for f in self.COLS if f != c)
                  and 0.25 < pw[r] / pw[c] < 8)
            key = self.KEYS[self.ROWS.index(r)][self.COLS.index(c)] if ok else ""
            if key and key == self.last:
                self.cnt += 1
                if self.cnt == 2:
                    out += key
            elif key:
                self.last, self.cnt = key, 1
            else:
                self.gap += 1
                if self.gap >= 2:
                    self.last, self.cnt, self.gap = "", 0, 0
            if key:
                self.gap = 0
        return out


DECODERS = {
    "CW (Mors)": (CwDecoder, "CW", "CW modunda, ton ~600-800 Hz. Hız ve ton otomatik izlenir."),
    "RTTY (45.45 baud)": (RttyDecoder, "USB", "KD'de genelde USB. Kaydırma 170 Hz aranır; çıktı bozuksa 'Ters çevir' değil modu LSB yapın."),
    "APRS / Packet (1200 baud)": (AprsDecoder, "NFM", "144.800 MHz, NFM. AX.25 çerçeveleri CRC doğrulamasıyla gösterilir."),
    "DTMF (tuş sesleri)": (DtmfDecoder, "NFM", "NFM'de tuş sesleri rakama çevrilir."),
}


# Mevcut demodülasyon moduyla hangi çözücülerin anlamlı olduğu (hepsi aynı sesten,
# aynı anda çalışır; hangisi gerçekten bir şey çözerse onun adıyla görünür).
_AUTO_BY_MODE = {
    "CW": [("CW (Mors)", CwDecoder)],
    "USB": [("RTTY (45.45 baud)", RttyDecoder), ("CW (Mors)", CwDecoder)],
    "LSB": [("RTTY (45.45 baud)", RttyDecoder), ("CW (Mors)", CwDecoder)],
    "NFM": [("APRS / Packet (1200 baud)", AprsDecoder), ("DTMF (tuş sesleri)", DtmfDecoder)],
    "WFM": [("DTMF (tuş sesleri)", DtmfDecoder)],
}


class AutoDecoder:
    """Elle hangi çözücüyü deneyeceğini seçmek yerine: o anki demod moduna uyan
    çözücüleri aynı anda çalıştırır. Hangisi gerçekten metin üretirse, ilk kez
    ürettiğinde adıyla etiketlenip gösterilir; sonrası düz metin olarak akar."""

    def __init__(self, mode: str):
        self.mode = mode
        specs = _AUTO_BY_MODE.get(mode, [])
        self.subs = [(name, cls()) for name, cls in specs]
        self._announced = {name: False for name, _ in self.subs}

    def feed(self, audio: np.ndarray) -> str:
        out: List[str] = []
        for name, dec in self.subs:
            try:
                t = dec.feed(audio)
            except Exception:
                t = ""
            if t:
                if not self._announced[name]:
                    self._announced[name] = True
                    out.append(f"\n— {name} (otomatik tespit) —\n")
                out.append(t)
        return "".join(out)
