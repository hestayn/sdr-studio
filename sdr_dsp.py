#!/usr/bin/env python3
"""
SDR Studio - Sürücü + DSP çekirdeği (RTL-SDR Blog V4)

* RtlSdr        : librtlsdr için ctypes arayüzü (pyrtlsdr gerekmez)
* power_spectrum: IQ -> dBFS güç spektrumu
* Demodulator   : VFO kaydır -> decimate -> kanal filtresi -> WFM/NFM/AM/USB/LSB/CW
* AudioSink     : paplay / aplay üzerinden ses çıkışı
"""

from __future__ import annotations

import ctypes
import math
import queue
import shutil
import subprocess
import threading
from typing import List, Optional

import numpy as np
from scipy import fft as sfft
from scipy import signal as sps

AUDIO_RATE = 48000

# Her biri 48 kHz'in ve 240 kHz'in tam katı olan örnekleme hızları (ses dönüşümü temiz olsun diye)
SAMPLE_RATES = [240_000, 960_000, 1_200_000, 1_440_000, 1_920_000, 2_400_000, 2_880_000]

# RTL-SDR Blog V4: 500 kHz - 1766 MHz (28.8 MHz altı dahili up-converter ile)
FREQ_MIN_HZ = 500_000
FREQ_MAX_HZ = 1_766_000_000


# --------------------------------------------------------------------------- #
#  Sürücü
# --------------------------------------------------------------------------- #
class RtlSdr:
    def __init__(self, index: int = 0):
        self.index = index
        self.lib = self._load()
        self.dev = ctypes.c_void_p(None)
        self._buf = (ctypes.c_uint8 * 0)()
        self._proto()

    @staticmethod
    def _load() -> ctypes.CDLL:
        for name in ("/usr/local/lib/librtlsdr.so.0", "/usr/local/lib/librtlsdr.so",
                     "librtlsdr.so.0", "librtlsdr.so"):
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
        raise RuntimeError("librtlsdr bulunamadı (rtl-sdr sürücüsü kurulu mu?)")

    def _fn(self, name, argtypes, restype=ctypes.c_int):
        try:
            f = getattr(self.lib, name)
        except AttributeError:
            return None
        f.argtypes = argtypes
        f.restype = restype
        return f

    def _proto(self):
        v, i, u = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32
        self._count = self._fn("rtlsdr_get_device_count", [], u)
        self._name = self._fn("rtlsdr_get_device_name", [u], ctypes.c_char_p)
        self._open = self._fn("rtlsdr_open", [ctypes.POINTER(v), u])
        self._close = self._fn("rtlsdr_close", [v])
        self._set_sr = self._fn("rtlsdr_set_sample_rate", [v, u])
        self._get_sr = self._fn("rtlsdr_get_sample_rate", [v], u)
        self._set_fc = self._fn("rtlsdr_set_center_freq", [v, u])
        self._set_ppm = self._fn("rtlsdr_set_freq_correction", [v, i])
        self._gmode = self._fn("rtlsdr_set_tuner_gain_mode", [v, i])
        self._set_gain = self._fn("rtlsdr_set_tuner_gain", [v, i])
        self._get_gains = self._fn("rtlsdr_get_tuner_gains", [v, ctypes.POINTER(i)])
        self._agc = self._fn("rtlsdr_set_agc_mode", [v, i])
        self._bias = self._fn("rtlsdr_set_bias_tee", [v, i])
        self._reset = self._fn("rtlsdr_reset_buffer", [v])
        self._read = self._fn("rtlsdr_read_sync", [v, v, i, ctypes.POINTER(i)])
        self._CB = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_uint32, ctypes.c_void_p)
        self._read_async = self._fn("rtlsdr_read_async", [v, self._CB, v, u, u])
        self._cancel = self._fn("rtlsdr_cancel_async", [v])
        self._stream_th: Optional[threading.Thread] = None
        self._cb = None
        self.dropped = 0

    # -- açma / kapama
    def open(self) -> dict:
        if self._count() == 0:
            raise RuntimeError("RTL-SDR cihazı bulunamadı. USB bağlantısını kontrol edin.")
        rc = self._open(ctypes.byref(self.dev), self.index)
        if rc != 0:
            raise RuntimeError(
                f"RTL-SDR açılamadı (kod {rc}). Başka bir program (uydu alıcı, rtl_tcp, SDR++...) "
                "cihazı kullanıyor olabilir veya udev izni yok.")
        name = self._name(self.index)
        n = self._get_gains(self.dev, None)
        gains: List[float] = []
        if n > 0:
            arr = (ctypes.c_int * n)()
            self._get_gains(self.dev, arr)
            gains = [g / 10.0 for g in arr]
        self._reset(self.dev)
        return {"name": name.decode(errors="replace") if name else "RTL-SDR", "gains": gains}

    def close(self):
        self.stop_stream()
        if self.dev:
            self._close(self.dev)
            self.dev = ctypes.c_void_p(None)

    # -- ayarlar
    def set_sample_rate(self, sr: int) -> int:
        self._set_sr(self.dev, int(sr))
        actual = int(self._get_sr(self.dev)) if self._get_sr else int(sr)
        return actual or int(sr)

    def set_center_freq(self, hz: float) -> bool:
        return self._set_fc(self.dev, int(round(hz))) == 0

    def set_ppm(self, ppm: int):
        if self._set_ppm and ppm != 0:
            self._set_ppm(self.dev, int(ppm))
        elif self._set_ppm:
            self._set_ppm(self.dev, 0)

    def set_gain(self, gain_db: Optional[float]):
        """None -> otomatik (tuner AGC), sayı -> en yakın desteklenen manuel kazanç."""
        if gain_db is None:
            self._gmode(self.dev, 0)
            return
        self._gmode(self.dev, 1)
        self._set_gain(self.dev, int(round(gain_db * 10)))

    def set_agc(self, on: bool):
        if self._agc:
            self._agc(self.dev, 1 if on else 0)

    def set_bias_tee(self, on: bool):
        if self._bias:
            self._bias(self.dev, 1 if on else 0)

    def reset_buffer(self):
        self._reset(self.dev)

    # -- kesintisiz akış (async): işleme yavaşlasa da örnek kaybı olmaz
    def start_stream(self, q: "queue.Queue", sr: float):
        """Okuma ayrı iş parçacığında sürer; bloklar (uint8 ndarray) q'ya konur."""
        if self._stream_th:
            return
        nbytes = int(np.clip(round(sr * 2 * 0.04 / 16384) * 16384, 16384, 262144))
        self.dropped = 0

        def cb(buf, n, ctx):
            data = np.ctypeslib.as_array(buf, shape=(n,)).copy()
            try:
                q.put_nowait(data)
            except queue.Full:
                self.dropped += 1

        self._cb = self._CB(cb)
        self._reset(self.dev)
        self._stream_th = threading.Thread(
            target=lambda: self._read_async(self.dev, self._cb, None, 15, nbytes), daemon=True)
        self._stream_th.start()

    def stop_stream(self):
        if not self._stream_th:
            return
        self._cancel(self.dev)
        self._stream_th.join(3.0)
        self._stream_th = None

    @property
    def streaming(self) -> bool:
        return self._stream_th is not None

    # -- okuma (senkron; süpürme için)
    def read_raw(self, n_samples: int) -> np.ndarray:
        nbytes = int(n_samples) * 2
        if len(self._buf) < nbytes:
            self._buf = (ctypes.c_uint8 * nbytes)()
        got = ctypes.c_int(0)
        rc = self._read(self.dev, self._buf, nbytes, ctypes.byref(got))
        if rc != 0 or got.value != nbytes:
            raise IOError(f"USB okuma hatası (kod {rc}, {got.value}/{nbytes} bayt). "
                          "Cihaz çıkarılmış olabilir.")
        return np.frombuffer(self._buf, dtype=np.uint8, count=nbytes).copy()


def raw_to_iq(raw: np.ndarray) -> np.ndarray:
    """uint8 IQ -> complex64 (±1), DC ofseti çıkarılmış."""
    f = (raw.astype(np.float32) - 127.5) * np.float32(1.0 / 127.5)
    iq = f.view(np.complex64)
    iq -= iq.mean()
    return iq


# --------------------------------------------------------------------------- #
#  Spektrum
# --------------------------------------------------------------------------- #
_WINDOWS = {}


def get_window(n: int) -> np.ndarray:
    w = _WINDOWS.get(n)
    if w is None:
        w = sps.windows.blackmanharris(n, sym=False).astype(np.float32)
        _WINDOWS[n] = w
    return w


def power_spectrum(iq: np.ndarray, nfft: int, max_frames: int = 16) -> np.ndarray:
    """Ortalama güç spektrumu (dBFS), fftshift'li: merkez = nfft//2."""
    if len(iq) < nfft:
        iq = np.concatenate((iq, np.zeros(nfft - len(iq), np.complex64)))
    n = max(1, min(len(iq) // nfft, max_frames))
    w = get_window(nfft)
    seg = iq[: n * nfft].reshape(n, nfft) * w
    spec = sfft.fft(seg, axis=1, workers=2)
    p = (spec.real ** 2 + spec.imag ** 2).mean(axis=0) / (float(w.sum()) ** 2)
    p = np.fft.fftshift(p)
    return (10.0 * np.log10(p + 1e-20)).astype(np.float32)


# --------------------------------------------------------------------------- #
#  Filtre / decimator blokları (bloklar arası durumu korur)
# --------------------------------------------------------------------------- #
class FirDecim:
    """Polifaz FIR + D'ye decimate. Blok boyu serbest (artık örnekler saklanır)."""

    def __init__(self, D: int, cutoff: Optional[float] = None, mul: int = 16, beta: float = 8.0):
        self.D = D
        n = mul * D + 1
        cut = cutoff if cutoff else 0.8 / D          # Nyquist'e normalize
        self.h = sps.firwin(n, cut, window=("kaiser", beta)).astype(np.float32)
        self.L = -(-n // D) * D
        self.hist: Optional[np.ndarray] = None
        self.rem: Optional[np.ndarray] = None

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.rem is not None and len(self.rem):
            x = np.concatenate((self.rem, x))
        D = self.D
        m = len(x) // D * D
        self.rem = x[m:]
        x = x[:m]
        if m == 0:
            return x[:0]
        if self.hist is None:
            self.hist = np.zeros(self.L, x.dtype)
        c = np.concatenate((self.hist, x))
        y = sps.upfirdn(self.h, c, 1, D)
        self.hist = c[-self.L:]
        s = self.L // D
        return y[s: s + m // D].astype(x.dtype, copy=False)


class FftFilter:
    """Durum korumalı FIR (FFT tabanlı) - uzun filtreler için hızlı."""

    def __init__(self, taps: np.ndarray):
        self.h = taps
        self.n = len(taps)
        self.hist: Optional[np.ndarray] = None

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        if self.hist is None or self.hist.dtype != x.dtype:
            self.hist = np.zeros(self.n - 1, x.dtype)
        c = np.concatenate((self.hist, x))
        y = sps.fftconvolve(c, self.h, mode="valid")
        self.hist = c[-(self.n - 1):]
        return y.astype(x.dtype, copy=False)


def _factors(D: int) -> List[int]:
    """D'yi <=10'luk decimation aşamalarına böl."""
    primes, d, p = [], D, 2
    while d > 1 and p * p <= d:
        while d % p == 0:
            primes.append(p)
            d //= p
        p += 1
    if d > 1:
        primes.append(d)
    primes.sort(reverse=True)
    out: List[int] = []
    cur = 1
    for q in primes:
        if cur * q <= 10:
            cur *= q
        else:
            out.append(cur)
            cur = q
    if cur > 1:
        out.append(cur)
    return out


def _design_channel(cr: float, bw: float, center: float) -> np.ndarray:
    bw = float(np.clip(bw, 100.0, 0.9 * cr))
    n = int(np.clip(3.5 * cr / max(bw * 0.4, 50.0), 65, 1201)) | 1
    h = sps.firwin(n, bw / cr, window=("kaiser", 7.0))      # cutoff=(bw/2)/(cr/2)
    if center:
        t = np.arange(n) - (n - 1) / 2.0
        return (h * np.exp(2j * np.pi * center * t / cr)).astype(np.complex64)
    return h.astype(np.complex64)


MODES = ["WFM", "NFM", "AM", "USB", "LSB", "CW"]
DEFAULT_BW = {"WFM": 200_000, "NFM": 12_500, "AM": 10_000, "USB": 2_700, "LSB": 2_700, "CW": 500}
MODE_INFO = {
    "WFM": "Geniş bant FM - FM radyo (mono, 50 µs de-emphasis)",
    "NFM": "Dar bant FM - telsiz, amatör, PMR, denizcilik",
    "AM": "Genlik modülasyonu - havacılık, orta/kısa dalga, CB",
    "USB": "Üst yan bant - amatör (>10 MHz), askeri/ticari HF",
    "LSB": "Alt yan bant - amatör (<10 MHz)",
    "CW": "Mors (700 Hz ton)",
}
SSB_LOWCUT = 150.0
CW_PITCH = 700.0


class Demodulator:
    """
    Bir IQ akışından (merkez frekansa göre `offset_hz` kaydırılmış) tek kanal çıkarır.
    process() -> (ses float32 @48 kHz, kanal gücü dBFS, squelch açık mı)
    """

    def __init__(self, sr: float):
        self.sr = float(sr)
        self.phase = 0.0
        self.mode = None
        self.bw = None
        self.gate_open = False
        self.gate_gain = 0.0
        self.agc_gain = 20.0
        self.am_dc = 0.0
        self.cw_peak = 1e-6

    # -- zinciri kur
    def configure(self, mode: str, bw: float):
        if mode == self.mode and bw == self.bw:
            return
        self.mode, self.bw = mode, bw
        wfm = mode == "WFM"
        self.cr = 240_000.0 if wfm else float(AUDIO_RATE)
        D1 = max(1, int(round(self.sr / self.cr)))
        self.cr = self.sr / D1
        self.stages = [FirDecim(d) for d in _factors(D1)]

        center = {"USB": SSB_LOWCUT + bw / 2, "LSB": -(SSB_LOWCUT + bw / 2), "CW": CW_PITCH}.get(mode, 0.0)
        self.chan = FftFilter(_design_channel(self.cr, bw, center))
        self.prev = np.complex64(1.0)

        if wfm:
            self.wfm_dec = FirDecim(5, cutoff=15_000.0 / (self.cr / 2), mul=40, beta=8.0)
            a = 1.0 - math.exp(-1.0 / (AUDIO_RATE * 50e-6))
            self.de_b, self.de_a = [a], [1.0, a - 1.0]
            self.de_zi = np.zeros(1)
        if mode == "NFM":
            self.nfm_bp = FftFilter(sps.firwin(257, [300, 3400], pass_zero=False, fs=AUDIO_RATE).astype(np.float32))
        if mode == "AM":
            # sinyal yokken zarfın tüm kanal genişliğindeki çiğ gürültüsü yerine
            # ses bandına (hışırtıyı önemli ölçüde azaltır, konuşma/anons hâlâ anlaşılır)
            self.am_bp = FftFilter(sps.firwin(257, [300, 3400], pass_zero=False, fs=AUDIO_RATE).astype(np.float32))
        if mode in ("WFM", "NFM"):
            self.hp_zi = np.zeros(1)
        self.agc_gain = 20.0
        self.am_dc = 0.0
        self.cw_peak = 1e-6

    # -- bir blok işle
    def process(self, iq: np.ndarray, offset_hz: float, squelch_db: float, volume: float):
        n = len(iq)
        if offset_hz != 0.0:
            w = -2.0 * math.pi * offset_hz / self.sr
            ph = self.phase + w * np.arange(n, dtype=np.float64)
            x = iq * np.exp(1j * ph).astype(np.complex64)
            self.phase = (self.phase + w * n) % (2.0 * math.pi)
        else:
            x = iq
        for st in self.stages:
            x = st.process(x)
        y = self.chan.process(x)
        if len(y) == 0:
            return np.zeros(0, np.float32), -120.0, self.gate_open

        pw = float(np.mean(y.real ** 2 + y.imag ** 2))
        level_db = 10.0 * math.log10(pw + 1e-12)

        mode = self.mode
        if mode in ("WFM", "NFM"):
            audio = self._fm(y)
        elif mode == "AM":
            audio = self._am(y)
        elif mode == "CW":
            audio = self._cw(y)
        else:
            audio = self._ssb(y)
        audio = audio.astype(np.float32, copy=False)

        # squelch (histerezisli, tıklamasız rampa)
        if squelch_db <= -119.0:
            want = True
        elif level_db > squelch_db:
            want = True
        elif level_db < squelch_db - 2.0:
            want = False
        else:
            want = self.gate_open
        self.gate_open = want
        target = 1.0 if want else 0.0
        if len(audio):
            ramp = np.linspace(self.gate_gain, target, len(audio), dtype=np.float32)
            audio = audio * ramp * np.float32(volume)
            self.gate_gain = target
        return np.clip(audio, -1.0, 1.0), level_db, want

    # -- demodülatörler
    def _fm(self, y):
        z = np.concatenate((np.array([self.prev], np.complex64), y))
        self.prev = y[-1]
        d = np.angle(z[1:] * np.conj(z[:-1])).astype(np.float32)
        if self.mode == "WFM":
            d *= np.float32(self.cr / (2 * math.pi * 75_000.0))
            a = self.wfm_dec.process(d)
            if len(a) == 0:
                return a
            a, self.de_zi = sps.lfilter(self.de_b, self.de_a, a, zi=self.de_zi)
            a = a * 0.9
        else:
            d *= np.float32(self.cr / (2 * math.pi * 5_000.0))
            a = self.nfm_bp.process(d) * 0.9
        # DC (frekans hatası) at
        a, self.hp_zi = sps.lfilter([1.0, -1.0], [1.0, -0.9967], a, zi=self.hp_zi)
        return a

    def _am(self, y):
        mag = np.abs(y)
        new_dc = 0.95 * self.am_dc + 0.05 * float(mag.mean()) if self.am_dc > 0 else float(mag.mean())
        dc = np.linspace(self.am_dc if self.am_dc > 0 else new_dc, new_dc, len(mag), dtype=np.float32)
        self.am_dc = new_dc
        a = (mag - dc) / (dc + 1e-6) * 0.7
        return self.am_bp.process(a.astype(np.float32, copy=False))

    def _cw(self, y):
        # SSB'nin AGC'si (anlık RMS'yi hedefler) CW'nin açık/kapalı anahtarlamasıyla uyuşmaz:
        # ton kesildiğinde "zayıf sinyal" sanıp gürültü tabanını yükseltir ve zarfı bozar.
        # Burada kazanç, yalnızca son gerçek tepe seviyesine göre (yavaş sönümlü) ayarlanır;
        # boşluklarda dondurulur, gürültü yükseltilmez.
        a = y.real.astype(np.float32)
        rms = float(np.sqrt(np.mean(a * a))) + 1e-9
        self.cw_peak = max(rms, self.cw_peak * 0.995)
        tgt = min(0.2 / self.cw_peak, 400.0)
        g0 = self.agc_gain
        g1 = tgt if tgt < g0 else g0 + (tgt - g0) * 0.05
        self.agc_gain = g1
        return a * np.linspace(g0, g1, len(a), dtype=np.float32)

    def _ssb(self, y):
        a = y.real.astype(np.float32)
        rms = float(np.sqrt(np.mean(a * a))) + 1e-9
        tgt = min(0.15 / rms, 400.0)
        g0 = self.agc_gain
        g1 = tgt if tgt < g0 else g0 + (tgt - g0) * 0.05      # hızlı atak, yavaş bırakma
        self.agc_gain = g1
        return a * np.linspace(g0, g1, len(a), dtype=np.float32)


# --------------------------------------------------------------------------- #
#  Ses çıkışı
# --------------------------------------------------------------------------- #
class AudioSink:
    """PCM s16le mono 48 kHz'i paplay/aplay'e iletir. Hiçbir zaman çağıranı bloklamaz."""

    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None
        self.q: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=30)
        self.th: Optional[threading.Thread] = None
        self.player = ""

    def start(self) -> bool:
        if self.alive():
            return True
        self.proc = None
        if shutil.which("paplay"):
            cmd = ["paplay", "--raw", f"--rate={AUDIO_RATE}", "--channels=1", "--format=s16le",
                   "--latency-msec=120", "--client-name=SDR-Studio"]
        elif shutil.which("aplay"):
            cmd = ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(AUDIO_RATE), "-c", "1"]
        else:
            return False
        self.player = cmd[0]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        self.q = queue.Queue(maxsize=30)
        self.th = threading.Thread(target=self._writer, daemon=True)
        self.th.start()
        return True

    def _writer(self):
        proc = self.proc
        while True:
            data = self.q.get()
            if data is None or proc is None:
                break
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
            except (BrokenPipeError, ValueError, OSError):
                break
        if self.proc is proc:                      # çalma işlemi öldü: bir dahaki push otomatik yeniden başlatsın
            self.proc = None

    def push(self, pcm: bytes):
        if not self.alive():
            return
        try:
            self.q.put_nowait(pcm)
        except queue.Full:
            pass                                    # gecikmeyi büyütme, bloğu at

    def alive(self) -> bool:
        return bool(self.proc) and self.proc.poll() is None

    def stop(self):
        if not self.proc:
            return
        proc = self.proc
        self.proc = None
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
        except Exception:
            pass
        self.proc = None
