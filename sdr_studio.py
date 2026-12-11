#!/usr/bin/env python3
"""
SDR Studio - RTL-SDR Blog V4 için canlı spektrum + waterfall + demodülatör
Çalıştır:  ./studio.sh   (veya python3 sdr_studio.py)
"""

from __future__ import annotations

import json
import math
import queue
import sys
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import pyqtSignal
import pyqtgraph as pg

from collections import deque

from sdr_antenna import BANDS, antenna_html, find_bands
from sdr_detect import detect_signals
from sdr_decode import DECODERS, AutoDecoder
from sdr_tv import CARRIER_OFFSET_MHZ, TvDecoder, analyze_tv
from sdr_dsp import (AUDIO_RATE, CW_PITCH, DEFAULT_BW, FREQ_MAX_HZ, FREQ_MIN_HZ, MODE_INFO, MODES,
                     SAMPLE_RATES, AudioSink, Demodulator, RtlSdr, power_spectrum, raw_to_iq)

pg.setConfigOptions(imageAxisOrder="row-major", antialias=False, background="#10131a", foreground="#c8ccd4")

BASE = Path(__file__).resolve().parent
REC_DIR = BASE / "kayitlar"
SETTINGS = BASE / "ayarlar.json"
DEFAULT_GAINS = [0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6, 19.7, 20.7, 22.9, 25.4, 28.0,
                 29.7, 32.8, 33.8, 36.4, 37.2, 38.6, 40.2, 42.1, 43.4, 43.9, 44.5, 48.0, 49.6]
WF_ROWS = 300
WF_MAXCOLS = 4096
CURVE_MAXPTS = 8000
SWEEP_FLOOR = -120.0


# --------------------------------------------------------------------------- #
#  Alıcı iş parçacığı: tüm cihaz erişimi burada olur
# --------------------------------------------------------------------------- #
class SdrWorker(QtCore.QThread):
    rowReady = pyqtSignal(object, float, float)            # dB dizisi, f0 Hz, f1 Hz
    partial = pyqtSignal(object, float, float, float)      # süpürme sürerken ara görüntü
    info = pyqtSignal(dict)
    level = pyqtSignal(float, bool)
    notice = pyqtSignal(str)
    stats = pyqtSignal(float, int, int)
    tvField = pyqtSignal(object, float, bool)
    decoded = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, cfg: dict, dcfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.dcfg = dict(dcfg)
        self.cmdq: "queue.Queue" = queue.Queue()
        self._stop = False
        self.sdr: Optional[RtlSdr] = None
        self.demod: Optional[Demodulator] = None
        self.audio = AudioSink()
        self.wav: Optional[wave.Wave_write] = None
        self.iqf = None
        self.last_emit = 0.0
        self.sweep_row: Optional[np.ndarray] = None
        self.sweep_key = None
        self.blockq: "queue.Queue" = queue.Queue(maxsize=80)
        self.load = 0.0
        self.t_stat = 0.0
        self.tvcfg = dict(enabled=False, invert=False)
        self.tvdec: Optional[TvDecoder] = None
        self.dec = None
        self._dec_sel = ""      # son seçilen "decoder" komutunun değeri ("AUTO" dahil)
        self.noise_floor: Optional[float] = None   # otomatik squelch için izlenen gürültü tabanı (dBFS)

    # GUI iş parçacığından çağrılır
    def post(self, name: str, value=None):
        self.cmdq.put((name, value))

    def stop(self):
        self._stop = True

    # ---------------------------------------------------------------- #
    def run(self):
        try:
            self.sdr = RtlSdr()
            inf = self.sdr.open()
            self.info.emit(inf)
            self._apply_hw()
            if self.dcfg["enabled"] and self.dcfg.get("play", True):
                self._start_audio()
            while not self._stop:
                self._drain()
                if self.cfg["sweep"]:
                    if self.sdr.streaming:
                        self.sdr.stop_stream()
                    self._sweep()
                else:
                    if not self.sdr.streaming:
                        self._flush()
                        self.sdr.start_stream(self.blockq, self.cfg["sr"])
                    self._live()
        except Exception as e:                              # noqa: BLE001
            self.failed.emit(str(e))
        finally:
            self._close_files()
            self.audio.stop()
            if self.sdr:
                try:
                    self.sdr.close()
                except Exception:
                    pass

    def _apply_hw(self):
        c, s = self.cfg, self.sdr
        c["sr"] = s.set_sample_rate(c["sr"])
        s.set_ppm(c["ppm"])
        s.set_gain(c["gain"])
        s.set_agc(c["agc"])
        s.set_bias_tee(c["bias"])
        if not c["sweep"] and not s.set_center_freq(c["center"]):
            self.notice.emit("Bu frekansa ayarlanamadı.")
        s.reset_buffer()
        self.demod = None
        self.sweep_row = None

    def _drain(self):
        c, s = self.cfg, self.sdr
        while True:
            try:
                name, v = self.cmdq.get_nowait()
            except queue.Empty:
                return
            if name == "center":
                c["center"] = v
                if not c["sweep"] and not s.set_center_freq(v):
                    self.notice.emit("Bu frekansa ayarlanamadı.")
                if not s.streaming:               # akış sürerken donanım tamponunu sıfırlamak USB'yi tıkayabilir
                    s.reset_buffer()
                self._flush()                     # eski frekanstan kalma, kuyrukta bekleyen bloklar atılsın
            elif name == "sr":
                s.stop_stream()
                c["sr"] = s.set_sample_rate(v)
                self.demod = None
                self.sweep_row = None
                s.reset_buffer()
            elif name == "gain":
                c["gain"] = v
                s.set_gain(v)
            elif name == "ppm":
                c["ppm"] = v
                s.set_ppm(v)
            elif name == "agc":
                c["agc"] = v
                s.set_agc(v)
            elif name == "bias":
                c["bias"] = v
                s.set_bias_tee(v)
            elif name == "nfft":
                c["nfft"] = v
                self.sweep_row = None
            elif name == "fps":
                c["fps"] = v
            elif name == "dc":
                c["dc_hide"] = v
            elif name == "range":                           # None -> canlı, (a,b) -> süpürme
                c["sweep"] = v
                if v is None:
                    s.set_center_freq(c["center"])
                    if not s.streaming:
                        s.reset_buffer()
                    self._flush()
                self.demod = None
            elif name == "decoder":
                self._dec_sel = v
                if v == "AUTO":
                    self.dec = AutoDecoder(self.dcfg.get("mode", ""))
                else:
                    self.dec = DECODERS[v][0]() if v in DECODERS else None
            elif name == "tv":
                self.tvcfg = v
                self.tvdec = None
            elif name == "demod":
                was = self.dcfg["enabled"]
                mode_changed = v.get("mode") != self.dcfg.get("mode")
                self.dcfg = v
                if self._dec_sel == "AUTO" and mode_changed:
                    self.dec = AutoDecoder(v.get("mode", ""))
                want = v["enabled"] and v.get("play", True)
                if want and not self.audio.alive():
                    self._start_audio()
                elif not want and self.audio.proc:
                    self.audio.stop()
            elif name == "rec_wav":
                self._rec_wav(v)
            elif name == "rec_iq":
                self._rec_iq(v)

    # ---------------------------------------------------------------- #
    def _flush(self):
        while True:
            try:
                self.blockq.get_nowait()
            except queue.Empty:
                return

    def _start_audio(self):
        if not self.audio.start():
            self.notice.emit("Ses oynatıcı bulunamadı (paplay/aplay kurun).")

    def _rec_wav(self, path):
        if self.wav:
            self.wav.close()
            self.wav = None
        if path:
            w = wave.open(path, "wb")
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(AUDIO_RATE)
            self.wav = w

    def _rec_iq(self, path):
        if self.iqf:
            self.iqf.close()
            self.iqf = None
        if path:
            self.iqf = open(path, "wb")

    def _close_files(self):
        self._rec_wav(None)
        self._rec_iq(None)

    # ---------------------------------------------------------------- #
    def _live(self):
        c = self.cfg
        sr = c["sr"]
        try:
            raw = self.blockq.get(timeout=1.0)
        except queue.Empty:
            self.notice.emit("USB'den veri gelmiyor…")
            return
        t_start = time.time()
        if self.iqf:
            self.iqf.write(raw.tobytes())
        iq = raw_to_iq(raw)

        if self.tvcfg["enabled"]:
            if self.tvdec is None:
                self.tvdec = TvDecoder(sr, self.tvcfg["invert"])
            fields = self.tvdec.process(iq)
            if fields:
                self.tvField.emit(fields[-1], self.tvdec.line_q, self.tvdec.locked)

        d = self.dcfg
        if d["enabled"]:
            off = d["vfo"] - c["center"]
            if abs(off) < sr * 0.47:
                if self.demod is None:
                    self.demod = Demodulator(sr)
                self.demod.configure(d["mode"], d["bw"])
                if d.get("auto_squelch"):
                    sq = (self.noise_floor if self.noise_floor is not None else -119.0) + 8.0
                else:
                    sq = d["squelch"]
                audio, lvl, gate = self.demod.process(iq, off, sq, 1.0)
                # gürültü tabanını izle: ani düşüşlere hemen uy (sinyal bitince asılı kalmasın),
                # yükselişlere biraz daha yavaş (kısa bir tepe tabanı tek seferde şişirmesin)
                if self.noise_floor is None or lvl < self.noise_floor:
                    self.noise_floor = lvl
                else:
                    self.noise_floor += (lvl - self.noise_floor) * 0.01
                if len(audio) and self.dec is not None:
                    try:
                        txt = self.dec.feed(audio)
                    except Exception as ex:                      # çözücü hatası akışı durdurmasın
                        txt = ""
                        self.dec = None
                        self.notice.emit(f"Çözücü hatası: {ex}")
                    if txt:
                        self.decoded.emit(txt)
                if len(audio):
                    pcm = (np.clip(audio * d["volume"], -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                    if d.get("play", True):
                        if not self.audio.alive():            # paplay öldüyse (ör. retune sırasında) kendini onar
                            self._start_audio()
                        self.audio.push(pcm)
                    if self.wav:
                        self.wav.writeframes(pcm)
                self.level.emit(lvl, gate)
            else:
                self.level.emit(-120.0, False)

        now = time.time()
        if now - self.last_emit >= 1.0 / c["fps"]:
            self.last_emit = now
            N = c["nfft"]
            spec = power_spectrum(iq, N)
            if c.get("dc_hide", True):
                h = N // 2
                spec[h - 1:h + 2] = 0.5 * (spec[h - 2] + spec[h + 2])
            self.rowReady.emit(spec, c["center"] - sr / 2.0, c["center"] + sr / 2.0)

        # işlem yükü: blok süresine oranla (1.0 = gerçek zamanda yetişemiyor)
        dur = len(raw) / 2.0 / sr
        self.load = 0.9 * self.load + 0.1 * ((time.time() - t_start) / dur)
        if time.time() - self.t_stat > 1.0:
            self.t_stat = time.time()
            self.stats.emit(self.load, self.sdr.dropped, self.blockq.qsize())

    # ---------------------------------------------------------------- #
    def _sweep(self):
        c = self.cfg
        start, stop = c["sweep"]
        sr = c["sr"]
        N = int(min(c["nfft"], 4096))
        binw = sr / N
        nb = int(0.78 * N) // 2 * 2
        hop = nb * binw
        nhops = max(1, int(math.ceil((stop - start) / hop)))
        M = max(1, int(round((stop - start) / binw)))
        key = (start, stop, sr, N)
        if self.sweep_key != key or self.sweep_row is None:
            self.sweep_row = np.full(M, SWEEP_FLOOR, np.float32)
            self.sweep_key = key
        row = self.sweep_row
        last_part = time.time()
        for i in range(nhops):
            self._drain()
            if self._stop or not c["sweep"] or (start, stop) != tuple(c["sweep"]) or c["sr"] != sr:
                return
            fc = start + hop * (i + 0.5)
            ok = self.sdr.set_center_freq(min(max(fc, FREQ_MIN_HZ), FREQ_MAX_HZ))
            if ok:
                self.sdr.read_raw(8192)                      # tuner oturana kadar at
                iq = raw_to_iq(self.sdr.read_raw(max(16384, 8 * N)))
                spec = power_spectrum(iq, N, max_frames=8)
                h = N // 2
                spec[h - 1:h + 2] = 0.5 * (spec[h - 2] + spec[h + 2])      # DC çıkıntısı
                seg = spec[h - nb // 2: h - nb // 2 + nb]
            else:
                seg = np.full(nb, SWEEP_FLOOR, np.float32)
            a = i * nb
            b = min(a + nb, M)
            if a < M:
                row[a:b] = seg[: b - a]
            if time.time() - last_part > 0.3:
                last_part = time.time()
                self.partial.emit(row.copy(), start, start + M * binw, (i + 1) / nhops)
        self.rowReady.emit(row.copy(), start, start + M * binw)


# --------------------------------------------------------------------------- #
#  Yardımcılar
# --------------------------------------------------------------------------- #
def reduce_cols(a: np.ndarray, maxn: int) -> np.ndarray:
    if len(a) <= maxn:
        return a
    k = int(math.ceil(len(a) / maxn))
    m = len(a) // k * k
    return a[:m].reshape(-1, k).max(axis=1)


def classic_cmap() -> pg.ColorMap:
    pos = [0.0, 0.15, 0.35, 0.55, 0.75, 0.9, 1.0]
    col = [(0, 0, 0), (10, 10, 90), (20, 90, 200), (0, 200, 200), (240, 220, 40), (240, 80, 20), (255, 255, 255)]
    return pg.ColorMap(pos, col)


def get_cmaps() -> dict:
    out = {"Klasik SDR": classic_cmap()}
    for name in ("viridis", "inferno", "plasma", "magma"):
        try:
            out[name.capitalize()] = pg.colormap.get(name)
        except Exception:
            pass
    out["Gri"] = pg.ColorMap([0, 1], [(0, 0, 0), (255, 255, 255)])
    return out


class NumItem(QtWidgets.QTableWidgetItem):
    """Metin gösterir, sayıya göre sıralar."""

    def __init__(self, value: float, text: str):
        super().__init__(text)
        self.setData(QtCore.Qt.UserRole, float(value))
        self.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

    def __lt__(self, other):
        return self.data(QtCore.Qt.UserRole) < other.data(QtCore.Qt.UserRole)


def dspin(lo, hi, val, dec, step, suffix="", wheel=True) -> QtWidgets.QDoubleSpinBox:
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    s.setValue(val)
    s.setKeyboardTracking(False)
    s.setAccelerated(True)
    s.setFocusPolicy(QtCore.Qt.StrongFocus)
    return s


class _NoScrollWheel(QtCore.QObject):
    """Odakta değilken fare tekerleği olayını yutar: sağ panel kaydırılırken
    altındaki combobox/slider/spinbox'ların değerini kazara değiştirmesin."""

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Wheel and not obj.hasFocus():
            return True
        return False


# --------------------------------------------------------------------------- #
#  Ana pencere
# --------------------------------------------------------------------------- #
class TvWindow(QtWidgets.QDialog):
    """Analog PAL TV görüntüsü (siyah-beyaz). Kanal listesi taramadan gelir."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Analog TV (PAL B/G, siyah-beyaz)")
        self.resize(700, 720)
        self.last_paint = 0.0
        lay = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.cb = QtWidgets.QComboBox()
        self.cb.setMinimumWidth(300)
        for ch in range(21, 49):
            self.cb.addItem(f"K{ch}  {306 + 8 * ch + 1.25:.2f} MHz", (306 + 8 * ch + 1.25, "?"))
        self.btn_scan = QtWidgets.QPushButton("Kanalları tara")
        self.btn_scan.setToolTip("470-694 MHz'i süpürür (~10 sn) ve analog/dijital kanalları işaretler")
        self.btn_scan.clicked.connect(main.tv_scan)
        self.btn_go = QtWidgets.QPushButton("Aç")
        self.btn_go.setCheckable(True)
        self.btn_go.clicked.connect(self._toggle)
        top.addWidget(self.cb, 1)
        top.addWidget(self.btn_scan)
        top.addWidget(self.btn_go)
        lay.addLayout(top)

        row = QtWidgets.QHBoxLayout()
        self.chk_inv = QtWidgets.QCheckBox("Ters çevir (pozitif modülasyon)")
        self.chk_inv.toggled.connect(self._invert)
        btn_snd = QtWidgets.QPushButton("TV sesini dinle (+5.5 MHz)")
        btn_snd.setToolTip("Ses taşıyıcısına geçer; görüntü bu sırada durur (ses bandın dışında kalır)")
        btn_snd.clicked.connect(self._sound)
        btn_shot = QtWidgets.QPushButton("📷 Kareyi kaydet")
        btn_shot.clicked.connect(self._shot)
        row.addWidget(self.chk_inv)
        row.addStretch(1)
        row.addWidget(btn_snd)
        row.addWidget(btn_shot)
        lay.addLayout(row)

        self.img = QtWidgets.QLabel("Kanal seçip Aç'a basın")
        self.img.setAlignment(QtCore.Qt.AlignCenter)
        self.img.setMinimumSize(640, 480)
        self.img.setStyleSheet("background:#000;color:#777")
        lay.addWidget(self.img, 1)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.pix = None
        self.frame = None          # iki alanı (field) dokuyarak (weave) tam çerçeve oluşturur
        self.parity = 0
        note = QtWidgets.QLabel(
            "<span style='color:#888'>RTL-SDR ~2.4-2.88 MHz alır, PAL videosu ~5 MHz'dir: yalnızca videonun düşük "
            "frekanslı kısmı alınır (bulanık, renksiz görüntü). Dijital (DVB-T/T2) kanallar izlenemez.</span>")
        note.setWordWrap(True)
        lay.addWidget(note)

    def set_channels(self, res):
        self.cb.clear()
        order = {"analog": 0, "dijital": 1, "boş": 2}
        for r in sorted(res, key=lambda r: (order[r["kind"]], -r["snr"])):
            if r["kind"] == "analog":
                txt = f"K{r['ch']}  {r['vision']:.2f} MHz  ● ANALOG  (taşıyıcı {r['snr']:.0f} dB)"
            elif r["kind"] == "dijital":
                txt = f"K{r['ch']}  {r['lo']:.0f}-{r['lo'] + 8:.0f} MHz  ◌ dijital blok (izlenemez)"
            else:
                txt = f"K{r['ch']}  {r['vision']:.2f} MHz  boş"
            self.cb.addItem(txt, (r["vision"], r["kind"]))
        self.info.setText(f"Tarama bitti: {sum(1 for r in res if r['kind'] == 'analog')} analog, "
                          f"{sum(1 for r in res if r['kind'] == 'dijital')} dijital blok bulundu.")
        self.btn_scan.setEnabled(True)

    def _toggle(self, on):
        if on:
            vis, kind = self.cb.currentData()
            if kind == "dijital":
                self.info.setText("Bu kanal dijital: RTL-SDR ile izlenemez. Bir ANALOG kanal seçin.")
                self.btn_go.setChecked(False)
                return
            self.frame = None                  # kanal değişti: eski alanlarla karışmasın
            self.main.tv_start(vis, self.chk_inv.isChecked())
            self.btn_go.setText("■ Kapat")
        else:
            self.main.tv_stop()
            self.btn_go.setText("Aç")

    def _invert(self, on):
        if self.btn_go.isChecked():
            self.main.tv_state["invert"] = bool(on)
            self.main._post("tv", dict(self.main.tv_state))

    def _sound(self):
        vis, kind = self.cb.currentData()
        self.btn_go.setChecked(False)
        self.btn_go.setText("Aç")
        self.main.tv_audio(vis + 5.5)

    def _shot(self):
        if self.pix is None:
            return
        REC_DIR.mkdir(exist_ok=True)
        p = REC_DIR / f"tv_{datetime.now():%Y%m%d_%H%M%S}.png"
        self.pix.save(str(p))
        self.info.setText("Kaydedildi: " + str(p))

    def on_field(self, img, q, locked):
        h, w = img.shape
        if self.frame is None or self.frame.shape != (2 * h, w):
            self.frame = np.zeros((2 * h, w), np.uint8)
            self.parity = 0
        self.frame[self.parity::2] = img               # iki ardışık alanı dokuyarak (weave) dikey çözünürlüğü ikiye katla
        self.parity ^= 1
        now = time.time()
        if now - self.last_paint < 0.08:
            return
        self.last_paint = now
        fh, fw = self.frame.shape
        qi = QtGui.QImage(np.ascontiguousarray(self.frame).data, fw, fh, fw, QtGui.QImage.Format_Grayscale8).copy()
        self.pix = QtGui.QPixmap.fromImage(qi).scaled(640, 480, QtCore.Qt.IgnoreAspectRatio,
                                                      QtCore.Qt.SmoothTransformation)
        self.img.setPixmap(self.pix)
        self.info.setText(f"Senkron: {'✔ kilitli' if locked else '✖ kayıp'} · satır eşleşmesi %{q * 100:.0f}")


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SDR Studio - RTL-SDR Blog V4")
        self.resize(1500, 900)
        self.worker: Optional[SdrWorker] = None
        self.gains = list(DEFAULT_GAINS)
        self.cmaps = get_cmaps()
        self.xs = np.zeros(0)
        self.avg: Optional[np.ndarray] = None
        self.peak: Optional[np.ndarray] = None
        self.wf: Optional[np.ndarray] = None
        self.wf_key = None
        self.lo, self.hi = -100.0, -20.0
        self.last_auto = 0.0
        self.sweep_mode = False
        self.rec_wav_path = self.rec_iq_path = None
        self._busy = False
        self.last_raw = None
        self.tv_state = dict(enabled=False, invert=False)
        self.tv_scan_pending = False
        self.tvwin = None
        self.sigs = []
        self.hold_list = False
        self._internal = 0
        self._last_center = None
        self.last_detect = 0.0
        self.noise_hist = deque(maxlen=300)
        self.bookmarks: list = []
        self.fps_t = time.time()
        self.fps_n = 0
        self.fps_v = 0.0

        self._build()
        self._load_settings()
        self._range_changed("center")
        self._update_antenna()

    # ------------------------------------------------------------------ #
    #  Arayüz kurulumu
    # ------------------------------------------------------------------ #
    def _build(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)

        left = QtWidgets.QVBoxLayout()
        root.addLayout(left, 1)

        # ---- üst çubuk
        top = QtWidgets.QHBoxLayout()
        left.addLayout(top)
        self.btn_run = QtWidgets.QPushButton("Başlat")
        self.btn_run.setCheckable(True)
        self.btn_run.setMinimumHeight(34)
        self.btn_run.setStyleSheet("QPushButton{font-weight:bold;padding:0 14px}"
                                   "QPushButton:checked{background:#b71c1c;color:white}")
        self.btn_run.clicked.connect(self._toggle_run)
        top.addWidget(self.btn_run)

        self.sp_center = dspin(0.5, 1766, 100.0, 6, 0.1, " MHz")
        self.sp_span = dspin(0.01, 1766, 2.4, 3, 0.5, " MHz")
        self.sp_start = dspin(0.5, 1766, 98.8, 6, 0.1, " MHz")
        self.sp_stop = dspin(0.5, 1766, 101.2, 6, 0.1, " MHz")
        for lab, w in (("Merkez", self.sp_center), ("Aralık", self.sp_span),
                       ("Başlangıç", self.sp_start), ("Bitiş", self.sp_stop)):
            top.addWidget(QtWidgets.QLabel(lab))
            top.addWidget(w)
            w.setMinimumWidth(70)
            w.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.sp_center.valueChanged.connect(lambda: self._range_changed("center"))
        self.sp_span.valueChanged.connect(lambda: self._range_changed("span"))
        self.sp_start.valueChanged.connect(lambda: self._range_changed("edges"))
        self.sp_stop.valueChanged.connect(lambda: self._range_changed("edges"))

        self.cb_band = QtWidgets.QComboBox()
        self.cb_band.addItem("Hızlı bant…")
        for lo, hi, name, mode, pol in BANDS:
            if hi - lo > 0.0 or True:
                self.cb_band.addItem(f"{name}  [{lo:g}-{hi:g}]", (lo, hi, mode))
        for cb in (self.cb_band,):
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(10)
        self.cb_band.activated.connect(self._pick_band)
        top.addWidget(self.cb_band)
        self.cb_tv = QtWidgets.QComboBox()
        self.cb_tv.addItem("UHF TV kanalı…")
        for ch in range(21, 49):
            self.cb_tv.addItem(f"K{ch}  {306 + 8 * ch} MHz", 306 + 8 * ch)
        self.cb_tv.setToolTip("8 MHz'lik dijital TV bloğunu spektrumda görmek için (izlemek için değil)")
        self.cb_tv.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_tv.setMinimumContentsLength(8)
        self.cb_tv.activated.connect(self._pick_tv)
        top.addWidget(self.cb_tv)
        self.lbl_mode = QtWidgets.QLabel("")
        self.lbl_mode.setStyleSheet("color:#ffb74d")

        row2, self.sig_box = self._signal_widgets()
        left.addWidget(row2)

        # ---- grafikler
        self.glw = pg.GraphicsLayoutWidget()
        left.addWidget(self.glw, 1)
        left.addWidget(self.sig_box)
        self.p_spec = self.glw.addPlot(row=0, col=0)
        self.p_wf = self.glw.addPlot(row=1, col=0)
        self.glw.ci.layout.setRowStretchFactor(0, 4)
        self.glw.ci.layout.setRowStretchFactor(1, 6)
        for p in (self.p_spec, self.p_wf):
            p.setMouseEnabled(x=True, y=False)
            p.getAxis("left").setWidth(58)
            p.showGrid(x=True, y=True, alpha=0.18)
        self.p_spec.setLabel("left", "dBFS")
        self.p_wf.setLabel("bottom", "Frekans (MHz)")
        self.p_wf.getAxis("left").setStyle(showValues=False)
        self.p_wf.setLabel("left", "zaman ↓")
        self.p_wf.getViewBox().invertY(True)
        self.p_wf.setXLink(self.p_spec)
        self.p_spec.getAxis("bottom").setStyle(showValues=True)
        self.p_spec.setYRange(self.lo, self.hi, padding=0)
        self.p_spec.setLimits(yMin=-160, yMax=20)
        self.p_wf.setLimits(yMin=0, yMax=WF_ROWS)
        self.p_wf.setYRange(0, WF_ROWS, padding=0)

        self.c_peak = self.p_spec.plot(pen=pg.mkPen("#ef5350", width=1), name="tepe")
        self.c_peak.setVisible(False)
        self.c_avg = self.p_spec.plot(pen=pg.mkPen("#ffeb3b", width=1))
        for c in (self.c_avg, self.c_peak):
            c.setClipToView(True)
        self.floor_line = pg.InfiniteLine(angle=0, pen=pg.mkPen("#4fc3f7", style=QtCore.Qt.DashLine, width=1),
                                          label="gürültü tabanı {value:.1f} dB",
                                          labelOpts={"position": 0.08, "color": "#4fc3f7"})
        self.p_spec.addItem(self.floor_line)

        self.floor_curve = self.p_spec.plot(pen=pg.mkPen("#4fc3f7", width=1, style=QtCore.Qt.DotLine))
        self.sig_marks = pg.ScatterPlotItem(symbol="t1", size=9, pen=pg.mkPen(None), brush=pg.mkBrush("#69f0ae"))
        self.p_spec.addItem(self.sig_marks)
        self.img = pg.ImageItem()
        self.p_wf.addItem(self.img)
        self.vfo_region = pg.LinearRegionItem(values=(0, 0), movable=False,
                                              brush=pg.mkBrush(255, 255, 255, 40), pen=pg.mkPen(None))
        self.vfo_line1 = pg.InfiniteLine(angle=90, pen=pg.mkPen("#ff5252", width=1.5))
        self.vfo_line2 = pg.InfiniteLine(angle=90, pen=pg.mkPen("#ff5252", width=1.5))
        self.p_spec.addItem(self.vfo_region)
        self.p_spec.addItem(self.vfo_line1)
        self.p_wf.addItem(self.vfo_line2)
        self.glw.scene().sigMouseClicked.connect(self._mouse_click)
        self.glw.scene().sigMouseMoved.connect(self._mouse_move)

        self.status = QtWidgets.QLabel("Hazır. Başlat'a basın.")
        self.lbl_cursor = QtWidgets.QLabel("")
        self.lbl_stats = QtWidgets.QLabel("")
        self.status.setMinimumWidth(1)
        self.status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        sb = self.statusBar()
        sb.addWidget(self.status, 1)
        sb.addPermanentWidget(self.lbl_mode)
        self.lbl_load = QtWidgets.QLabel("")
        sb.addPermanentWidget(self.lbl_load)
        sb.addPermanentWidget(self.lbl_stats)
        sb.addPermanentWidget(self.lbl_cursor)

        # ---- sağ panel
        panel = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(panel)
        pl.setContentsMargins(2, 2, 2, 2)
        pl.addWidget(self._grp_hw())
        pl.addWidget(self._grp_view())
        pl.addWidget(self._grp_demod())
        pl.addWidget(self._grp_bookmarks())
        pl.addWidget(self._grp_decoder())
        pl.addWidget(self._grp_antenna())
        pl.addStretch(1)
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(panel)
        sc.setFixedWidth(350)
        sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        root.addWidget(sc)

        self._nowheel = _NoScrollWheel(self)
        for w in panel.findChildren((QtWidgets.QComboBox, QtWidgets.QSlider, QtWidgets.QAbstractSpinBox)):
            w.setFocusPolicy(QtCore.Qt.StrongFocus)
            w.installEventFilter(self._nowheel)

        self._apply_cmap()
        self._set_vfo(self.sp_vfo.value())

    def _grp_hw(self):
        g = QtWidgets.QGroupBox("Donanım")
        f = QtWidgets.QFormLayout(g)
        self.cb_sr = QtWidgets.QComboBox()
        for sr in SAMPLE_RATES:
            self.cb_sr.addItem(f"{sr / 1e6:.2f} Msps", sr)
        self.cb_sr.setCurrentIndex(SAMPLE_RATES.index(2_400_000))
        self.cb_sr.currentIndexChanged.connect(self._sr_changed)
        f.addRow("Örnekleme hızı", self.cb_sr)

        self.chk_auto = QtWidgets.QCheckBox("Otomatik kazanç (tuner AGC)")
        self.chk_auto.toggled.connect(self._gain_changed)
        f.addRow(self.chk_auto)
        self.sl_gain = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sl_gain.setRange(0, len(self.gains) - 1)
        self.sl_gain.setValue(self.gains.index(38.6))
        self.sl_gain.valueChanged.connect(self._gain_changed)
        self.lbl_gain = QtWidgets.QLabel()
        f.addRow(self.lbl_gain, self.sl_gain)

        self.chk_agc = QtWidgets.QCheckBox("RTL dijital AGC")
        self.chk_agc.toggled.connect(lambda v: self._post("agc", bool(v)))
        self.chk_bias = QtWidgets.QCheckBox("Bias-T (5 V anten beslemesi)")
        self.chk_bias.setToolTip("YALNIZCA anten/LNA besleme istiyorsa açın. DC kısa devreli antene (ör. dipol) zarar verebilir.")
        self.chk_bias.toggled.connect(self._bias_toggled)
        f.addRow(self.chk_agc)
        f.addRow(self.chk_bias)
        self.sp_ppm = QtWidgets.QSpinBox()
        self.sp_ppm.setRange(-200, 200)
        self.sp_ppm.setSuffix(" ppm")
        self.sp_ppm.setKeyboardTracking(False)
        self.sp_ppm.valueChanged.connect(lambda v: self._post("ppm", int(v)))
        f.addRow("Frekans düzeltme", self.sp_ppm)
        self._gain_changed()
        return g

    def _grp_view(self):
        g = QtWidgets.QGroupBox("Görüntü")
        f = QtWidgets.QFormLayout(g)
        self.cb_fft = QtWidgets.QComboBox()
        for n in (512, 1024, 2048, 4096, 8192, 16384, 32768):
            self.cb_fft.addItem(str(n), n)
        self.cb_fft.setCurrentIndex(2)
        self.cb_fft.currentIndexChanged.connect(self._fft_changed)
        self.cb_fft.setToolTip("Büyük FFT = ince çözünürlük (Hz/bin düşer), daha yavaş. Süpürmede en çok 4096 kullanılır.")
        f.addRow("FFT boyutu", self.cb_fft)
        self.cb_fps = QtWidgets.QComboBox()
        for n in (5, 10, 15, 20, 30):
            self.cb_fps.addItem(f"{n} /sn", n)
        self.cb_fps.setCurrentIndex(2)
        self.cb_fps.currentIndexChanged.connect(lambda: self._post("fps", self.cb_fps.currentData()))
        f.addRow("Güncelleme hızı", self.cb_fps)
        self.sl_smooth = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sl_smooth.setRange(0, 95)
        self.sl_smooth.setValue(60)
        f.addRow("Yumuşatma", self.sl_smooth)
        self.cb_cmap = QtWidgets.QComboBox()
        self.cb_cmap.addItems(list(self.cmaps))
        self.cb_cmap.currentIndexChanged.connect(self._apply_cmap)
        f.addRow("Renk haritası", self.cb_cmap)

        self.chk_autolvl = QtWidgets.QCheckBox("Oto seviye")
        self.chk_autolvl.setChecked(True)
        self.sp_min = dspin(-160, 10, -100, 0, 5, " dB")
        self.sp_max = dspin(-160, 20, -20, 0, 5, " dB")
        self.sp_min.valueChanged.connect(self._manual_levels)
        self.sp_max.valueChanged.connect(self._manual_levels)
        f.addRow(self.chk_autolvl)
        f.addRow("Min / Maks", self._hbox(self.sp_min, self.sp_max))

        self.chk_peak = QtWidgets.QCheckBox("Tepe tut (max hold)")
        self.chk_peak.toggled.connect(self._peak_toggled)
        btn_reset = QtWidgets.QPushButton("Sıfırla")
        btn_reset.clicked.connect(lambda: setattr(self, "peak", None))
        f.addRow(self._hbox(self.chk_peak, btn_reset))
        self.chk_dc = QtWidgets.QCheckBox("Merkez DC çıkıntısını gizle")
        self.chk_dc.setChecked(True)
        self.chk_dc.toggled.connect(lambda v: self._post("dc", bool(v)))
        f.addRow(self.chk_dc)
        btn_shot = QtWidgets.QPushButton("Ekran görüntüsü kaydet")
        btn_shot.clicked.connect(self._screenshot)
        f.addRow(btn_shot)
        return g

    def _grp_demod(self):
        g = QtWidgets.QGroupBox("Demodülatör / Dinle")
        f = QtWidgets.QFormLayout(g)
        self.chk_listen = QtWidgets.QCheckBox("Dinle")
        self.chk_listen.setStyleSheet("font-weight:bold")
        self.chk_listen.toggled.connect(self._listen_toggled)
        f.addRow(self.chk_listen)
        self.chk_play = QtWidgets.QCheckBox("Hoparlöre çal (kapalıysa yalnızca demodüle/çöz)")
        self.chk_play.setChecked(True)
        self.chk_play.toggled.connect(self._demod_changed)
        f.addRow(self.chk_play)

        self.cb_mode = QtWidgets.QComboBox()
        self.cb_mode.addItems(MODES)
        self.cb_mode.currentTextChanged.connect(self._mode_changed)
        f.addRow("Mod", self.cb_mode)
        self.lbl_modeinfo = QtWidgets.QLabel()
        self.lbl_modeinfo.setWordWrap(True)
        self.lbl_modeinfo.setStyleSheet("color:#9e9e9e")
        f.addRow(self.lbl_modeinfo)

        self.sp_vfo = dspin(0.5, 1766, 100.0, 6, 0.1, " MHz")
        self.sp_vfo.valueChanged.connect(lambda v: self._set_vfo(v))
        self.sp_vfo.setStyleSheet(
            "font-family:'DejaVu Sans Mono','Consolas',monospace; font-size:18px; "
            "font-weight:bold; color:#8be9fd; background:#060810; "
            "border:1px solid #2f3645; padding:3px 5px;")
        glow = QtWidgets.QGraphicsDropShadowEffect(self.sp_vfo)
        glow.setColor(QtGui.QColor("#4fc3f7"))
        glow.setBlurRadius(14)
        glow.setOffset(0, 0)
        self.sp_vfo.setGraphicsEffect(glow)
        f.addRow("VFO frekansı", self.sp_vfo)
        self.cb_step = QtWidgets.QComboBox()
        for k in (0.1, 0.5, 1, 5, 6.25, 9, 10, 12.5, 25, 50, 100, 200):
            self.cb_step.addItem(f"{k:g} kHz", k)
        self.cb_step.currentIndexChanged.connect(self._step_changed)
        f.addRow("Adım", self.cb_step)

        self.sp_bw = dspin(100, 250_000, 200_000, 0, 500, " Hz")
        self.sp_bw.valueChanged.connect(self._demod_changed)
        f.addRow("Bant genişliği", self.sp_bw)
        self.sl_sq = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sl_sq.setRange(-120, -20)
        self.sl_sq.setValue(-120)
        self.sl_sq.valueChanged.connect(self._demod_changed)
        self.lbl_sq = QtWidgets.QLabel()
        f.addRow(self.lbl_sq, self.sl_sq)
        self.chk_autosq = QtWidgets.QCheckBox("Otomatik squelch (gürültü tabanını izler, sinyal yokken sessiz)")
        self.chk_autosq.toggled.connect(self._autosq_toggled)
        f.addRow(self.chk_autosq)
        self.sl_vol = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sl_vol.setRange(0, 100)
        self.sl_vol.setValue(60)
        self.sl_vol.valueChanged.connect(self._demod_changed)
        f.addRow("Ses", self.sl_vol)

        self.meter = QtWidgets.QProgressBar()
        self.meter.setRange(-100, -10)
        self.meter.setValue(-100)
        self.meter.setFormat("%v dBFS")
        self.lbl_gate = QtWidgets.QLabel("SQ: -")
        f.addRow(self.lbl_gate, self.meter)

        self.btn_rec_wav = QtWidgets.QPushButton("● Ses kaydı (WAV)")
        self.btn_rec_wav.setCheckable(True)
        self.btn_rec_wav.clicked.connect(self._toggle_rec_wav)
        self.btn_rec_iq = QtWidgets.QPushButton("● IQ kaydı (.cu8)")
        self.btn_rec_iq.setCheckable(True)
        self.btn_rec_iq.clicked.connect(self._toggle_rec_iq)
        self.btn_rec_iq.setToolTip("Ham IQ: örnekleme hızına göre ~1-5 MB/sn. SDR++/GQRX/inspectrum ile açılır.")
        f.addRow(self._hbox(self.btn_rec_wav, self.btn_rec_iq))
        self.btn_tocenter = QtWidgets.QPushButton("Merkezi VFO'ya taşı")
        self.btn_tocenter.clicked.connect(lambda: self.sp_center.setValue(self.sp_vfo.value()))
        f.addRow(self.btn_tocenter)
        self.btn_lockpeak = QtWidgets.QPushButton("En yakın tepeye kilitle")
        self.btn_lockpeak.setToolTip("VFO'nun ±5 kHz çevresindeki en güçlü sinyale ince ayar yapar "
                                     "(CW/dar bant sinyallerde manuel ayardan daha kolay)")
        self.btn_lockpeak.clicked.connect(self._lock_to_peak)
        f.addRow(self.btn_lockpeak)
        self._mode_changed("WFM")
        return g

    def _grp_bookmarks(self):
        g = QtWidgets.QGroupBox("Favoriler")
        v = QtWidgets.QVBoxLayout(g)
        self.lst_bm = QtWidgets.QListWidget()
        self.lst_bm.setMaximumHeight(120)
        self.lst_bm.itemDoubleClicked.connect(self._bookmark_tune)
        v.addWidget(self.lst_bm)
        h = QtWidgets.QHBoxLayout()
        btn_add = QtWidgets.QPushButton("+ Ekle (VFO'yu kaydet)")
        btn_add.clicked.connect(self._bookmark_add)
        btn_del = QtWidgets.QPushButton("Sil")
        btn_del.clicked.connect(self._bookmark_del)
        h.addWidget(btn_add)
        h.addWidget(btn_del)
        v.addLayout(h)
        self._bookmarks_refresh()
        return g

    def _bookmark_add(self):
        f = self.sp_vfo.value()
        mode = self.cb_mode.currentText()
        default = f"{f:.4f} MHz {mode}"
        name, ok = QtWidgets.QInputDialog.getText(self, "Favori ekle", "Ad:", text=default)
        if not ok or not name.strip():
            return
        self.bookmarks.append(dict(name=name.strip(), freq=f, mode=mode))
        self._bookmarks_refresh()

    def _bookmark_del(self):
        i = self.lst_bm.currentRow()
        if 0 <= i < len(self.bookmarks):
            del self.bookmarks[i]
            self._bookmarks_refresh()

    def _bookmark_tune(self, item):
        i = self.lst_bm.row(item)
        if 0 <= i < len(self.bookmarks):
            bm = self.bookmarks[i]
            self._tune_to(bm["freq"], bm.get("mode", ""))

    def _bookmarks_refresh(self):
        self.lst_bm.clear()
        for bm in self.bookmarks:
            self.lst_bm.addItem(f"{bm['name']}  —  {bm['freq']:.4f} MHz {bm.get('mode', '')}")

    def _grp_decoder(self):
        g = QtWidgets.QGroupBox("Çözücü (telsizci)")
        v = QtWidgets.QVBoxLayout(g)
        self.cb_dec = QtWidgets.QComboBox()
        self.cb_dec.addItem("Kapalı", "")
        self.cb_dec.addItem("Otomatik (moda göre dener)", "AUTO")
        for name in DECODERS:
            self.cb_dec.addItem(name, name)
        self.cb_dec.currentIndexChanged.connect(self._decoder_changed)
        v.addWidget(self.cb_dec)
        self.lbl_dec = QtWidgets.QLabel("Önce demodüle edilen sesi çözer: 'Dinle' açık olmalı. "
                                        "Hoparlör kapalıyken de çalışır.")
        self.lbl_dec.setWordWrap(True)
        self.lbl_dec.setStyleSheet("color:#9e9e9e")
        v.addWidget(self.lbl_dec)
        self.txt_dec = QtWidgets.QPlainTextEdit()
        self.txt_dec.setReadOnly(True)
        self.txt_dec.setMaximumBlockCount(2000)
        self.txt_dec.setMinimumHeight(150)
        self.txt_dec.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        v.addWidget(self.txt_dec)
        h = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Temizle")
        b1.clicked.connect(self.txt_dec.clear)
        b2 = QtWidgets.QPushButton("Kaydet")
        b2.clicked.connect(self._save_decoded)
        h.addWidget(b1)
        h.addWidget(b2)
        v.addLayout(h)
        return g

    def _decoder_changed(self, *_):
        name = self.cb_dec.currentData() or ""
        self._post("decoder", name)
        if name == "AUTO":
            self.lbl_dec.setText(
                "Mevcut modda anlamlı olan çözücüler aynı anda denenir (CW/RTTY USB-LSB'de, "
                "APRS/DTMF NFM'de). Mod değiştirince deneme listesi de değişir.")
            self.txt_dec.appendPlainText("— Otomatik çözücü —")
            if not self.chk_listen.isChecked():
                self.chk_listen.setChecked(True)
        elif name:
            _, mode, hint = DECODERS[name]
            self.lbl_dec.setText(hint)
            self.cb_mode.setCurrentText(mode)
            self.sp_bw.setValue({"CW": 400, "USB": 2700, "NFM": 12000}.get(mode, self.sp_bw.value()))
            self.txt_dec.appendPlainText(f"— {name} —")
            if not self.chk_listen.isChecked():
                self.chk_listen.setChecked(True)
        else:
            self.lbl_dec.setText("Önce demodüle edilen sesi çözer: 'Dinle' açık olmalı. Hoparlör kapalıyken de çalışır.")

    def _on_decoded(self, txt: str):
        c = self.txt_dec.textCursor()
        c.movePosition(QtGui.QTextCursor.End)
        c.insertText(txt)
        self.txt_dec.setTextCursor(c)
        self.txt_dec.ensureCursorVisible()

    def _save_decoded(self):
        REC_DIR.mkdir(exist_ok=True)
        p = REC_DIR / f"cozulen_{datetime.now():%Y%m%d_%H%M%S}.txt"
        p.write_text(self.txt_dec.toPlainText(), encoding="utf-8")
        self.status.setText("Kaydedildi: " + str(p))

    def _grp_antenna(self):
        g = QtWidgets.QGroupBox("Anten ayarı ipucu")
        v = QtWidgets.QVBoxLayout(g)
        self.cb_antref = QtWidgets.QComboBox()
        self.cb_antref.addItems(["Merkez frekansa göre", "VFO (dinlenen) frekansa göre"])
        self.cb_antref.currentIndexChanged.connect(self._update_antenna)
        v.addWidget(self.cb_antref)
        self.lbl_ant = QtWidgets.QLabel()
        self.lbl_ant.setWordWrap(True)
        self.lbl_ant.setTextFormat(QtCore.Qt.RichText)
        self.lbl_ant.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        v.addWidget(self.lbl_ant)
        return g

    @staticmethod
    def _hbox(*ws):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        for x in ws:
            h.addWidget(x)
        return w

    # ------------------------------------------------------------------ #
    #  Sinyal tespiti ("etrafta ne var")
    # ------------------------------------------------------------------ #
    def _signal_widgets(self):
        row = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        self.chk_detect = QtWidgets.QCheckBox("Sinyal tespiti")
        self.chk_detect.setToolTip("Spektrumdaki sinyalleri otomatik bulur, listeler ve işaretler")
        self.chk_detect.toggled.connect(self._detect_toggled)
        self.sp_snr = dspin(3, 40, 10, 0, 1, " dB")
        self.sp_snr.setToolTip("Gürültü tabanının en az bu kadar üstündeki tepeler sinyal sayılır")
        self.sp_snr.valueChanged.connect(lambda: self._unhold_and_detect())
        btn_all = QtWidgets.QPushButton("Tüm bandı tara (24–1766 MHz)")
        btn_all.setToolTip("Tüm VHF/UHF'yi süpürür; bir tur yaklaşık 1 dakika sürer")
        btn_all.clicked.connect(self._scan_all)
        btn_csv = QtWidgets.QPushButton("CSV kaydet")
        btn_csv.clicked.connect(self._save_csv)
        btn_tv = QtWidgets.QPushButton("TV")
        btn_tv.setToolTip("Analog TV izle (siyah-beyaz)")
        btn_tv.clicked.connect(self.tv_open)
        btn_upd = QtWidgets.QPushButton("Listeyi güncelle")
        btn_upd.setToolTip("Dondurulmuş listeyi bırakıp şu anki görüntüden yeniden bul")
        btn_upd.clicked.connect(self._unhold_and_detect)
        h.addWidget(self.chk_detect)
        h.addWidget(QtWidgets.QLabel("Min SNR"))
        h.addWidget(self.sp_snr)
        h.addWidget(btn_all)
        h.addWidget(btn_upd)
        h.addWidget(btn_csv)
        h.addWidget(btn_tv)
        h.addStretch(1)

        box = QtWidgets.QWidget()
        bl = QtWidgets.QHBoxLayout(box)
        bl.setContentsMargins(0, 0, 0, 0)
        self.tbl = QtWidgets.QTableWidget(0, 6)
        self.tbl.setHorizontalHeaderLabels(["MHz", "Seviye dB", "SNR dB", "BW kHz", "Bant / tür", "Mod"])
        self.tbl.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.tbl.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        for i, wd in enumerate((90, 80, 70, 70, 300)):
            self.tbl.setColumnWidth(i, wd)
        self.tbl.setSortingEnabled(True)
        self.tbl.setToolTip("Çift tıkla: o sinyale git ve dinle")
        self.tbl.cellDoubleClicked.connect(self._table_tune)
        bl.addWidget(self.tbl, 3)

        side = QtWidgets.QVBoxLayout()
        self.lbl_sum = QtWidgets.QLabel("")
        self.lbl_sum.setWordWrap(True)
        self.lbl_sum.setTextFormat(QtCore.Qt.RichText)
        side.addWidget(self.lbl_sum)
        self.noise_plot = pg.PlotWidget()
        self.noise_plot.setMinimumHeight(70)
        self.noise_plot.setLabel("left", "taban dB")
        self.noise_plot.showGrid(x=False, y=True, alpha=0.2)
        self.noise_plot.setMouseEnabled(False, False)
        self.noise_curve = self.noise_plot.plot(pen=pg.mkPen("#4fc3f7", width=1.5))
        side.addWidget(self.noise_plot, 1)
        sw = QtWidgets.QWidget()
        sw.setLayout(side)
        bl.addWidget(sw, 2)
        box.setFixedHeight(200)
        box.setVisible(False)
        return row, box

    def _detect_toggled(self, on: bool):
        self.sig_box.setVisible(on)
        if on:
            self.hold_list = False
            self._run_detect()
        else:
            self.sig_marks.setData([], [])
            self.floor_curve.setData([], [])

    def _unhold_and_detect(self, *_):
        self.hold_list = False
        self._run_detect()

    def _scan_all(self):
        self.chk_detect.setChecked(True)
        self.hold_list = False
        for w, v in ((self.sp_start, 24.0), (self.sp_stop, 1766.0)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self._range_changed("edges")
        if not self.worker:
            self.btn_run.click()

    def _run_detect(self):
        if not self.chk_detect.isChecked() or self.last_raw is None or self.hold_list:
            return
        row, f0, f1 = self.last_raw
        r = detect_signals(row, f0, f1, self.sp_snr.value())
        self.sigs = r["sigs"]
        self.noise_hist.append(r["floor_med"])
        self.noise_curve.setData(np.arange(len(self.noise_hist)), np.array(self.noise_hist))
        self.floor_curve.setData(r["fc_mhz"], r["fc_db"])
        self.sig_marks.setData([s["f"] / 1e6 for s in self.sigs], [s["db"] + 2 for s in self.sigs])

        self.tbl.setSortingEnabled(False)
        self.tbl.setRowCount(len(self.sigs))
        for i, sg in enumerate(self.sigs):
            self.tbl.setItem(i, 0, NumItem(sg["f"] / 1e6, f"{sg['f'] / 1e6:.4f}"))
            self.tbl.setItem(i, 1, NumItem(sg["db"], f"{sg['db']:.1f}"))
            self.tbl.setItem(i, 2, NumItem(sg["snr"], f"{sg['snr']:.1f}"))
            self.tbl.setItem(i, 3, NumItem(sg["bw"] / 1e3, f"{sg['bw'] / 1e3:.1f}"))
            self.tbl.setItem(i, 4, QtWidgets.QTableWidgetItem(sg["band"]))
            self.tbl.setItem(i, 5, QtWidgets.QTableWidgetItem(sg["mode"]))
        self.tbl.setSortingEnabled(True)
        self.tbl.sortItems(2, QtCore.Qt.DescendingOrder)

        # özet: bant bazında sayım
        cnt: dict = {}
        for sg in self.sigs:
            cnt[sg["band"]] = cnt.get(sg["band"], 0) + 1
        top = sorted(cnt.items(), key=lambda kv: -kv[1])[:4]
        txt = (f"<b>{r['total']} sinyal</b> · doluluk %{r['occupancy']:.1f} · "
               f"gürültü tabanı <b>{r['floor_med']:.1f} dB</b><br>"
               + ", ".join(f"{b if b != '-' else 'bilinmeyen'}: {c}" for b, c in top))
        if r["total"] > len(self.sigs):
            txt += f"<br><i>(en güçlü {len(self.sigs)} gösteriliyor)</i>"
        self.lbl_sum.setText(txt)

    def _table_tune(self, r: int, c: int):
        it = self.tbl.item(r, 0)
        if it is None:
            return
        f = round(it.data(QtCore.Qt.UserRole), 3)                  # 1 kHz'e yuvarla
        mode = self.tbl.item(r, 5).text()
        self._tune_to(f, mode)

    def _tune_to(self, f_mhz: float, mode: str = ""):
        self._internal += 1
        try:
            if mode in MODES:
                self.cb_mode.setCurrentText(mode)
            self.sp_vfo.setValue(f_mhz)
            self._set_vfo(f_mhz)
            sr_mhz = self.cb_sr.currentData() / 1e6
            if self.sweep_mode or abs(f_mhz - self.sp_center.value()) > sr_mhz * 0.45:
                self._go_live_at(f_mhz)
            if mode in MODES:
                self.chk_listen.setChecked(True)
        finally:
            self._internal -= 1
        self.hold_list = True                     # liste, süpürmeden gelen sonuçlarla kalsın
        self.status.setText(f"{f_mhz:.4f} MHz'e gidildi. Liste donduruldu ('Listeyi güncelle' ile yenilenir).")

    def _lock_to_peak(self, *_):
        if self.sweep_mode or self.last_raw is None:
            self.status.setText("Tepe kilidi yalnızca canlı modda, spektrum görüntülenirken çalışır.")
            return
        row, f0, f1 = self.last_raw
        n = len(row)
        if n < 2:
            return
        binw = (f1 - f0) / n
        vfo_hz = self.sp_vfo.value() * 1e6
        win_hz = 5000.0
        lo = int(np.clip((vfo_hz - win_hz - f0) / binw, 0, n))
        hi = int(np.clip((vfo_hz + win_hz - f0) / binw, 0, n))
        if hi - lo < 2:
            self.status.setText("VFO, görüntülenen aralığın dışında.")
            return
        seg = row[lo:hi]
        j = int(np.argmax(seg))
        local_floor = float(np.median(seg))
        if seg[j] - local_floor < 4.0:
            self.status.setText("Yakında belirgin bir tepe yok (zaten en iyi konumda olabilirsin).")
            return
        i = lo + j
        f_peak = (f0 + (i + 0.5) * binw) / 1e6
        f_vfo = f_peak
        if self.cb_mode.currentText() == "CW":
            # CW: taşıyıcı kendisi değil, 700 Hz altı dinlenir (ton olarak duyulsun diye)
            f_vfo -= CW_PITCH / 1e6
        self.sp_vfo.setValue(f_vfo)
        self._set_vfo(f_vfo)
        self.status.setText(f"Tepeye kilitlendi: taşıyıcı {f_peak:.4f} MHz  ({row[i]:.1f} dB)")

    # ------------------------------------------------------------------ #
    #  Analog TV
    # ------------------------------------------------------------------ #
    def tv_open(self, *_):
        if self.tvwin is None:
            self.tvwin = TvWindow(self)
        self.tvwin.show()
        self.tvwin.raise_()

    def _ensure_running(self):
        if not self.worker:
            self.btn_run.click()

    def tv_scan(self):
        self.tv_stop()
        self.tv_scan_pending = True
        if self.tvwin:
            self.tvwin.btn_scan.setEnabled(False)
            self.tvwin.btn_go.setChecked(False)
            self.tvwin.btn_go.setText("Aç")
            self.tvwin.info.setText("Taranıyor (470–694 MHz)…")
        self.chk_listen.setChecked(False)
        for w, v in ((self.sp_start, 470.0), (self.sp_stop, 694.0)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self._range_changed("edges")
        self._ensure_running()

    def tv_start(self, vision_mhz: float, invert: bool):
        self.chk_listen.setChecked(False)
        i = self.cb_sr.findData(2_400_000)
        if self.cb_sr.currentIndex() != i:
            self.cb_sr.setCurrentIndex(i)
        self.sp_span.blockSignals(True)
        self.sp_span.setValue(2.4)
        self.sp_span.blockSignals(False)
        self.sp_center.blockSignals(True)
        self.sp_center.setValue(vision_mhz + CARRIER_OFFSET_MHZ)
        self.sp_center.blockSignals(False)
        self._range_changed("center")
        self.tv_state = dict(enabled=True, invert=invert)
        self._ensure_running()
        self._post("tv", dict(self.tv_state))

    def tv_stop(self):
        self.tv_state = dict(enabled=False, invert=self.tv_state.get("invert", False))
        self._post("tv", dict(self.tv_state))

    def tv_audio(self, sound_mhz: float):
        self.tv_stop()
        self.cb_mode.setCurrentText("WFM")
        self.sp_bw.setValue(150_000)
        self._tune_to(sound_mhz, "WFM")
        self._ensure_running()
        self.status.setText(f"TV sesi: {sound_mhz:.3f} MHz (WFM)")

    def _on_tv_field(self, img, q, locked):
        if self.tvwin:
            self.tvwin.on_field(img, q, locked)

    def _save_csv(self):
        REC_DIR.mkdir(exist_ok=True)
        p = REC_DIR / f"sinyaller_{datetime.now():%Y%m%d_%H%M%S}.csv"
        lines = ["frekans_mhz,seviye_db,snr_db,genislik_khz,bant,mod"]
        for sg in self.sigs:
            lines.append(f"{sg['f'] / 1e6:.4f},{sg['db']:.1f},{sg['snr']:.1f},{sg['bw'] / 1e3:.1f},"
                         f"\"{sg['band']}\",{sg['mode']}")
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.status.setText(f"{len(self.sigs)} sinyal kaydedildi: {p}")

    # ------------------------------------------------------------------ #
    #  Çalıştır / durdur
    # ------------------------------------------------------------------ #
    def _toggle_run(self, on: bool):
        if on:
            self._start()
        else:
            self._stop_worker()

    def _hw_cfg(self) -> dict:
        a, b = self.sp_start.value() * 1e6, self.sp_stop.value() * 1e6
        sr = self.cb_sr.currentData()
        sweep = (a, b) if (b - a) > sr * 1.001 else None
        return dict(center=self.sp_center.value() * 1e6, sr=sr, gain=self._gain_value(), ppm=self.sp_ppm.value(),
                    agc=self.chk_agc.isChecked(), bias=self.chk_bias.isChecked(), nfft=self.cb_fft.currentData(),
                    fps=self.cb_fps.currentData(), sweep=sweep, dc_hide=self.chk_dc.isChecked())

    def _start(self):
        if self.worker:
            return
        self.worker = SdrWorker(self._hw_cfg(), self._demod_cfg())
        w = self.worker
        w.rowReady.connect(self._on_row)
        w.partial.connect(self._on_partial)
        w.info.connect(self._on_info)
        w.level.connect(self._on_level)
        w.stats.connect(self._on_stats)
        w.tvField.connect(self._on_tv_field)
        w.decoded.connect(self._on_decoded)
        dec_sel = self.cb_dec.currentData()
        if dec_sel:
            w._dec_sel = dec_sel
            w.dec = AutoDecoder(self._demod_cfg()["mode"]) if dec_sel == "AUTO" else DECODERS[dec_sel][0]()
        w.tvcfg = dict(self.tv_state)
        w.notice.connect(lambda m: self.status.setText(m))
        w.failed.connect(self._on_failed)
        w.finished.connect(self._on_finished)
        self.avg = self.peak = None
        self.wf = None
        self.btn_run.setText("■  Durdur")
        self.status.setText("Cihaz açılıyor…")
        w.start()

    def _stop_worker(self):
        w = self.worker
        if not w:
            return
        self.btn_rec_wav.setChecked(False)
        self.btn_rec_iq.setChecked(False)
        w.stop()
        w.wait(4000)

    def _on_finished(self):
        self.worker = None
        self.btn_run.setChecked(False)
        self.btn_run.setText("Başlat")
        self.btn_rec_wav.setChecked(False)
        self.btn_rec_iq.setChecked(False)
        if not self.status.text().startswith("HATA"):
            self.status.setText("Durduruldu.")

    def _on_failed(self, msg: str):
        self.status.setText("HATA: " + msg)
        QtWidgets.QMessageBox.warning(self, "RTL-SDR hatası", msg)

    def _on_info(self, inf: dict):
        if inf.get("gains"):
            self.gains = inf["gains"]
            self.sl_gain.blockSignals(True)
            self.sl_gain.setRange(0, len(self.gains) - 1)
            want = getattr(self, "_want_gain", 38.6)
            self.sl_gain.setValue(min(range(len(self.gains)), key=lambda i: abs(self.gains[i] - want)))
            self.sl_gain.blockSignals(False)
            self._gain_changed()
        self.status.setText(f"Çalışıyor: {inf['name']}")

    def _post(self, name, value=None):
        if self.worker:
            self.worker.post(name, value)

    # ------------------------------------------------------------------ #
    #  Frekans aralığı
    # ------------------------------------------------------------------ #
    def _range_changed(self, src: str):
        if not self._internal:
            self.hold_list = False
        c, s = self.sp_center.value(), self.sp_span.value()
        a, b = self.sp_start.value(), self.sp_stop.value()
        if src == "edges":
            if b - a < 0.01:
                b = a + 0.01
            c, s = (a + b) / 2, b - a
        else:
            a, b = c - s / 2, c + s / 2
            if a < 0.5:
                a, b = 0.5, 0.5 + s
            if b > 1766:
                a, b = 1766 - s, 1766
            c = (a + b) / 2
        if src == "center" and not self._internal and self._last_center is not None:
            # "Merkez"i elle değiştirmek, dinlenen frekansı (VFO) da aynı miktarda kaydırsın
            delta = c - self._last_center
            if abs(delta) > 1e-9:
                nv = min(max(self.sp_vfo.value() + delta, FREQ_MIN_HZ / 1e6), FREQ_MAX_HZ / 1e6)
                self.sp_vfo.blockSignals(True)
                self.sp_vfo.setValue(nv)
                self.sp_vfo.blockSignals(False)
        self._last_center = c
        for w, v in ((self.sp_center, c), (self.sp_span, s), (self.sp_start, a), (self.sp_stop, b)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self._apply_range()
        self._update_antenna()

    def _apply_range(self):
        a, b = self.sp_start.value(), self.sp_stop.value()
        c = self.sp_center.value()
        sr = self.cb_sr.currentData()
        sweep = (b - a) * 1e6 > sr * 1.001
        self.sweep_mode = sweep
        self.p_spec.setXRange(a, b, padding=0)
        if not self.hold_list:
            self.last_raw = None
        self.avg = self.peak = None
        self.wf = None
        if sweep:
            self.lbl_mode.setText(f"SÜPÜRME modu ({(b - a):.1f} MHz > {sr / 1e6:.2f} MHz) – demodülasyon kapalı")
            if self.chk_listen.isChecked():
                pass
            self._post("range", (a * 1e6, b * 1e6))
        else:
            self.lbl_mode.setText("CANLI mod")
            self._post("center", c * 1e6)
            self._post("range", None)
        self._demod_changed()

    def _sr_changed(self):
        self._post("sr", self.cb_sr.currentData())
        self._apply_range()

    def _pick_tv(self, idx: int):
        f = self.cb_tv.itemData(idx)
        if not f:
            return
        self.sp_center.blockSignals(True)
        self.sp_center.setValue(float(f))
        self.sp_center.blockSignals(False)
        self.sp_span.blockSignals(True)
        self.sp_span.setValue(12.0)
        self.sp_span.blockSignals(False)
        self._range_changed("center")
        self.cb_tv.setCurrentIndex(0)

    def _pick_band(self, idx: int):
        d = self.cb_band.itemData(idx)
        if not d:
            return
        lo, hi, mode = d
        span = max(hi - lo, 0.2) * 1.1
        mid = (lo + hi) / 2
        if span > 400:
            span = 400
        self.sp_center.blockSignals(True)
        self.sp_center.setValue(mid)
        self.sp_center.blockSignals(False)
        self.sp_span.blockSignals(True)
        self.sp_span.setValue(span)
        self.sp_span.blockSignals(False)
        self._range_changed("center")
        if mode != "-":
            self.cb_mode.setCurrentText(mode)
        self.sp_vfo.setValue(mid)
        if self.chk_listen.isChecked() and self.sweep_mode:
            # Dinleme açıkken geniş bir bant seçilirse süpürme moduna geçilip ses sessizce
            # kesilmesin: VFO'ya ortalanmış canlı görünüme dön (listen_toggled'ın yaptığı gibi).
            self._go_live_at(mid)
            self.status.setText(f"{self.cb_band.itemText(idx)} seçildi; dinleme için canlı moda ortalandı.")

    # ------------------------------------------------------------------ #
    #  Donanım ayarları
    # ------------------------------------------------------------------ #
    def _gain_value(self) -> Optional[float]:
        return None if self.chk_auto.isChecked() else self.gains[self.sl_gain.value()]

    def _gain_changed(self, *_):
        auto = self.chk_auto.isChecked()
        self.sl_gain.setEnabled(not auto)
        g = self.gains[self.sl_gain.value()]
        self._want_gain = g
        self.lbl_gain.setText("Kazanç: oto" if auto else f"Kazanç: {g:.1f} dB")
        self._post("gain", None if auto else g)

    def _bias_toggled(self, on):
        if on:
            r = QtWidgets.QMessageBox.question(
                self, "Bias-T", "Bias-T antene 4.5-5 V DC verir. Yalnızca LNA/aktif anten bağlıysa açın; "
                "DC kısa devreli bir antene (ör. dipol) zarar verebilir. Açılsın mı?")
            if r != QtWidgets.QMessageBox.Yes:
                self.chk_bias.blockSignals(True)
                self.chk_bias.setChecked(False)
                self.chk_bias.blockSignals(False)
                return
        self._post("bias", bool(on))

    def _fft_changed(self):
        self._post("nfft", self.cb_fft.currentData())
        self.avg = self.peak = None
        self.wf = None

    def _peak_toggled(self, on):
        self.c_peak.setVisible(on)
        self.peak = None

    # ------------------------------------------------------------------ #
    #  Demodülasyon
    # ------------------------------------------------------------------ #
    def _demod_cfg(self) -> dict:
        sq = self.sl_sq.value()
        auto = self.chk_autosq.isChecked()
        self.lbl_sq.setText("Squelch: otomatik" if auto else
                             ("Squelch: kapalı" if sq <= -119 else f"Squelch: {sq} dB"))
        return dict(enabled=self.chk_listen.isChecked() and not self.sweep_mode,
                    play=self.chk_play.isChecked(),
                    mode=self.cb_mode.currentText(), bw=self.sp_bw.value(),
                    vfo=self.sp_vfo.value() * 1e6, squelch=float(sq), auto_squelch=auto,
                    volume=self.sl_vol.value() / 100.0)

    def _demod_changed(self, *_):
        self._post("demod", self._demod_cfg())
        self._update_vfo_marker()

    def _autosq_toggled(self, on: bool):
        self.sl_sq.setEnabled(not on)
        self._demod_changed()

    def _listen_toggled(self, on: bool):
        # Süpürme modunda ses olmaz: dinlemeyi açınca VFO'ya ortalanmış canlı moda geç
        if on and self.sweep_mode:
            self._go_live_at(self.sp_vfo.value())
            self.status.setText("Dinlemek için canlı moda geçildi (VFO'ya ortalandı).")
        self._demod_changed()

    def _go_live_at(self, f_mhz: float):
        """Süpürmeden/uzak frekanstan çık: f_mhz'e ortalanmış canlı görünüme geç."""
        sr_mhz = self.cb_sr.currentData() / 1e6
        self.sp_span.blockSignals(True)
        self.sp_span.setValue(min(sr_mhz, 2.4) * 0.5)
        self.sp_span.blockSignals(False)
        self.sp_center.blockSignals(True)
        self.sp_center.setValue(f_mhz)
        self.sp_center.blockSignals(False)
        self._range_changed("center")

    _STEP = {"WFM": 100, "NFM": 12.5, "AM": 5, "USB": 1, "LSB": 1, "CW": 0.5}

    def _mode_changed(self, mode: str):
        self.lbl_modeinfo.setText(MODE_INFO[mode])
        self.sp_bw.blockSignals(True)
        self.sp_bw.setValue(DEFAULT_BW[mode])
        self.sp_bw.blockSignals(False)
        i = self.cb_step.findData(float(self._STEP[mode]))
        if i >= 0:
            self.cb_step.setCurrentIndex(i)
        self._demod_changed()

    def _step_changed(self):
        self.sp_vfo.setSingleStep(self.cb_step.currentData() / 1000.0)

    def _set_vfo(self, mhz: float):
        self.sp_vfo.blockSignals(True)
        self.sp_vfo.setValue(mhz)
        self.sp_vfo.blockSignals(False)
        self._demod_changed()
        self._update_antenna()

    def _update_vfo_marker(self):
        v = self.sp_vfo.value()
        mode, bw = self.cb_mode.currentText(), self.sp_bw.value() / 1e6
        if mode == "USB":
            lo, hi = v, v + bw
        elif mode == "LSB":
            lo, hi = v - bw, v
        else:
            lo, hi = v - bw / 2, v + bw / 2
        self.vfo_region.setRegion((lo, hi))
        self.vfo_line1.setValue(v)
        self.vfo_line2.setValue(v)
        vis = not self.sweep_mode
        for it in (self.vfo_region, self.vfo_line1, self.vfo_line2):
            it.setVisible(vis)

    def _on_stats(self, load: float, dropped: int, qlen: int):
        col = "#ef5350" if (load > 0.9 or dropped) else "#9ccc65"
        self.lbl_load.setText(f"<span style='color:{col}'>CPU yükü %{load * 100:.0f}"
                              + (f" · kayıp blok {dropped}" if dropped else "") + "</span>")

    def _on_level(self, db: float, gate: bool):
        self.meter.setValue(int(max(-100, min(-10, db))))
        self.lbl_gate.setText("SQ: ● açık" if gate else "SQ: ○ kapalı")

    # ------------------------------------------------------------------ #
    #  Kayıt
    # ------------------------------------------------------------------ #
    def _stamp(self) -> str:
        return f"{datetime.now():%Y%m%d_%H%M%S}_{self.sp_vfo.value():.4f}MHz_{self.cb_mode.currentText()}"

    def _toggle_rec_wav(self, on):
        if on and not self.worker:
            self.btn_rec_wav.setChecked(False)
            return
        if on:
            REC_DIR.mkdir(exist_ok=True)
            self.rec_wav_path = str(REC_DIR / (self._stamp() + ".wav"))
            self._post("rec_wav", self.rec_wav_path)
            self.status.setText("Ses kaydı: " + self.rec_wav_path)
        else:
            self._post("rec_wav", None)
            if self.rec_wav_path:
                self.status.setText("Kaydedildi: " + self.rec_wav_path)

    def _toggle_rec_iq(self, on):
        if on and (not self.worker or self.sweep_mode):
            self.btn_rec_iq.setChecked(False)
            self.status.setText("IQ kaydı yalnızca çalışırken ve canlı modda yapılır.")
            return
        if on:
            REC_DIR.mkdir(exist_ok=True)
            sr = self.cb_sr.currentData()
            self.rec_iq_path = str(REC_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{self.sp_center.value():.4f}MHz_{sr}sps.cu8")
            self._post("rec_iq", self.rec_iq_path)
            self.status.setText("IQ kaydı: " + self.rec_iq_path)
        else:
            self._post("rec_iq", None)
            if self.rec_iq_path:
                self.status.setText("Kaydedildi: " + self.rec_iq_path)

    def _screenshot(self):
        REC_DIR.mkdir(exist_ok=True)
        p = REC_DIR / f"ekran_{datetime.now():%Y%m%d_%H%M%S}.png"
        self.grab().save(str(p))
        self.status.setText("Ekran görüntüsü: " + str(p))

    # ------------------------------------------------------------------ #
    #  Çizim
    # ------------------------------------------------------------------ #
    def _apply_cmap(self):
        cm = self.cmaps[self.cb_cmap.currentText()]
        self.img.setLookupTable(cm.getLookupTable(0.0, 1.0, 256))

    def _manual_levels(self):
        if not self.chk_autolvl.isChecked():
            self._set_levels(self.sp_min.value(), self.sp_max.value())

    def _set_levels(self, lo, hi):
        if hi - lo < 5:
            hi = lo + 5
        self.lo, self.hi = lo, hi
        self.p_spec.setYRange(lo, hi, padding=0)
        self.img.setLevels((lo, hi))

    def _on_partial(self, row, f0, f1, prog):
        self._draw(row, f0, f1, waterfall=False)
        self.status.setText(f"Süpürülüyor… %{prog * 100:.0f}")

    def _on_row(self, row, f0, f1):
        self._draw(row, f0, f1, waterfall=True)
        if self.tv_scan_pending and self.sweep_mode and f0 <= 472e6 and f1 >= 692e6:
            self.tv_scan_pending = False
            if self.tvwin:
                self.tvwin.set_channels(analyze_tv(row, f0, f1))
        self.fps_n += 1
        t = time.time()
        if t - self.fps_t >= 1.0:
            self.fps_v = self.fps_n / (t - self.fps_t)
            self.fps_n, self.fps_t = 0, t
            self.lbl_stats.setText(f"{self.fps_v:.1f} kare/sn   ")
        if not self.sweep_mode:
            w = self.worker
            if w and w.audio.proc and not w.audio.alive():
                self.status.setText("Ses oynatıcı kapandı.")

    def _draw(self, row, f0, f1, waterfall: bool):
        y = reduce_cols(row, WF_MAXCOLS)
        n = len(y)
        step = (f1 - f0) / n
        xs = (f0 + (np.arange(n) + 0.5) * step) / 1e6
        self.xs = xs

        a = 1.0 - self.sl_smooth.value() / 100.0
        if self.sweep_mode and not waterfall:
            self.avg = y.copy()
        elif self.avg is None or len(self.avg) != n:
            self.avg = y.copy()
        else:
            self.avg += a * (y - self.avg)
        if self.chk_peak.isChecked():
            if self.peak is None or len(self.peak) != n:
                self.peak = y.copy()
            else:
                np.maximum(self.peak, y, out=self.peak)
            self.c_peak.setData(xs, self.peak)

        ds = reduce_cols(self.avg, CURVE_MAXPTS)
        k = max(1, len(self.avg) // max(1, len(ds)))
        self.c_avg.setData(xs[: len(ds) * k : k] if k > 1 else xs, ds)

        floor = float(np.median(y))
        self.floor_line.setValue(floor)
        i = int(np.argmax(y))
        self.lbl_cursor.setText(f"Tepe {xs[i]:.4f} MHz  {y[i]:.1f} dB   Taban {floor:.1f} dB   SNR {y[i] - floor:.1f} dB   ")

        now = time.time()
        if self.chk_autolvl.isChecked() and now - self.last_auto > 0.5 and waterfall:
            self.last_auto = now
            lo = floor - 8
            hi = max(float(np.percentile(y, 99.9)) + 6, lo + 25)
            lo = 0.7 * self.lo + 0.3 * lo
            hi = 0.7 * self.hi + 0.3 * hi
            self._set_levels(lo, hi)
            for s, v in ((self.sp_min, lo), (self.sp_max, hi)):
                s.blockSignals(True)
                s.setValue(round(v))
                s.blockSignals(False)

        if waterfall:
            self.last_raw = (row, f0, f1)
            if (self.chk_detect.isChecked() and not self.hold_list
                    and (self.sweep_mode or now - self.last_detect > 1.0)):
                self.last_detect = now
                self._run_detect()
            key = (n, round(f0), round(f1))
            if self.wf is None or self.wf_key != key:
                self.wf = np.tile(y, (WF_ROWS, 1)).astype(np.float32)      # boş/siyah görünmesin
                self.wf_key = key
                self.wf_rect = QtCore.QRectF(f0 / 1e6, 0, (f1 - f0) / 1e6, WF_ROWS)
                self.wf_new = True
            self.wf[1:] = self.wf[:-1]
            self.wf[0] = y
            self.img.setImage(self.wf, autoLevels=False, levels=(self.lo, self.hi))
            if getattr(self, "wf_new", False):
                self.img.setRect(self.wf_rect)
                self.wf_new = False

    # ------------------------------------------------------------------ #
    #  Fare
    # ------------------------------------------------------------------ #
    def _vb_at(self, pos):
        for p in (self.p_spec, self.p_wf):
            vb = p.getViewBox()
            if vb.sceneBoundingRect().contains(pos):
                return p, vb
        return None, None

    def _mouse_click(self, ev):
        if ev.button() != QtCore.Qt.LeftButton:
            return
        p, vb = self._vb_at(ev.scenePos())
        if vb is None:
            return
        x = vb.mapSceneToView(ev.scenePos()).x()
        stp = self.cb_step.currentData() / 1000.0
        x = round(x / stp) * stp
        if self.cb_mode.currentText() == "CW":
            # CW: tıklanan taşıyıcı 700 Hz'lik ton olarak duyulsun diye VFO'yu CW_PITCH kadar aşağı al
            x -= CW_PITCH / 1e6
        self.sp_vfo.setValue(x)
        self._set_vfo(x)
        if ev.double():
            self.chk_listen.setChecked(True)

    def _mouse_move(self, pos):
        p, vb = self._vb_at(pos)
        if vb is None or len(self.xs) == 0:
            return
        x = vb.mapSceneToView(pos).x()
        i = int(np.clip(np.searchsorted(self.xs, x), 0, len(self.xs) - 1))
        db = float(self.avg[i]) if self.avg is not None and len(self.avg) == len(self.xs) else float("nan")
        self.status.setText(f"İmleç: {x:.4f} MHz   {db:.1f} dB   (tıkla: VFO, çift tıkla: dinle)")

    # ------------------------------------------------------------------ #
    #  Anten
    # ------------------------------------------------------------------ #
    def _update_antenna(self, *_):
        if not hasattr(self, "lbl_ant"):
            return
        if self.cb_antref.currentIndex() == 0:
            f, lab = self.sp_center.value(), "Merkez"
        else:
            f, lab = self.sp_vfo.value(), "VFO"
        self.lbl_ant.setText(antenna_html(f, lab))

    # ------------------------------------------------------------------ #
    #  Ayarlar
    # ------------------------------------------------------------------ #
    def _load_settings(self):
        try:
            d = json.loads(SETTINGS.read_text())
        except Exception:
            return
        try:
            self.cb_sr.setCurrentIndex(max(0, self.cb_sr.findData(d.get("sr", 2_400_000))))
            self.sp_center.setValue(d.get("center", 100.0))
            self.sp_span.setValue(d.get("span", 2.4))
            self.sp_vfo.setValue(d.get("vfo", 100.0))
            self.cb_mode.setCurrentText(d.get("mode", "WFM"))
            self.sp_bw.setValue(d.get("bw", 200000))
            self.chk_auto.setChecked(d.get("gain_auto", False))
            g = d.get("gain", 38.6)
            self.sl_gain.setValue(min(range(len(self.gains)), key=lambda i: abs(self.gains[i] - g)))
            self.sp_ppm.setValue(d.get("ppm", 0))
            self.cb_fft.setCurrentIndex(max(0, self.cb_fft.findData(d.get("nfft", 2048))))
            self.cb_cmap.setCurrentText(d.get("cmap", "Klasik SDR"))
            self.sl_vol.setValue(d.get("vol", 60))
        except Exception:
            pass
        try:
            self.bookmarks = d.get("bookmarks", [])
            self._bookmarks_refresh()
        except Exception:
            pass

    def closeEvent(self, e):
        try:
            SETTINGS.write_text(json.dumps(dict(
                sr=self.cb_sr.currentData(), center=self.sp_center.value(), span=self.sp_span.value(),
                vfo=self.sp_vfo.value(), mode=self.cb_mode.currentText(), bw=self.sp_bw.value(),
                gain=self.gains[self.sl_gain.value()], gain_auto=self.chk_auto.isChecked(),
                ppm=self.sp_ppm.value(), nfft=self.cb_fft.currentData(),
                cmap=self.cb_cmap.currentText(), vol=self.sl_vol.value(), bookmarks=self.bookmarks), indent=1))
        except Exception:
            pass
        self._stop_worker()
        super().closeEvent(e)


_ACCENT = "#4fc3f7"          # spektrum/waterfall'daki çizgilerle aynı camgöbeği - tutarlılık için
_ACCENT_DIM = "#7a8a9c"
_ACCENT_FILL = "#1b4a5c"
_ACCENT_TEXT = "#bfe9fb"
_BG = "#10131a"              # pyqtgraph waterfall zeminiyle birebir aynı

_INSTRUMENT_QSS = f"""
QWidget {{ background: {_BG}; color: #c9d1dc; font-size: 12px; }}
QMainWindow, QScrollArea, QScrollArea > QWidget > QWidget {{ background: {_BG}; border: none; }}
QGroupBox {{
    background: #161a22; border: 1px solid #262c38; border-radius: 2px;
    margin-top: 8px; padding-top: 6px; font-weight: 600; color: {_ACCENT_DIM};
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {_ACCENT}; }}
QPushButton {{
    background: #1c212b; border: 1px solid #2f3645; border-radius: 1px;
    padding: 4px 10px; color: #d2d8e2;
}}
QPushButton:hover {{ background: #222835; border-color: {_ACCENT}; color: {_ACCENT_TEXT}; }}
QPushButton:pressed {{ background: #13161d; }}
QPushButton:checked {{ background: {_ACCENT_FILL}; border-color: {_ACCENT}; color: {_ACCENT_TEXT}; }}
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: #0a0c11; border: 1px solid #262c38; border-radius: 1px;
    padding: 2px 4px; color: #d2d8e2; selection-background-color: {_ACCENT_FILL};
}}
QComboBox QAbstractItemView {{
    background: #161a22; border: 1px solid #262c38; selection-background-color: {_ACCENT_FILL};
    color: #d2d8e2;
}}
QSpinBox, QDoubleSpinBox {{ font-family: "DejaVu Sans Mono","Consolas",monospace; }}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border-color: {_ACCENT}; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{
    width: 13px; height: 13px; border: 1px solid #2f3645; background: #0a0c11; border-radius: 1px;
}}
QCheckBox::indicator:checked {{ background: {_ACCENT}; border-color: {_ACCENT}; }}
QSlider::groove:horizontal {{ height: 4px; background: #0a0c11; border: 1px solid #262c38; border-radius: 1px; }}
QSlider::handle:horizontal {{
    width: 11px; margin: -4px 0; background: {_ACCENT}; border: none; border-radius: 1px;
}}
QSlider::sub-page:horizontal {{ background: {_ACCENT_FILL}; border-radius: 1px; }}
QTabWidget::pane {{ border: 1px solid #262c38; }}
QTabBar::tab {{ background: #161a22; padding: 4px 10px; border: 1px solid #262c38; }}
QTabBar::tab:selected {{ background: {_ACCENT_FILL}; color: {_ACCENT_TEXT}; }}
QScrollBar:vertical {{ background: {_BG}; width: 10px; }}
QScrollBar::handle:vertical {{ background: #262c38; border-radius: 1px; min-height: 20px; }}
QScrollBar::handle:vertical:hover {{ background: #323a4a; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QLabel {{ color: #c9d1dc; }}
QToolTip {{ background: #1c212b; color: {_ACCENT_TEXT}; border: 1px solid {_ACCENT}; }}
QStatusBar {{ background: #0a0c11; border-top: 1px solid #262c38; color: {_ACCENT_DIM}; }}
"""


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(_INSTRUMENT_QSS)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
