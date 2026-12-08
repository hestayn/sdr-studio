#!/usr/bin/env python3
"""SDR Studio - anten uzunluğu hesabı ve bant planı bilgisi."""

from __future__ import annotations

from typing import List, Tuple

C = 299.792458          # m * MHz
VF = 0.95               # ince çubuk/tel için kısalma faktörü

# (alt MHz, üst MHz, ad, önerilen mod, polarizasyon)  D=dikey Y=yatay K=karışık
BANDS: List[Tuple[float, float, str, str, str]] = [
    (0.531, 1.602, "Orta dalga AM yayın", "AM", "D"),
    (3.5, 3.8, "80 m amatör", "LSB", "Y"),
    (5.9, 6.2, "49 m kısa dalga yayın", "AM", "Y"),
    (7.0, 7.2, "40 m amatör", "LSB", "Y"),
    (9.4, 9.9, "31 m kısa dalga yayın", "AM", "Y"),
    (10.1, 10.15, "30 m amatör (CW/dijital)", "CW", "Y"),
    (14.0, 14.35, "20 m amatör", "USB", "Y"),
    (15.1, 15.8, "19 m kısa dalga yayın", "AM", "Y"),
    (18.068, 18.168, "17 m amatör", "USB", "Y"),
    (21.0, 21.45, "15 m amatör", "USB", "Y"),
    (24.89, 24.99, "12 m amatör", "USB", "Y"),
    (26.965, 27.405, "CB telsiz (27 MHz)", "AM", "D"),
    (28.0, 29.7, "10 m amatör", "USB", "Y"),
    (87.5, 108.0, "FM radyo yayın", "WFM", "K"),
    (108.0, 118.0, "Havacılık seyrüsefer (VOR/ILS)", "AM", "Y"),
    (118.0, 137.0, "Havacılık sesli haberleşme", "AM", "D"),
    (137.0, 138.0, "METEOR LRPT hava uydusu (137.9/137.1 MHz)", "-", "Y"),
    (143.05, 143.05, "GRAVES radarı (meteor yansıması dinleme)", "NFM", "Y"),
    (144.0, 146.0, "2 m amatör (ISS 145.800 dahil)", "NFM", "D"),
    (156.0, 162.025, "Denizcilik VHF", "NFM", "D"),
    (162.025, 174.0, "VHF kara mobil / iş telsizi (PMR, taksi, güvenlik, nakliye)", "NFM", "D"),
    (174.0, 230.0, "VHF Band III (DAB / dijital TV)", "-", "Y"),
    (380.0, 400.0, "TETRA (dijital)", "-", "D"),
    (400.15, 406.0, "Radyosonde (meteoroloji balonu, GPS+sıcaklık/nem telemetrisi)", "NFM", "D"),
    (406.0, 406.1, "COSPAS-SARSAT acil durum vericisi (EPIRB/ELT/PLB)", "-", "D"),
    (430.0, 440.0, "70 cm amatör", "NFM", "D"),
    (433.05, 434.79, "433 MHz ISM (kumanda, sensör)", "NFM", "D"),
    (446.0, 446.2, "PMR446 telsiz", "NFM", "D"),
    (470.0, 694.0, "UHF karasal TV (DVB-T/T2, 8 MHz kanallar; SDR ile izlenemez)", "-", "Y"),
    (791.0, 821.0, "LTE Band 20 (indirme)", "-", "D"),
    (863.0, 870.0, "868 MHz ISM / SRD", "NFM", "D"),
    (925.0, 960.0, "GSM-900 (indirme)", "-", "D"),
    (1030.0, 1030.0, "1030 MHz havacılık sorgu", "-", "D"),
    (1090.0, 1090.0, "1090 MHz havacılık transponder", "-", "D"),
    (1575.42, 1575.42, "GPS L1 (aktif anten gerekir)", "-", "D"),
    (1805.0, 1880.0, "GSM-1800 (indirme)", "-", "D"),
]


def wavelength_m(f_mhz: float) -> float:
    return C / f_mhz


def fmt_len(m: float) -> str:
    if m >= 1.0:
        return f"{m:.2f} m"
    if m >= 0.01:
        return f"{m * 100:.1f} cm"
    return f"{m * 1000:.1f} mm"


def find_bands(f_mhz: float) -> List[Tuple[float, float, str, str, str]]:
    return [b for b in BANDS if b[0] - 0.02 <= f_mhz <= b[1] + 0.02]


def antenna_html(f_mhz: float, label: str = "Merkez") -> str:
    if f_mhz <= 0:
        return ""
    lam = wavelength_m(f_mhz)
    half = lam / 2 * VF            # dipol toplam
    arm = half / 2                 # her kol
    quarter = lam / 4 * VF         # monopol / radyal
    rows = [
        f"<b>{label}: {f_mhz:.4f} MHz</b> &nbsp; λ = {fmt_len(lam)}",
        f"<b>½λ dipol</b> toplam <b>{fmt_len(half)}</b> &rarr; her kol <b style='color:#ffd54f'>{fmt_len(arm)}</b>",
        f"<b>¼λ dikey</b> (monopol): <b>{fmt_len(quarter)}</b>; yer düzlemi radyalleri ≈ {fmt_len(quarter * 1.03)} "
        f"(3-4 adet, 45° aşağı eğik)",
        f"<span style='color:#9e9e9e'>Hesap: kol = 0.95 × λ/4 (ince çubuk/tel kısalma faktörü). "
        f"Teleskopik antende uzunluk, montaj tabanından uca ölçülür. Son ince ayar için "
        f"spektrumda hedef sinyalin en güçlü göründüğü boyu bulun.</span>",
    ]
    tips = []
    if f_mhz < 28.8:
        tips.append("28.8 MHz altında V4 dahili <i>up-converter</i> kullanır. Bu frekansta dipol kolları çok uzun olur "
                    f"({fmt_len(arm)}); pratikte uzun tel (5-20 m) veya aktif/HF anten daha iyidir.")
    elif arm > 1.5:
        tips.append("Kol uzunluğu tipik teleskopik antenlerin boyunu aşıyor; kısaltılmış (yüklü) anten ya da "
                    "uzun tel kullanın veya ¼λ yerine daha küçük bir kol kabul edip kazançtan fedakarlık edin.")
    elif arm < 0.04:
        tips.append("Kollar çok kısa: küçük bir tel parçası/SMA çubuk anten yeterli. Kablo kaybı büyük olduğundan "
                    "anteni alıcıya mümkün olduğunca yakın tutun.")
    if f_mhz > 1766:
        tips.append("<b style='color:#ef5350'>V4 en fazla ~1766 MHz'e kadar alır.</b>")
    elif f_mhz < 0.5:
        tips.append("<b style='color:#ef5350'>V4 en az 0.5 MHz'den başlar.</b>")

    bands = find_bands(f_mhz)
    for lo, hi, name, mode, pol in bands:
        polname = {"D": "dikey", "Y": "yatay", "K": "karışık (dikey/yatay)"}[pol]
        extra = f" Önerilen mod: <b>{mode}</b>." if mode != "-" else " (Dijital yayın: ses demodülasyonu anlamlı değil, spektrumdan izleyin.)"
        tips.append(f"<b>{name}</b> ({lo:g}-{hi:g} MHz): anteni <b>{polname}</b> polarizasyonda tutun.{extra}")
    if not bands:
        tips.append("Bu frekans bilinen bant planı listesinde yok. Polarizasyon bilinmiyorsa dikey başlayın.")
    tips.append("Dipolü metal yüzeylerden, bilgisayardan ve USB kablolarından en az bir kol boyu uzakta, "
                "mümkünse pencere/balkon gibi açık bir yerde tutun. Yatay açık dipolün ağzı yayına dik olsun.")
    return "<br>".join(rows) + "<hr>" + "<br>".join("• " + t for t in tips)
