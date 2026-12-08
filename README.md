# SDR Studio

RTL-SDR için PyQt5 ile yazılmış bir alıcı uygulaması. Spektrum/waterfall gösterir,
kanal ayarlar, AM/WFM/NFM/USB/LSB/CW demodüle eder, CW/RTTY/APRS/DTMF çözer.

Deneysel bir hobi projesi, geliştirmeye açık.

## Uyarı

Sadece açık/şifresiz, herkesin dinleyebildiği sinyaller (amatör telsiz, yayın
radyoları, APRS/CW/RTTY/DTMF gibi açık protokoller) için düşünüldü. Şifreli veya
özel haberleşmeyi dinlemek/deşifre etmek için değil. Cihaz sadece alıcı, yayın
yapmaz.

Radyo dinleme ve kayıt kuralları ülkeden ülkeye değişir (Türkiye'de 5809 sayılı
Kanun ve BTK düzenlemeleri). Kullanım, bulunduğun yerin mevzuatına uymak senin
sorumluluğunda.

## Özellikler

- Canlı spektrum + waterfall
- Geniş bant süpürme modu
- AM, WFM, NFM, USB, LSB, CW demodülasyon
- Çözücüler: CW (Mors), RTTY, APRS/Packet, DTMF — bir de moda göre otomatik deneyen seçenek
- Anten uzunluğu hesaplayıcı ve hızlı bant listesi
- Basit analog TV görüntüleyici
- Spektrumda otomatik sinyal tespiti
- IQ/WAV kayıt, ekran görüntüsü, işaretler (bookmarks)

## Kurulum

```bash
sudo apt install librtlsdr0 librtlsdr-dev rtl-sdr pulseaudio-utils
pip install -r requirements.txt
```

## Çalıştırma

```bash
./studio.sh
# veya
python3 sdr_studio.py
```

## Dosyalar

| Dosya | İçerik |
|---|---|
| `sdr_studio.py` | Arayüz |
| `sdr_dsp.py` | Sürücü arayüzü, demodülasyon, ses çıkışı |
| `sdr_decode.py` | CW/RTTY/APRS/DTMF çözücüleri |
| `sdr_detect.py` | Spektrumda otomatik sinyal tespiti |
| `sdr_antenna.py` | Anten hesabı, bant planı |
| `sdr_tv.py` | Analog TV demodülasyonu |

## Lisans

MIT — bkz. [LICENSE](LICENSE).
