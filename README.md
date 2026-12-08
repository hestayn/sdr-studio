# SDR Studio

RTL-SDR (özellikle RTL-SDR Blog V4) ile çalışan, PyQt5 tabanlı amatör telsizci/meraklı
odaklı bir yazılım tanımlı radyo (SDR) alıcısı. Spektrum + waterfall görüntüleme, kanal
ayarlama, AM/WFM/NFM/USB/LSB/CW demodülasyon ve CW/RTTY/APRS/DTMF çözücüleri içerir.

> **Deneysel bir hobi projesidir.** Üretim kalitesinde değildir, sürekli değişebilir,
> bazı özellikler eksik/kaba olabilir. Katkı ve geri bildirime açıktır.

## Kapsam ve sınırlar — önemli

Bu proje **yalnızca** serbestçe, şifresiz ve kamuya açık biçimde yayılan sinyalleri
(örn. amatör telsiz, FM/AM yayın, havacılık/denizcilik anonsları, hava durumu
telemetrisi, açık APRS/CW/RTTY/DTMF gibi protokoller) dinlemek ve eğitim/öğrenim
amacıyla incelemek için yazılmıştır.

- **Yapmaz:** şifreli veya özel haberleşmenin (polis/jandarma/kurumsal şifreli telsiz
  trafiği, GSM görüşmeleri vb.) içeriğini açığa çıkarma, ADS-B/uçak takibi veya hava
  durumu uyduları gibi ayrı amaçlı iş kollarını hedefleme.
- Donanım sadece **alıcı** olarak kullanılır; hiçbir şey **yayın (TX)** yapılmaz.
- Bir frekansı dinleyebilmek, o trafiğin içeriğini kaydetmenin/paylaşmanın/kullanmanın
  her ülkede serbest olduğu anlamına gelmez.

**Radyo dinleme ve kayıt, ülkeden ülkeye değişen telsiz/telekomünikasyon
mevzuatına tabidir** (Türkiye'de 5809 sayılı Elektronik Haberleşme Kanunu ve BTK
düzenlemeleri dahil). Bu depo ve belgeleri hukuki tavsiye niteliğinde değildir.
Bu yazılımı kullanan kişi, bulunduğu ülkenin yürürlükteki mevzuatına uymaktan
tamamen kendisi sorumludur. Şüpheye düştüğünüz durumda dinlemeyin/kaydetmeyin.

## Özellikler

- Canlı spektrum + waterfall (ayarlanabilir FFT boyutu, renk haritası, ortalama/tepe tutma)
- Geniş bant süpürme modu (örnekleme hızından büyük aralıkları tarama)
- AM, WFM, NFM, USB, LSB, CW demodülasyon; CW için ton takibi ve özel AGC
- Çözücüler: CW (Mors), RTTY (45.45 baud), APRS/Packet (AX.25 + CRC), DTMF
- **Otomatik çözücü**: aktif demodülasyon moduna göre anlamlı çözücüleri aynı anda
  deneyip hangisi gerçekten metin üretirse onu gösterir
- Anten uzunluğu hesaplayıcı ve bant planı / hızlı bant seçici (Türkiye'ye uygun
  güncellenmiş liste dahil)
- Basit analog TV (OIRT/CCIR AM-VSB) görüntüleyici
- Spektrumda otomatik sinyal tespiti (gürültü tabanı kestirimi + SNR eşiği)
- IQ ve WAV kayıt, ekran görüntüsü, işaretler (bookmarks)

## Gereksinimler

- Python 3.9+
- Bir RTL-SDR uyumlu USB alıcı (RTL-SDR Blog V4 ile test edilmiştir)
- Sistem paketleri: `librtlsdr` (sürücü) ve ses çıkışı için `pulseaudio-utils`
  (`paplay`) veya `alsa-utils` (`aplay`)

```bash
# Debian/Ubuntu örneği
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
| `sdr_studio.py` | PyQt5 arayüzü, iş parçacığı (worker), komut kuyruğu |
| `sdr_dsp.py` | RTL-SDR sürücü arayüzü, demodülasyon, ses çıkışı |
| `sdr_decode.py` | CW/RTTY/APRS/DTMF çözücüleri + otomatik çözücü |
| `sdr_detect.py` | Spektrumda otomatik sinyal/gürültü tabanı tespiti |
| `sdr_antenna.py` | Anten uzunluğu hesabı ve bant planı |
| `sdr_tv.py` | Basit analog TV demodülasyonu |

## Lisans

MIT — bkz. [LICENSE](LICENSE).
