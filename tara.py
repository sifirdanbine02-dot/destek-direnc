import json
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import borsapy as bp

# --- AYARLAR (TradingView'deki değerlerin aynısı) ---
SOL, SAG = 3, 3
PIVOT_SAYISI = 25
MIN_ARALIK = 10
MIN_FARK = 2.0
TOLERANSLAR = {"siki": 0.0, "esnek": 0.006}   # iki ayarla da hesaplanır
EPS = 1e-9   # kayan nokta gürültüsüne karşı
MAX_CIZGI = 3

KIRILIM_GUN = 5   # son kaç işlem gününün kırılımları gösterilsin
HAFIZA_GUN = 3    # geri dönen kırılımlar kaç gün hatırlansın

HISSELER = ["ASELS", "GARAN", "AEFES", "ENKAI", "TUPRS", "FROTO", "BIMAS", "THYAO", "EREGL", "AKBNK", "AHGAZ", "AGHOL", "AKCNS", "AKFYE", "AKSA", "AKSEN", "ALARK", "ALBRK", "ALTNY", "ANHYT",
           "ANSGR", "ARCLK", "ASTOR", "AYGAZ", "BERA", "BINHO", "BRSAN", "BRYAT", "BTCIM", "CANTE", "CCOLA", "CIMSA", "CVKMD", "CWENE", "DOAS", "DOHOL", "ECILC", "ECZYT", "EGEEN", "EGGUB",
           "EKGYO", "ENERY", "ENJSA", "ENTRA", "EUREN", "FENER", "GLRMK", "GRSEL", "GUBRF", "GWIND", "HALKB", "HEKTS", "ISCTR", "ISDMR", "ISMEN", "KARSN", "KATMR", "KCAER", "KCHOL", "KORDS",
           "KRDMD", "LMKDC", "MAVI", "MGROS", "MPARK", "OBAMS", "ODAS", "OTKAR", "OYAKC", "PAHOL", "PETKM", "PGSUS", "RGYAS", "RYSAS", "SAHOL", "SASA", "SISE", "SNGYO", "SOKM", "TABGD",
           "TAVHL", "TCELL", "TCKRC", "TKFEN", "TOASO", "TRALT", "TRENJ", "TRGYO", "TRMET", "TSKB", "TTKOM", "TTRAK", "TUKAS", "TURSG", "ULKER", "VAKBN", "VESTL", "YKBNK", "ZOREN","A1CAP",
           "A1YEN", "AAGYO", "ACSEL", "ADEL", "ADESE", "ADGYO", "AFYON", "AGESA", "AGROT", "AGYO", "AHSGY", "AKENR", "AKFGY", "AKFIS", "AKGRT", "AKHAN", "AKMGY", "AKSGY", "AKSUE", "AKYHO",
           "ALBTN", "ALCAR", "ALCTL", "ALFAS", "ALGYO", "ALKA", "ALKIM", "ALKLC", "ALTNY", "ALVES", "ANELE", "ANGEN", "ANHYT", "ANSGR", "ARASE", "ARCLK", "ARDYZ", "ARENA"]

TZ = ZoneInfo("Europe/Istanbul")
SIMDI = datetime.now(TZ)
SIMDI_STR = SIMDI.strftime("%d.%m.%Y %H:%M")


def hesapla(df, sol=SOL, sag=SAG, pivot_sayisi=PIVOT_SAYISI, min_aralik=MIN_ARALIK,
            min_fark=MIN_FARK, tol=0.006, max_cizgi=MAX_CIZGI):
    H = df["High"].values; L = df["Low"].values; C = df["Close"].values
    n = len(df)
    tepeler, dipler = [], []
    direncler, destekler = [], []
    olaylar = []   # (bar, tur, cizgi, cizginin o barda değeri)

    def fiyat(c, j):
        return c[1] + (c[3] - c[1]) / (c[2] - c[0]) * (j - c[0])

    def gecerli(x1, y1, x2, y2, direnc, t):
        e = (y2 - y1) / (x2 - x1)
        bas = max(x1, t - 1900)
        j = np.arange(bas, t + 1)
        seviye = y1 + e * (j - x1)
        if direnc:
            return not np.any(H[bas:t + 1] > seviye * (1 + tol) * (1 + EPS))
        return not np.any(L[bas:t + 1] < seviye * (1 - tol) * (1 - EPS))

    for t in range(n):
        i = t - sag
        if i - sol >= 0:
            ph = H[i] > H[i - sol:i].max() and H[i] >= H[i + 1:i + sag + 1].max()
            pl = L[i] < L[i - sol:i].min() and L[i] <= L[i + 1:i + sag + 1].min()

            if ph:
                tepeler.append((i, H[i])); tepeler = tepeler[-pivot_sayisi:]
                if len(tepeler) >= 2:
                    sec = None
                    for (x1, y1) in tepeler[:-1]:
                        if (y1 > H[i] and (i - x1) >= min_aralik
                                and (y1 - H[i]) / y1 * 100 >= min_fark
                                and gecerli(x1, y1, i, H[i], True, t)):
                            sec = (x1, y1, i, H[i], t); break
                    if sec:
                        direncler = [c for c in direncler if c[0] != sec[0]]
                        direncler.append(sec)
                        if len(direncler) > max_cizgi:
                            direncler.pop(0)

            if pl:
                dipler.append((i, L[i])); dipler = dipler[-pivot_sayisi:]
                if len(dipler) >= 2:
                    sec = None
                    for (x1, y1) in dipler[:-1]:
                        if (y1 < L[i] and (i - x1) >= min_aralik
                                and (L[i] - y1) / y1 * 100 >= min_fark
                                and gecerli(x1, y1, i, L[i], False, t)):
                            sec = (x1, y1, i, L[i], t); break
                    if sec:
                        destekler = [c for c in destekler if c[0] != sec[0]]
                        destekler.append(sec)
                        if len(destekler) > max_cizgi:
                            destekler.pop(0)

        # kırılım kontrolü (çizgi önceki bir barda oluşmuşsa kırılım sayılır)
        kalan = []
        for c in direncler:
            if C[t] > fiyat(c, t):
                if c[4] < t:
                    olaylar.append((t, "direnc", c, fiyat(c, t)))
            else:
                kalan.append(c)
        direncler = kalan

        kalan = []
        for c in destekler:
            if C[t] < fiyat(c, t):
                if c[4] < t:
                    olaylar.append((t, "destek", c, fiyat(c, t)))
            else:
                kalan.append(c)
        destekler = kalan

    return direncler, destekler, olaylar


def bugunku(df, c):
    son = len(df) - 1
    return c[1] + (c[3] - c[1]) / (c[2] - c[0]) * (son - c[0])


def ayar_adi(adlar):
    return "ikisi" if len(adlar) > 1 else next(iter(adlar))


def birlestir(listeler):
    """{"siki": [cizgi...], "esnek": [...]} -> [(cizgi, {ayarlar})] (aynı çizgi tek sayılır)"""
    harita = {}
    for ad, cizgiler in listeler.items():
        for c in cizgiler:
            k = (c[0], c[2])
            if k in harita:
                harita[k][1].add(ad)
            else:
                harita[k] = [c, {ad}]
    return list(harita.values())


def olaylari_birlestir(listeler):
    harita = {}
    for ad, olaylar in listeler.items():
        for (t, tur, c, seviye) in olaylar:
            k = (t, tur, c[0], c[2])
            if k in harita:
                harita[k][4].add(ad)
            else:
                harita[k] = [t, tur, c, seviye, {ad}]
    return list(harita.values())


def cizgi_bilgisi(df, c, adlar):
    return {
        "ayar": ayar_adi(adlar),
        "bas": str(df.index[c[0]].date()),
        "bas_fiyat": round(float(c[1]), 2),
        "bit": str(df.index[c[2]].date()),
        "bit_fiyat": round(float(c[3]), 2),
        "bugun": round(float(bugunku(df, c)), 2),
    }


def taze(ilk):
    try:
        t0 = datetime.strptime(ilk, "%d.%m.%Y %H:%M").replace(tzinfo=TZ)
        return SIMDI - t0 <= timedelta(days=HAFIZA_GUN)
    except Exception:
        return False


def anahtar(k):
    return (k["tur"], k["cizgi_bas"], k["cizgi_bit"])


# --- HAFIZA: önceki çalışmanın kırılımları ---
try:
    with open("veri.json", encoding="utf-8") as f:
        eski = json.load(f)
except Exception:
    eski = {}
eski_kirilimlar = {h["hisse"]: h.get("kirilimlar", []) for h in eski.get("hisseler", [])}

sonuc = []
for sembol in HISSELER:
    eski_k = eski_kirilimlar.get(sembol, [])
    try:
        v = bp.Ticker(sembol).history(period="5y", interval="1d")
        v = v[["High", "Low", "Close"]].dropna()
        D, S, O = {}, {}, {}
        for ad, tol in TOLERANSLAR.items():
            D[ad], S[ad], O[ad] = hesapla(v, tol=tol)
        n = len(v)
        kapanis = float(v["Close"].iloc[-1])
        dr = [cizgi_bilgisi(v, c, a) for c, a in birlestir(D)]
        ds = [cizgi_bilgisi(v, c, a) for c, a in birlestir(S)]
        olaylar = olaylari_birlestir(O)
        yd = min((x["bugun"] for x in dr), default=None)
        ys = max((x["bugun"] for x in ds), default=None)

        yeni = []
        for (t, tur, c, seviye, adlar) in olaylar:
            if t >= n - KIRILIM_GUN:
                yeni.append({
                    "ayar": ayar_adi(adlar),
                    "tur": tur,   # direnc = yukarı kırılım, destek = aşağı kırılım
                    "tarih": str(v.index[t].date()),
                    "kapanis": round(float(v["Close"].iloc[t]), 2),
                    "seviye": round(float(seviye), 2),
                    "cizgi_bas": str(v.index[c[0]].date()),
                    "cizgi_bit": str(v.index[c[2]].date()),
                })
        eski_map = {anahtar(k): k for k in eski_k}
        for k in yeni:
            e = eski_map.get(anahtar(k))
            k["ilk_gorulme"] = e["ilk_gorulme"] if e else SIMDI_STR
            k["geri_dondu"] = False
        yeni_anahtarlar = {anahtar(k) for k in yeni}
        for k in eski_k:
            if anahtar(k) not in yeni_anahtarlar and taze(k.get("ilk_gorulme", "")):
                k2 = dict(k); k2["geri_dondu"] = True
                yeni.append(k2)

        sonuc.append({
            "hisse": sembol,
            "son_tarih": str(v.index[-1].date()),
            "kapanis": round(kapanis, 2),
            "direnc": yd,
            "direnc_yuzde": round((yd / kapanis - 1) * 100, 1) if yd is not None else None,
            "destek": ys,
            "destek_yuzde": round((ys / kapanis - 1) * 100, 1) if ys is not None else None,
            "direncler": dr,
            "destekler": ds,
            "kirilimlar": yeni,
        })
    except Exception as e:
        print(sembol, "hata:", e)
        sonuc.append({"hisse": sembol, "hata": str(e), "kirilimlar": eski_k})
    time.sleep(0.5)

cikti = {"guncelleme": SIMDI_STR, "hisseler": sonuc}
with open("veri.json", "w", encoding="utf-8") as f:
    json.dump(cikti, f, ensure_ascii=False, indent=1)
print(len(sonuc), "hisse yazıldı")
