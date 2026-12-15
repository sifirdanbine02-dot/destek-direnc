import json
import math
import time
from datetime import datetime, timedelta, time as dtime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import borsapy as bp

# --- AYARLAR (TradingView indikatörüyle aynı) ---
SOL, SAG = 3, 3
PIVOT_SAYISI = 25
MIN_ARALIK = 10
MIN_FARK = 2.0
TOLERANSLAR = {"siki": 0.0, "esnek": 0.006}   # iki ayarla da hesaplanır
EPS = 1e-9
MAX_CIZGI = 5
ONAY = 2          # kırılım için art arda kaç kapanış çizginin ötesinde olmalı
KISA_CIZGI = True # her yeni pivot için en uzun çizginin yanında en yakın geçerli çizgiyi de çiz
LOG_HESAP = True  # True: logaritmik (yüzde bazlı) çizgi, False: doğrusal. TradingView'deki "Logaritmik hesap" ayarıyla aynı olsun

KIRILIM_GUN = 130   # son kaç işlem gününün kırılımları gösterilsin
HAFIZA_GUN = 3    # kaybolan kırılımlar kaç gün hatırlansın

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


def cizgi_fiyat(x1, y1, x2, y2, j):
    """x1-y1 ve x2-y2 noktalarından geçen çizginin j. mumdaki fiyatı (doğrusal ya da logaritmik)."""
    if LOG_HESAP and y1 > 0 and y2 > 0:
        return np.exp(np.log(y1) + (np.log(y2) - np.log(y1)) / (x2 - x1) * (j - x1))
    return y1 + (y2 - y1) / (x2 - x1) * (j - x1)


def hesapla(df, tol, canli_son, sol=SOL, sag=SAG, pivot_sayisi=PIVOT_SAYISI,
            min_aralik=MIN_ARALIK, min_fark=MIN_FARK, max_cizgi=MAX_CIZGI, onay=ONAY):
    H = df["High"].values; L = df["Low"].values; C = df["Close"].values
    n = len(df)
    tepeler, dipler = [], []
    direncler, destekler = [], []
    olaylar = []   # kesinleşen kırılımlar: (bar, tur, cizgi, cizginin o barda değeri)

    def fiyat(c, j):
        return cizgi_fiyat(c["x1"], c["y1"], c["x2"], c["y2"], j)

    def gecerli(x1, y1, x2, y2, direnc, t):
        bas = max(x1, t - 1900)
        j = np.arange(bas, t + 1)
        seviye = cizgi_fiyat(x1, y1, x2, y2, j)
        if direnc:
            return not np.any(H[bas:t + 1] > seviye * (1 + tol) * (1 + EPS))
        return not np.any(L[bas:t + 1] < seviye * (1 - tol) * (1 - EPS))

    def ekle(liste, x1, y1, x2, y2, t):
        liste[:] = [c for c in liste if c["x1"] != x1]
        liste.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "t": t, "say": 0})
        if len(liste) > max_cizgi:
            liste.pop(0)

    def adaylar(pivotlar, yeni, x2, direnc, t):
        uzun = kisa = None
        for (x1, y1) in pivotlar[:-1]:
            if direnc:
                uygun = y1 > yeni and (x2 - x1) >= min_aralik and (y1 - yeni) / y1 * 100 >= min_fark
            else:
                uygun = y1 < yeni and (x2 - x1) >= min_aralik and (yeni - y1) / y1 * 100 >= min_fark
            if uygun and gecerli(x1, y1, x2, yeni, direnc, t):
                if uzun is None:
                    uzun = (x1, y1)
                kisa = (x1, y1)
        return uzun, kisa

    def kirilim_kontrol(liste, direnc_mi, t):
        kalan = []
        for c in liste:
            if c["t"] == t:          # oluştuğu barda sayma
                kalan.append(c)
                continue
            f = fiyat(c, t)
            disarida = C[t] > f if direnc_mi else C[t] < f
            if disarida:
                c["say"] += 1
                if c["say"] >= onay:
                    olaylar.append((t, "direnc" if direnc_mi else "destek", c, f))
                    continue         # kesin kırıldı, çizgi biter
            elif c["say"] > 0:
                c["say"] = 0         # içeri döndü, çizgi geçerliliğini korur
            kalan.append(c)
        return kalan

    for t in range(n):
        i = t - sag
        if i - sol >= 0:
            ph = H[i] > H[i - sol:i].max() and H[i] >= H[i + 1:i + sag + 1].max()
            pl = L[i] < L[i - sol:i].min() and L[i] <= L[i + 1:i + sag + 1].min()

            if ph:
                tepeler.append((i, H[i])); tepeler = tepeler[-pivot_sayisi:]
                if len(tepeler) >= 2:
                    uzun, kisa = adaylar(tepeler, H[i], i, True, t)
                    if uzun:
                        ekle(direncler, uzun[0], uzun[1], i, H[i], t)
                    if KISA_CIZGI and kisa and kisa != uzun:
                        ekle(direncler, kisa[0], kisa[1], i, H[i], t)

            if pl:
                dipler.append((i, L[i])); dipler = dipler[-pivot_sayisi:]
                if len(dipler) >= 2:
                    uzun, kisa = adaylar(dipler, L[i], i, False, t)
                    if uzun:
                        ekle(destekler, uzun[0], uzun[1], i, L[i], t)
                    if KISA_CIZGI and kisa and kisa != uzun:
                        ekle(destekler, kisa[0], kisa[1], i, L[i], t)

        # canlı (kapanmamış) son mumu sayma
        if not (canli_son and t == n - 1):
            direncler = kirilim_kontrol(direncler, True, t)
            destekler = kirilim_kontrol(destekler, False, t)

    # onay bekleyenler: son kapanışta çizginin ötesinde olup henüz kesinleşmemiş çizgiler
    bekleyen = []
    son = n - 1
    for liste, direnc_mi in ((direncler, True), (destekler, False)):
        for c in liste:
            f = fiyat(c, son)
            if canli_son:
                disarida_simdi = C[son] > f if direnc_mi else C[son] < f
                say = c["say"] + 1 if disarida_simdi else 0
            else:
                say = c["say"]
            if say > 0:
                bekleyen.append((son, "direnc" if direnc_mi else "destek", c, f, say))

    return direncler, destekler, olaylar, bekleyen


def bugunku(df, c):
    return float(cizgi_fiyat(c["x1"], c["y1"], c["x2"], c["y2"], len(df) - 1))


def ayar_adi(adlar):
    return "ikisi" if len(adlar) > 1 else next(iter(adlar))


def birlestir(listeler):
    """{"siki": [cizgi...], "esnek": [...]} -> [(cizgi, {ayarlar})] (aynı çizgi tek sayılır)"""
    harita = {}
    for ad, cizgiler in listeler.items():
        for c in cizgiler:
            k = (c["x1"], c["x2"])
            if k in harita:
                harita[k][1].add(ad)
            else:
                harita[k] = [c, {ad}]
    return list(harita.values())


def olaylari_birlestir(listeler):
    harita = {}
    for ad, olaylar in listeler.items():
        for (t, tur, c, seviye) in olaylar:
            k = (t, tur, c["x1"], c["x2"])
            if k in harita:
                harita[k][4].add(ad)
            else:
                harita[k] = [t, tur, c, seviye, {ad}]
    return list(harita.values())


def bekleyenleri_birlestir(listeler):
    harita = {}
    for ad, liste in listeler.items():
        for (t, tur, c, seviye, say) in liste:
            k = (tur, c["x1"], c["x2"])
            if k in harita:
                harita[k][4].add(ad)
            else:
                harita[k] = [t, tur, c, seviye, {ad}, say]
    return list(harita.values())


def cizgi_bilgisi(df, c, adlar):
    return {
        "ayar": ayar_adi(adlar),
        "bas": str(df.index[c["x1"]].date()),
        "bas_fiyat": round(float(c["y1"]), 2),
        "bit": str(df.index[c["x2"]].date()),
        "bit_fiyat": round(float(c["y2"]), 2),
        "bugun": round(float(bugunku(df, c)), 2),
        "kesik": c["say"] > 0,
    }


def canli_mi(v):
    """Son mum bugünün, borsa henüz kapanmamış (veya kapanış verisi henüz oturmamış) mu?"""
    return (v.index[-1].date() == SIMDI.date() and SIMDI.weekday() < 5 and SIMDI.time() < dtime(18, 20))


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
        canli = canli_mi(v)
        D, S, O, B = {}, {}, {}, {}
        for ad, tol in TOLERANSLAR.items():
            d, s, o, b = hesapla(v, tol, canli)
            D[ad], S[ad], O[ad], B[ad] = d, s, o, b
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
                    "cizgi_bas": str(v.index[c["x1"]].date()),
                    "cizgi_bit": str(v.index[c["x2"]].date()),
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

        bekleyen = []
        for (t, tur, c, seviye, adlar, say) in bekleyenleri_birlestir(B):
            bekleyen.append({
                "ayar": ayar_adi(adlar),
                "tur": tur,
                "tarih": str(v.index[t].date()),
                "kapanis": round(float(v["Close"].iloc[t]), 2),
                "seviye": round(float(seviye), 2),
                "cizgi_bas": str(v.index[c["x1"]].date()),
                "cizgi_bit": str(v.index[c["x2"]].date()),
                "onay": int(say),
                "gerekli": ONAY,
                "canli": bool(canli),
            })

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
            "bekleyen": bekleyen,
        })
    except Exception as e:
        print(sembol, "hata:", e)
        sonuc.append({"hisse": sembol, "hata": str(e), "kirilimlar": eski_k})
    time.sleep(0.5)

cikti = {"guncelleme": SIMDI_STR, "olcek": "logaritmik" if LOG_HESAP else "dogrusal", "hisseler": sonuc}
with open("veri.json", "w", encoding="utf-8") as f:
    json.dump(cikti, f, ensure_ascii=False, indent=1)
print(len(sonuc), "hisse yazıldı")
