import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import borsapy as bp

# --- AYARLAR (TradingView'deki değerlerin aynısı) ---
SOL, SAG = 3, 3
PIVOT_SAYISI = 25
MIN_ARALIK = 10
MIN_FARK = 2.0
TOL = 0.006
MAX_CIZGI = 3

HISSELER = ["ASELS", "GARAN", "AEFES", "ENKAI", "TUPRS",
            "FROTO", "BIMAS", "THYAO", "EREGL", "AKBNK"]


def hesapla(df, sol=SOL, sag=SAG, pivot_sayisi=PIVOT_SAYISI, min_aralik=MIN_ARALIK,
            min_fark=MIN_FARK, tol=TOL, max_cizgi=MAX_CIZGI):
    H = df["High"].values; L = df["Low"].values; C = df["Close"].values
    n = len(df)
    tepeler, dipler = [], []
    direncler, destekler = [], []

    def fiyat(c, j):
        return c[1] + (c[3] - c[1]) / (c[2] - c[0]) * (j - c[0])

    def gecerli(x1, y1, x2, y2, direnc, t):
        e = (y2 - y1) / (x2 - x1)
        bas = max(x1, t - 1900)
        j = np.arange(bas, t + 1)
        seviye = y1 + e * (j - x1)
        if direnc:
            return not np.any(H[bas:t + 1] > seviye * (1 + tol))
        return not np.any(L[bas:t + 1] < seviye * (1 - tol))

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
                            sec = (x1, y1, i, H[i]); break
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
                            sec = (x1, y1, i, L[i]); break
                    if sec:
                        destekler = [c for c in destekler if c[0] != sec[0]]
                        destekler.append(sec)
                        if len(destekler) > max_cizgi:
                            destekler.pop(0)

        direncler = [c for c in direncler if not C[t] > fiyat(c, t)]
        destekler = [c for c in destekler if not C[t] < fiyat(c, t)]

    return direncler, destekler


def bugunku(df, c):
    son = len(df) - 1
    return c[1] + (c[3] - c[1]) / (c[2] - c[0]) * (son - c[0])


def cizgi_bilgisi(df, c):
    return {
        "bas": str(df.index[c[0]].date()),
        "bas_fiyat": round(float(c[1]), 2),
        "bit": str(df.index[c[2]].date()),
        "bit_fiyat": round(float(c[3]), 2),
        "bugun": round(float(bugunku(df, c)), 2),
    }


sonuc = []
for sembol in HISSELER:
    try:
        v = bp.Ticker(sembol).history(period="5y", interval="1d")
        v = v[["High", "Low", "Close"]].dropna()
        d, s = hesapla(v)
        kapanis = float(v["Close"].iloc[-1])
        dr = [cizgi_bilgisi(v, c) for c in d]
        ds = [cizgi_bilgisi(v, c) for c in s]
        yd = min((x["bugun"] for x in dr), default=None)
        ys = max((x["bugun"] for x in ds), default=None)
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
        })
    except Exception as e:
        print(sembol, "hata:", e)
        sonuc.append({"hisse": sembol, "hata": str(e)})
    time.sleep(0.5)

cikti = {
    "guncelleme": datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%d.%m.%Y %H:%M"),
    "hisseler": sonuc,
}
with open("veri.json", "w", encoding="utf-8") as f:
    json.dump(cikti, f, ensure_ascii=False, indent=1)
print(len(sonuc), "hisse yazıldı")
