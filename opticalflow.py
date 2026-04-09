#!/usr/bin/env python3
"""
LAB4: Optical Flow
Gotowe rozwiązanie (bez licznika punktów)
"""

import argparse
import sys

import cv2
import numpy as np


# ============================================================
# Wczytanie pliku wideo
# ============================================================

def wczytaj_wideo(sciezka_wideo: str):
    cap = cv2.VideoCapture(sciezka_wideo)

    if not cap.isOpened():
        print(f"BŁĄD: Nie można otworzyć pliku wideo: {sciezka_wideo}", file=sys.stderr)
        sys.exit(1)

    return cap


# ============================================================
# Wykrywanie punktów
# ============================================================

def wykryj_punkty(obraz_szary: np.ndarray):
    feature_params = dict(
        maxCorners=100,
        qualityLevel=0.3,
        minDistance=7,
        blockSize=7
    )

    punkty = cv2.goodFeaturesToTrack(
        obraz_szary,
        mask=None,
        **feature_params
    )

    return punkty


# ============================================================
# Śledzenie punktów
# ============================================================

def sledz_punkty(poprzedni_obraz, biezacy_obraz, poprzednie_punkty):
    lk_params = dict(
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
    )

    nowe_punkty, status, blad = cv2.calcOpticalFlowPyrLK(
        poprzedni_obraz,
        biezacy_obraz,
        poprzednie_punkty,
        None,
        **lk_params
    )

    return nowe_punkty, status, blad


# ============================================================
# Rysowanie punktów
# ============================================================

def rysuj_punkty(obraz, punkty):
    for p in punkty:
        x, y = p.ravel()
        cv2.circle(obraz, (int(x), int(y)), 5, (0, 255, 0), -1)

    return obraz


# ============================================================
# Rysowanie trajektorii
# ============================================================

def rysuj_trajektorie(maska, stare_punkty, nowe_punkty):
    for (stary, nowy) in zip(stare_punkty, nowe_punkty):
        x_old, y_old = stary.ravel()
        x_new, y_new = nowy.ravel()

        cv2.line(
            maska,
            (int(x_old), int(y_old)),
            (int(x_new), int(y_new)),
            (0, 0, 255),
            2
        )

    return maska


# ============================================================
# Główna pętla
# ============================================================

def przetwarzaj_wideo(sciezka_wideo: str):

    cap = wczytaj_wideo(sciezka_wideo)

    poprawnie, pierwsza_klatka = cap.read()
    if not poprawnie:
        print("BŁĄD: Nie można odczytać pierwszej klatki", file=sys.stderr)
        return

    poprzedni_szary = cv2.cvtColor(pierwsza_klatka, cv2.COLOR_BGR2GRAY)
    poprzednie_punkty = wykryj_punkty(poprzedni_szary)

    maska_trajektorii = np.zeros_like(pierwsza_klatka)

    while True:
        poprawnie, klatka = cap.read()
        if not poprawnie:
            break

        biezacy_szary = cv2.cvtColor(klatka, cv2.COLOR_BGR2GRAY)

        nowe_punkty, status, blad = sledz_punkty(
            poprzedni_szary,
            biezacy_szary,
            poprzednie_punkty
        )

        if nowe_punkty is None:
            break

        dobre_nowe = nowe_punkty[status == 1]
        dobre_stare = poprzednie_punkty[status == 1]

        if len(dobre_nowe) == 0:
            print("Brak punktów - ponowne wykrywanie")
            poprzednie_punkty = wykryj_punkty(biezacy_szary)
            poprzedni_szary = biezacy_szary.copy()
            continue

        dobre_nowe = dobre_nowe.reshape(-1, 1, 2)
        dobre_stare = dobre_stare.reshape(-1, 1, 2)

        maska_trajektorii = rysuj_trajektorie(
            maska_trajektorii,
            dobre_stare,
            dobre_nowe
        )

        wynik = rysuj_punkty(klatka.copy(), dobre_nowe)
        wynik = cv2.add(wynik, maska_trajektorii)

        cv2.imshow("Optical Flow - sledzenie punktow", wynik)

        klawisz = cv2.waitKey(30) & 0xFF
        if klawisz in (ord("q"), 27):
            break

        poprzedni_szary = biezacy_szary.copy()
        poprzednie_punkty = dobre_nowe

    cap.release()
    cv2.destroyAllWindows()


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="LAB4 - Optical Flow")
    parser.add_argument("--video", required=True, help="Ścieżka do pliku wideo")

    args = parser.parse_args()

    przetwarzaj_wideo(args.video)


if __name__ == "__main__":
    main()