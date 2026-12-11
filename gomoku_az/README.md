# AlphaZero na gomoku 15x15 freestyle (bez znalosti hry)

Postavené na vetve `Gom2026` z [hzyhhzy/KataGomo](https://github.com/hzyhhzy/KataGomo), commit `4f4b7da`.
Všetky zmeny: porovnanie vetiev `Gom2026...gomoku-az`, každá v samostatnom commite.

## Stav

- Hotové: engine pozná len pravidlá (`PURE_RULES_ONLY` v `cpp/core/config.h`), žiadny pas,
  self-play z prázdnej dosky, tréningová slučka s časovým limitom, zápasy.
- Ešte nie: KataGo vylepšenia ako prepínače a základ „klasický AlphaZero“.
  Predvolené KataGo vylepšenia sú teraz **zapnuté**.

## Kompilácia (Linux, NVIDIA)

Potrebné: cmake, CUDA toolkit, cuDNN 8.9, zlib, libzip
(overené: CUDA 12.8, cuDNN 8.9.7, gcc 13.3, RTX 2080 Ti).

    mkdir -p cpp/build && cd cpp/build
    cmake .. -DUSE_BACKEND=CUDA -DUSE_AVX2=1 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
    make -j

`CMAKE_CUDA_ARCHITECTURES=75` platí pre RTX 20xx; pre inú kartu zmeniť.

## Použitie (z koreňa repozitára, v Pythone s PyTorch, numpy, psutil, packaging, sgfmill)

    python gomoku_az/run.py runs/test1 --hours 0.33 --model b6c96
    python gomoku_az/match.py runs/m1 A/model.bin.gz B/model.bin.gz
    python gomoku_az/check_pure_rules.py runs/test1/selfplay

Ak je engine alebo CUDA knižnice inde: premenné `KATAGO_ENGINE` a `KATAGO_LIBS`.

## Namerané na RTX 2080 Ti (krátke behy, orientačne)

| sieť | vyhodnotenia siete za sekundu (self-play) |
|---|---|
| b6c96 | ~49 000 |
| b10c128 | ~26 000 |
