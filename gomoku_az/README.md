# AlphaZero na gomoku 15x15 freestyle (bez znalosti hry)

Postavené na vetve `Gom2026` z [hzyhhzy/KataGomo](https://github.com/hzyhhzy/KataGomo), commit `4f4b7da`.
Všetky zmeny: porovnanie vetiev `Gom2026...gomoku-az`, každá v samostatnom commite.

## Stav

- Engine pozná len pravidlá (`PURE_RULES_ONLY` v `cpp/core/config.h`), žiadny pas, self-play z prázdnej dosky.
- KataGo vylepšenia sú prepínače (`gomoku_az/features.py`). Predvolený je základ `az`: všetky vypnuté.
- Ešte nie: dlhé tréningy a porovnania jednotlivých prepínačov.

## Prepínače

Predvoľba `az` = všetko vypnuté. Predvoľba `katagomo` = stĺpec nižšie.
Zapnuté v oboch: augmentácia symetriami a hodnota výhra/prehra/remíza (č. 25).

| č. | prepínač | v `katagomo` | čo to je |
|---|---|---|---|
| 1 | `playout-cap` | vyp. | náhodný počet playoutov (playout cap randomization) |
| 2 | `forced-playouts` | zap. | vynútené playouty + orezanie policy cieľa |
| 3 | `policy-surprise` | zap. | váženie vzoriek podľa prekvapenia policy |
| 4 | `value-surprise` | zap. | váženie vzoriek podľa prekvapenia hodnoty |
| 5 | `reduce-visits` | zap. | menej návštev v rozhodnutých pozíciách |
| 6 | `asym-playouts` | zap. | hry s nerovnakým počtom návštev |
| 7 | `policy-init` | zap. | prvé ťahy hry priamo z policy |
| 8 | `side-positions` | zap. | vedľajšie pozície mimo hlavnej hry |
| 9 | `shaped-noise` | zap. | tvarovaný Dirichletov šum |
| 10 | `root-temperature` | zap. | teplota policy v koreni |
| 11 | `policy-temperature` | zap. | teplota policy vo všetkých uzloch |
| 12 | `root-symmetries` | zap. | policy v koreni spriemerovaná cez symetrie |
| 13 | `fpu` | zap. | FPU redukcia (vyp.: nenavštívený ťah má hodnotu rodiča) |
| 14 | `value-weighting` | zap. | menšia váha zlým podstromom |
| 15 | `graph-search` | zap. | grafové prehľadávanie (transpozície) |
| 16 | `lcb` | zap. | výber ťahu podľa LCB |
| 17 | `dynamic-cpuct` | vyp. | cpuct podľa rozptylu hodnoty |
| 18 | `subtree-bias` | vyp. | korekcia odchýlky podstromu |
| 19 | `noise-pruning` | vyp. | noise pruning v spätnom šírení |
| 21 | `opponent-policy` | zap. | cieľ: odpoveď súpera |
| 22 | `soft-policy` | zap. | mäkký policy cieľ |
| 23 | `td-value` | zap. | krátkodobé (TD) ciele hodnoty |
| 24 | `future-position` | zap. | cieľ: budúca pozícia na doske |
| 27 | `global-pooling` | zap. | globálny pooling v kmeni a policy hlave |
| 28 | `fixup` | zap. | fixup namiesto batch normu |
| 30 | `fson-mish` | vyp. | fixné škálovanie + jeden batch norm, mish (nahrádza voľbu č. 28) |
| 31 | `swa` | zap. | export priemeru váh (SWA) |
| 32 | `lookahead` | zap. | lookahead optimalizátor |
| 33 | `growing-window` | zap. | rastúce okno dát (vyp.: posledných `--window` riadkov) |

Nedostupné alebo bez prepínača:

- 20 (váženie podľa neistoty) a 26 (optimistická policy): potrebujú výstup, ktorý sa z gomoku dát netrénuje.
- 29 (nested bottleneck): nie je prepínač. V `python/modelconfigs.py` nie je taká sieť vo veľkosti b6c96;
  väčšiu možno zvoliť cez `--model b5c192nbt` (nevyskúšané).

Poznámky k porovnaniu:

- `--size` je `b6c96` (predvolené) alebo `b10c128`. Meno siete sa poskladá z prepínačov č. 27, 28 a 30,
  v základe `b6c96ng-bn`.
- Hodnota sieťovej hlavy sa aj v `az` priemeruje cez celú dosku (nie je to presná hlava z AlphaZero).
- Ostatné hyperparametre (cpuct, teplota výberu ťahu, 100 návštev, váha šumu 0.25, optimalizátor a rozvrh
  learning rate z KataGo) sú v oboch predvoľbách rovnaké.
- `match.py` hrá s rovnakým jednoduchým prehľadávaním pre každú sieť, nech bola trénovaná akokoľvek.

## Kompilácia (Linux, NVIDIA)

Potrebné: cmake, CUDA toolkit, cuDNN 8.9, zlib, libzip
(overené: CUDA 12.8, cuDNN 8.9.7, gcc 13.3, RTX 2080 Ti).

    mkdir -p cpp/build && cd cpp/build
    cmake .. -DUSE_BACKEND=CUDA -DUSE_AVX2=1 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
    make -j

`CMAKE_CUDA_ARCHITECTURES=75` platí pre RTX 20xx; pre inú kartu zmeniť.

## Použitie (z koreňa repozitára, v Pythone s PyTorch, numpy, psutil, packaging, sgfmill)

    python gomoku_az/run.py runs/az1 --hours 3                           # klasický AlphaZero
    python gomoku_az/run.py runs/az_soft --hours 3 --on soft-policy       # jedno vylepšenie navyše
    python gomoku_az/run.py runs/kg1 --hours 3 --preset katagomo
    python gomoku_az/features.py                                          # zoznam prepínačov

Kontrolné body a pokračovanie:

- Každých 30 minút tréningu (`--checkpoint-minutes`) sa najnovšia sieť z toho okamihu skopíruje
  do `RUN/checkpoints/00h30`, `01h00`, …
- `python gomoku_az/run.py runs/az1 --hours 4 --resume` pokračuje v behu ďalšie 4 hodiny s uloženými
  nastaveniami. Funguje aj po prerušení (reštart počítača, zrušený proces).
- Predčasné čisté ukončenie: vytvoriť súbor `RUN/STOP`.
- Spotreba pamäte sa zapisuje do `RUN/memory.csv`. Ak self-play spadne, spustí sa znova (najviac 5×),
  a ak prerastie `SELFPLAY_MAX_GB` (predvolene 20 GB), čisto sa reštartuje.
- `--nn-cache N`: cache vyhodnotení siete v self-play má 2^N položiek (predvolene 21). Mení len
  rýchlosť a pamäť, preto sa dá zadať aj pri `--resume`.
    python gomoku_az/match.py runs/m1 A/model.bin.gz B/model.bin.gz
    python gomoku_az/check_pure_rules.py runs/test1/selfplay

Ak je engine alebo CUDA knižnice inde: premenné `KATAGO_ENGINE` a `KATAGO_LIBS`.

Self-play s obyčajným glibc malloc pri veľa vláknach fragmentuje pamäť (RSS rástlo asi o 17 GB za hodinu).
Návod `Compiling.md` odporúča TCMalloc: `cmake ... -DUSE_TCMALLOC=1 -DTCMALLOC_LIB=/cesta/libtcmalloc_minimal.so`
(knižnica je napríklad v balíku gperftools z conda-forge); `libtcmalloc_minimal.so*` musí byť v `KATAGO_LIBS`.
V 30-minútovom teste rástlo RSS self-play s TCMalloc asi o 4 GB za hodinu (s glibc 17 GB), takže problém sa nevyriešil úplne, len zmiernil.

## Porovnávanie

- `match.py` — sieť proti sieti (napr. dva kontrolné body).
- `arena.py` — sieť proti ľubovoľnému súperovi, tiež bez otvorení; výsledok aj zvlášť za čierneho a bieleho:

      python gomoku_az/arena.py runs/m1 --a net:runs/az1/checkpoints/01h00/model.bin.gz --b mcts:100000
      python gomoku_az/arena.py runs/m2 --a net:MODEL --b gomocup:/cesta/rapfi --info-b timeout_turn=100

- `compare.py` — porovná kontrolné body behov: siete navzájom (každý s predchádzajúcim a so štvrtým
  predchádzajúcim, z výsledkov sa vypočíta Elo každého kontrolného bodu aj s intervalom), siete dvoch behov
  navzájom, a s MCTS alebo Rapfi. Už odohraté zápasy preskočí, takže prerušené porovnanie stačí spustiť znova:

      python gomoku_az/compare.py runs/az1 nets
      python gomoku_az/compare.py runs/kg1 nets
      python gomoku_az/compare.py runs/kg1 cross runs/az1            # kontrolné body kg1 proti kontrolným bodom az1
      python gomoku_az/compare.py runs/az1 mcts --playouts 100000
      python gomoku_az/compare.py runs/az1 rapfi --ms 10 100 --engine "/cesta/pbrain-rapfi" --only 08h00
      python gomoku_az/compare.py runs/kg1 report --with runs/az1    # oba behy na jednej škále Elo

  `cross` hrá každý kontrolný bod prvého behu proti kontrolnému bodu druhého behu z rovnakého času tréningu
  a z času o hodinu skôr a neskôr (`--shift`); zápasy sietí v rámci každého behu obe skupiny spoja do jednej škály.
  `report --with` vypíše všetky behy spolu (0 = prvý kontrolný bod prvého z nich) a rozdiely v rovnakom čase tréningu
  s intervalom (aj v `same_time.csv`). Výsledky proti MCTS a Rapfi sú v `outside.csv`.

  Elo kontrolných bodov vychádza len zo zápasov sietí medzi sebou. Sily MCTS a Rapfi sa na tú
  istú škálu dávajú až potom: ratingy kontrolných bodov zostanú, a pre každého takého súpera sa nájde jedno číslo, ktoré
  najlepšie sedí na jeho partie s kontrolnými bodmi. Elo proti MCTS nie je celkom tranzitívne (tá istá sila MCTS
  vyjde z rôznych kontrolných bodov trochu inak), takže je to len hrubá kotva. Partie sa berú ako nezávislé
  (siete hrajú bez otvorení a líšia sa len teplotou ťahov, takže opakované partie by interval zúžili zbytočne).

- `mcts:N` je `pure_mcts.cpp`: obyčajné MCTS (UCT) s náhodnými playoutmi, N playoutov na ťah, pozná len
  pravidlá. Pri 2 000 playoutoch v teste štvorku súpera nezablokoval, pri 100 000 ju zablokoval.

## Namerané na RTX 2080 Ti (krátke behy, orientačne, siete s fixup a globálnym poolingom)

| sieť | vyhodnotenia siete za sekundu (self-play) |
|---|---|
| b6c96 | ~49 000 |
| b10c128 | ~26 000 |
