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
Samotný TCMalloc pamäť neustálil (RSS rástlo stále asi o 4 GB za hodinu), ďalšie príčiny sú nižšie.

## Pamäť self-play

Self-play drží naraz 512 rozohraných hier. Pamäť jeho procesu rástla bez konca, kým sa nenašli tieto príčiny
(každá oprava je samostatný commit):

| príčina | koľko | oprava |
|---|---|---|
| glibc malloc pri veľa vláknach fragmentuje pamäť | RSS +17 GB za hodinu | TCMalloc (vyššie) |
| každá hra si robí tabuľku uzlov so 65 536 úlomkami | 8 MB na hru, pri 512 hrách naraz 4 GB | 256 úlomkov (`nodeTableShardsPowerOfTwo`), jedno vlákno na hru na nič nečaká |
| tabuľka VCF solvera sa zapíše celá hneď pri štarte, hoci pri `PURE_RULES_ONLY` solver nikdy nebeží | 768 MB v každom procese | 2^10 položiek |
| `Search::makeMove` nemazal starý koreň stromu; koreň nie je v tabuľke uzlov, takže čistenie po posune stromu ho nevidí | pár KB na ťah; v behu kg1 (512 hier) asi 4,9 GB za hodinu | `delete oldRootNode` (KataGo master ho maže tiež) |
| nepoužitá vedľajšia pozícia `sp2` sa nemazala | zanedbateľné | `delete sp2` |

Cache vyhodnotení siete (`--nn-cache`) nerastie bez konca: keď je plná, má 0,55 až 0,6 GB na načítanú sieť
a pri výmene siete sa uvoľní.

Test `memtest.sh` (64 hier, sieť sa mení každú minútu, 14 minút; prvé 2 minúty sa nerátajú):

| engine | `in_use` v 3 oknách po 4 minúty | rast `in_use` | RSS |
|---|---|---|---|
| bez opráv | 1,59, 1,69, 1,77 GB | 0,35 MB/s (1,3 GB za hodinu) | 1,9 až 2,1 GB, rastie |
| s opravami | 0,72, 0,72, 0,72 GB | 0 | 1,03 GB, stále |

Vzorky haldy ukazujú, prečo: bez opráv rástli štyri miesta v kóde, všetky patria koreňovému uzlu
(`maybeAddPolicyNoiseAndTemp` +91 MB, `tryExpandingChildrenCapacityAssumeFull` +79 MB, `initializeChildren` +12 MB,
`beginSearch` +12 MB medzi 6. a 14. minútou); s opravami nerastie žiadne miesto o viac než 1 MB a všetka živá
pamäť je v 6. aj 14. minúte 0,67 GB.

### Ako sa pamäť meria

Všetko sú knižnice načítané cez `LD_PRELOAD`, engine sa nemení.

- `memlog.c`: každých `MEMLOG_PERIOD` sekúnd (30) zapíše do `MEMLOG_FILE` RSS a to, čo drží TCMalloc. `in_use` je
  pamäť, ktorú program naozaj používa, ostatné stĺpce sú voľná pamäť, ktorú TCMalloc ešte drží. `MEMLOG_RELEASE=60`
  ju každú minútu vráti systému. `run.py` knižnicu načíta, ak je `SELFPLAY_PRELOAD=/cesta/memlog.so`; výstup je
  `RUN/logs/tcmalloc.csv`.

      gcc -O2 -shared -fPIC -o memlog.so gomoku_az/memlog.c -I$GPERF/include -L$LIB -ltcmalloc_minimal -lpthread

- `memheap.cpp` a `memheap.py` ukážu, z čoho pamäť je. TCMalloc vie vzorkovať alokácie (jeden blok z každých
  `TCMALLOC_SAMPLE_PARAMETER` bajtov) a pamätať si, kto ich alokoval; `memheap.so` ich každé 2 minúty zapíše do súboru.
  `memheap.py` z dvoch súborov vypíše miesta v kóde, ktorých živá pamäť medzi nimi najviac narástla (tam je únik;
  cache, ktorá sa ešte plní, tam tiež bude, ale prestane rásť). V `libtcmalloc_minimal` je vzorkovanie vypnuté,
  preto treba pred ňu dať plnú `libtcmalloc.so` aj s `libunwind.so.8` pod menom `libtcmalloc_minimal.so.4`
  (adresár `FULL_TCMALLOC_DIR` v `memtest.sh`).

      g++ -O2 -shared -fPIC -o memheap.so gomoku_az/memheap.cpp -I$GPERF/include -L$LIB -ltcmalloc_minimal -lpthread -Wl,-rpath,$LIB
      python gomoku_az/memheap.py cpp/build/katago RUN/heap/s.840.heap RUN/heap/s.360.heap --top 15

- `memtest.sh` spustí len engine, s 64 hrami namiesto 512 a so zmenou siete každú minútu ako pri tréningu, a zapisuje
  `tcmalloc.csv` aj vzorky haldy. Za 15 minút ukáže to, čo skutočný beh ukáže za hodiny, a dá sa pustiť vedľa tréningu
  (beží s `nice`, ale GPU zdieľa, takže tréning o chvíľu spomalí):

      KATAGO_LIBS=... MEMLOG_SO=.../memlog.so MEMHEAP_SO=.../memheap.so FULL_TCMALLOC_DIR=.../libfull \
        bash gomoku_az/memtest.sh cpp/build/katago runs/kg1 runs/memtest 15 60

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
