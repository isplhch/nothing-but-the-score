# Nothing but the Score

Code and measurements for "Nothing but the Score: Policy-Blind Delegated Computation for Zero-Trust Edge".

L-DP (on KLMM) and HA-DP (on BJK, ePrint 2015/672) are implemented in Java with JPBC 2.0.0 and the MNT224
curve, including BlindIssue and the optional integrity tag. The Python scripts compute the statistics and
draw the figures and tables.

## Requirements

bash, python3 (3.9 or later, with venv) and JDK 11 or later. If no JDK is found, `run.sh` downloads
Temurin 21 into `.jdk/`. Everything a run creates stays in this directory.

## Usage

```
./run.sh selftest   # compile and run the correctness checks (1-2 min)
./run.sh paper      # figures and tables from reference_results/ (1-2 min, no Java)
./run.sh full       # all measurements (about 2.4 h on an i9-11900K)
./run.sh quick      # short run with small n
./run.sh lfw        # LFW face verification (needs internet and PyTorch; 10-30 min)
./run.sh edge       # client operations only, e.g. on an ARM board
./run.sh analyze <results_dir> <figures_dir>
./run.sh clean
```

Raw results go to `results/<mode>/`, figures and tables to `figures/<mode>/`. Set `JAVA_XMX=8g` for a
larger heap.

`reference_results/` holds the raw measurements reported in the paper (i9-11900K, 32 GB RAM, Ubuntu on
WSL2, Java 21).

## Third-party code

`lib/` contains the unmodified JPBC 2.0.0 jars (github.com/emilianobonassi/jpbc, LGPL-3.0, see
`lib/LICENSE-JPBC-LGPL-3.0.txt`); `params/d224.properties` is the JPBC curve file.
