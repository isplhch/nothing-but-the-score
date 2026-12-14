#!/usr/bin/env bash
# Experiments for "Nothing but the Score"; see README.md.
# Everything a run creates (JDK, venvs, caches, results) stays in this directory.
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
MODE="${1:-quick}"

export TMPDIR="$HERE/.cache/tmp"; mkdir -p "$TMPDIR"
export PIP_CACHE_DIR="$HERE/.cache/pip"
export MPLCONFIGDIR="$HERE/.cache/mpl"
export XDG_CACHE_HOME="$HERE/.cache/xdg"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HERE/.cache/home" logs

if [[ "$MODE" == "clean" ]]; then rm -rf build .venv .venv-fr .cache logs; echo "cleaned"; exit 0; fi

# JDK (measuring modes only)
NEED_JAVA=1
case "$MODE" in analyze|paper|lfw|fr) NEED_JAVA=0;; esac
find_javac() {
  if [[ -x "$HERE/.jdk/current/bin/javac" ]]; then echo "$HERE/.jdk/current/bin"; return; fi
  if command -v javac >/dev/null 2>&1; then
    local v; v=$(javac -version 2>&1 | grep -Eo '[0-9]+' | head -1)
    if [[ -n "$v" && "$v" -ge 11 ]]; then dirname "$(command -v javac)"; return; fi
  fi
  echo ""
}
JBIN=""
[[ $NEED_JAVA -eq 1 ]] && JBIN="$(find_javac)"
if [[ $NEED_JAVA -eq 1 && -z "$JBIN" ]]; then
  os=$(uname -s); arch=$(uname -m)
  case "$os" in Linux) aos=linux;; Darwin) aos=mac;; *) echo "No JDK >= 11 found; install one (e.g. Temurin 21)"; exit 1;; esac
  case "$arch" in x86_64|amd64) aarch=x64;; aarch64|arm64) aarch=aarch64;; *) echo "unsupported arch $arch"; exit 1;; esac
  url="https://api.adoptium.net/v3/binary/latest/21/ga/${aos}/${aarch}/jdk/hotspot/normal/eclipse"
  echo "[run] no JDK >= 11 on PATH: fetching Temurin 21 into ./.jdk (one time) from $url"
  mkdir -p .jdk && cd .jdk
  if command -v curl >/dev/null; then curl -fsSL -o jdk.tgz "$url"; else wget -qO jdk.tgz "$url"; fi || { echo "JDK download failed"; exit 1; }
  tar xzf jdk.tgz && rm jdk.tgz
  d=$(find . -maxdepth 1 -type d -name 'jdk*' | head -1)
  if [[ -d "$d/Contents/Home" ]]; then ln -sfn "$d/Contents/Home" current; else ln -sfn "$d" current; fi
  cd "$HERE"
  JBIN="$HERE/.jdk/current/bin"
fi
CP="build:lib/jpbc-api-2.0.0.jar:lib/jpbc-plaf-2.0.0.jar"
XMX="${JAVA_XMX:-4g}"
JAVA=("$JBIN/java" "-Xmx$XMX" "-Duser.home=$HERE/.cache/home" "-Djava.io.tmpdir=$TMPDIR"
      "-Djava.util.prefs.userRoot=$HERE/.cache/home/prefs" -cp "$CP" nbts.Bench)

if [[ $NEED_JAVA -eq 1 ]]; then
  echo "[run] compiling with $JBIN/javac"
  mkdir -p build
  "$JBIN/javac" -nowarn -d build -cp "lib/jpbc-api-2.0.0.jar:lib/jpbc-plaf-2.0.0.jar" src/nbts/*.java || { echo "compile failed"; exit 1; }
fi

# Python
setup_venv() {
  if [[ ! -x .venv/bin/python ]]; then
    echo "[run] creating Python venv in ./.venv"
    python3 -m venv .venv || { echo "python3 -m venv failed (install python3-venv)"; return 1; }
    .venv/bin/python -m pip install -q --upgrade pip
    .venv/bin/python -m pip install -q -r py/requirements.txt || return 1
  fi
}

analyze() {   # $1 results dir, $2 figures dir
  setup_venv && .venv/bin/python py/analyze.py "$1" "$2" | tee "$1/analyze.log"
}

setup_venv_fr() {   # separate venv for lfw (PyTorch)
  if [[ ! -x .venv-fr/bin/python ]]; then
    echo "[run] creating Python venv in ./.venv-fr (PyTorch, scikit-learn, facenet-pytorch)"
    python3 -m venv .venv-fr || { echo "python3 -m venv failed (install python3-venv)"; return 1; }
    .venv-fr/bin/python -m pip install -q --upgrade pip
    .venv-fr/bin/python -m pip install -q -r py/requirements-fr.txt || { rm -rf .venv-fr; return 1; }
    # facenet-pytorch pins an old torch; install it without deps
    .venv-fr/bin/python -m pip install -q --no-deps facenet-pytorch==2.6.0 || { rm -rf .venv-fr; return 1; }
  fi
}

quant() {     # $1 = quick or full
  echo "[run] === quant $1 ==="
  if setup_venv && .venv/bin/python py/quant.py "$RES" "$1"; then :; else echo "[run] !! quant failed"; FAILED+=("quant"); fi
}

j() {         # run one experiment; on failure, note it and go on
  local name="$1"; shift
  echo "[run] === $name $* ==="
  "${JAVA[@]}" "$name" --out "$RES" "$@" 2>&1 | { grep -v '^Picked up' || true; }
  local rc=${PIPESTATUS[0]}
  if [[ $rc -ne 0 ]]; then echo "[run] !! $name exited with status $rc"; FAILED+=("$name"); fi
}

FAILED=()
case "$MODE" in
  analyze)
    analyze "${2:?results dir}" "${3:?figures dir}"; exit $?;;
  paper)
    RES="results/reference"; FIG="figures/reference"; mkdir -p "$RES" "$FIG"
    cp reference_results/*.csv reference_results/*.json "$RES"/
    analyze "$RES" "$FIG" > "logs/run_paper.log" 2>&1 || { tail -20 "logs/run_paper.log"; exit 1; }
    grep '^!!' "logs/run_paper.log" || true
    echo "[run] figures and tables in $FIG";;
  selftest)
    RES="results/selftest"; mkdir -p "$RES"
    j selftest 2>&1 | tee "logs/run_selftest.log";;
  quick)
    RES="results/quick"; FIG="figures/quick"; mkdir -p "$RES" "$FIG"
    {
      j selftest
      [[ ${#FAILED[@]} -gt 0 ]] && { echo "selftest failed - stopping"; exit 1; }
      j micro     --iters 100 --warmup 20
      j proto     --ns 16,32,64 --reps 2 --reps_baseline 1
      j retrieve  --ns 16,64,256 --reps 20 --logR 8,12,16,20
      j parallel  --ns 16,64 --threads 1,2,max --reps 1
      j scale     --ns 16 --N 1,10,50 --Q 1,4,16 --reps 1
      j e2e       --ns 16,32,64 --reps 3 --tail_reps 100 --tail_max_n 16 --owd 0,7.5 --naive_max_n 32
      j sizes
      j integrity --n 16 --reps 3 --trials 10 --n_detect 8
      j blindissue --ns 16,32 --threads max --reps 1
      quant quick
      analyze "$RES" "$FIG"
    } 2>&1 | tee "logs/run_quick.log";;
  full)
    RES="results/full"; FIG="figures/full"; mkdir -p "$RES" "$FIG"
    {
      j selftest
      [[ ${#FAILED[@]} -gt 0 ]] && { echo "selftest failed - stopping"; exit 1; }
      j micro     --iters 1000 --warmup 50
      j proto     --ns 16,32,64,128,256,512 --reps 5 --reps_baseline 3
      j retrieve  --ns 16,32,64,128,256,512 --reps 200 --logR 8,10,12,14,16,18,20,22,24
      j parallel  --ns 16,64,256,512 --threads 1,2,4,8,16,max --reps 3
      j scale     --ns 16,64 --N 1,10,100,1000 --Q 1,4,16,64 --reps 3
      j e2e       --ns 16,32,64,128,256,512 --reps 10 --tail_reps 200 --tail_max_n 32 --owd 0,2.5,7.5 --jitter 0.5 --naive_max_n 64
      j sizes
      j integrity --n 64 --reps 10 --trials 50 --n_detect 16
      j blindissue --ns 16,32,64,128,256,512 --threads 1,max --reps 3 --reps_single 1 --single_thread_max_n 128
      quant full
      analyze "$RES" "$FIG"
    } 2>&1 | tee "logs/run_full.log";;
  lfw)
    RES="results/full"; FIG="figures/full"; mkdir -p "$RES" "$FIG" data
    {
      setup_venv_fr || { echo "[run] could not build .venv-fr"; exit 1; }
      export TORCH_HOME="$HERE/data/torch" SCIKIT_LEARN_DATA="$HERE/data/sklearn"
      .venv-fr/bin/python py/lfw_embed.py "$HERE" ${2:+--limit "$2"} || exit 1
      setup_venv && .venv/bin/python py/quant.py "$RES" fr data/lfw_pairs_facenet.npz lfw_facenet512
      [[ -f "$RES/micro.csv" ]] && analyze "$RES" "$FIG"
    } 2>&1 | tee "logs/run_lfw.log";;
  fr)
    RES="results/full"; FIG="figures/full"; mkdir -p "$RES" "$FIG"
    {
      setup_venv && .venv/bin/python py/quant.py "$RES" fr "${2:?pairs.npz}" "${3:-}"
      [[ -f "$RES/micro.csv" ]] && analyze "$RES" "$FIG"
    } 2>&1 | tee "logs/run_fr.log";;
  edge)
    host=$(hostname -s 2>/dev/null || echo edge)
    RES="results/edge_${host}"; FIG="figures/edge_${host}"; mkdir -p "$RES" "$FIG"
    {
      j selftest
      j micro --iters 200 --warmup 20
      j edge  --reps 100 --tag "$host"
    } 2>&1 | tee "logs/run_edge_${host}.log"
    echo "[run] to use these timings: copy $RES/edge_${host}.csv to results/full/ and run ./run.sh analyze results/full figures/full";;
  *)
    echo "usage: ./run.sh {selftest|paper|quick|full|lfw [K]|fr <pairs.npz> [label]|edge|analyze <res> <fig>|clean}"; exit 2;;
esac
echo "[run] finished mode=$MODE; results in ${RES:-}, figures in ${FIG:-}"
