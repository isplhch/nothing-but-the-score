# Nothing but the Score: Policy-Blind Delegated Computation for Zero-Trust Edge

Source code and raw measurements for the paper of the same title.

The Java code implements the two delegation protocols, L-DP (on KLMM) and HA-DP (on the full version of BJK,
IACR ePrint 2015/672, with bases of dimension 2n+4), together with BlindIssue, the complete LocalRetrieve
(G_T exponentiation and baby-step giant-step) and the optional integrity tag. It uses JPBC 2.0.0 (pure Java)
with the Type D MNT224 curve (`params/d224.properties`). The Python scripts compute the statistics and draw
every figure and LaTeX table of Section VII of the paper.

`reference_results/` holds the raw measurements of the run reported in the paper, so that the figures and
tables can be regenerated in about a minute without repeating the measurements.

```
./run.sh selftest   # 1-2 min: compile and run 162 correctness checks (run this first)
./run.sh paper      # 1-2 min: every figure and table of the paper from reference_results/
                    #   -> figures/reference (no Java needed)
./run.sh full       # all measurements (n = 16..512) -> results/full, figures/full; 2.4 h on the i9-11900K below
./run.sh lfw        # optional, after full: face verification on LFW (Table VIII); needs internet,
                    #   builds .venv-fr with PyTorch (3-5 GB), 10-30 min on CPU; `./run.sh lfw 200` = 200-pair test
./run.sh quick      # 10-20 min smoke run (small n, few repetitions)
./run.sh edge       # EC-side operations only, e.g. on an ARM board -> results/edge_<host>
./run.sh fr my_pairs.npz [label]   # FAR/FRR on your own embedding pairs (arrays emb1, emb2, issame[, fold])
./run.sh analyze results/full figures/full   # recompute statistics, figures and tables from raw samples
./run.sh clean      # remove build/, .venv/, .venv-fr/, .cache/, logs/ (keeps results/, figures/, data/)
```

## Requirements

bash, python3 (3.9 or later, with `venv`), and a JDK 11 or later for the measuring modes. If no JDK is on
`PATH`, `run.sh` downloads Temurin 21 into `./.jdk`. Everything a run creates (JDK, virtual environments, pip
and matplotlib caches, temporary files, results) stays inside this directory; Java runs with `user.home`,
`java.io.tmpdir` and the preferences root pointed inside it. Set the heap with `JAVA_XMX=8g ./run.sh full` if
needed.

## Reference results

`reference_results/` is the run reported in the paper: Intel Core i9-11900K (8 cores, 16 hardware threads),
32 GB RAM, Ubuntu under WSL2, Java 21.0.13, JPBC 2.0.0, MNT224 (see `env_*.json`). All 162 self-tests passed,
and every timed execution returned the correct score (924 protocol, 5,460 end-to-end and 352 BlindIssue
executions). `fr.csv` comes from `./run.sh lfw` on the same machine. `./run.sh paper` copies the raw samples to
`results/reference`, writes the summary of all quoted numbers to `results/reference/SUMMARY.md`, and leaves
`reference_results/` unchanged.

## Paper map

The files below, in `figures/<mode>/`, are the figures and tables of the paper (figures as `.pdf` and `.png`,
tables as LaTeX `tabular`). Timings are measured, message sizes are computed from the element encodings, and
the energy figure comes from the model whose constants are in Table IV. Highlighted table rows and columns use
the color `tabhl`, which the paper defines with `\usepackage[table]{xcolor}`.

| Paper item | Experiment (`nbts.Bench <cmd>` or script) | Output file |
|---|---|---|
| Fig. 2 (local decryption vs LocalRetrieve) | `micro`, `proto` | `fig_feasibility` |
| Table III (unit costs, s.d., 95% CI) | `micro` | `tab_micro_paper.tex` |
| Fig. 6(a) token issuance, DP | `proto`, `parallel` | `fig_proto_issue_DP` |
| Fig. 6(b) CloudEval, CP | `proto`, `parallel` | `fig_proto_eval_CP` |
| Fig. 6(c) LocalRetrieve, EC | `proto` | `fig_proto_retrieve_EC` |
| Table IV (energy-model constants) | `py/analyze.py --watts 0.15 --tx_uj_per_bit 0.15 --mcu_scale 40` (defaults) | - |
| Table V (per-query cost at n = 128) | `proto`, `blindissue`, `sizes` | `tab_cost_paper.tex` |
| Table VI (BlindIssue per token) | `blindissue` | `tab_blindissue_paper.tex` |
| Fig. 7(a) energy (model) | `proto`, `sizes` and the Table IV constants | `fig_app_energy_model` |
| Fig. 7(b) traffic of the EC (computed from the encodings) | `sizes` | `fig_app_traffic` |
| Fig. 7(c) end-to-end latency | `e2e` | `fig_app_e2e` |
| Table VII (end-to-end latency) | `e2e` | `tab_e2e_paper.tex` |
| Fig. 8(a) database size | `scale` | `fig_scale_records` |
| Fig. 8(b) concurrent queries | `scale` | `fig_scale_concurrency` |
| Fig. 8(c) threads | `parallel` | `fig_scale_threads` |
| Table VIII (LFW verification) | `./run.sh lfw` (`py/lfw_embed.py`, `py/quant.py fr`) | `tab_lfw_paper.tex` |
| Table IX (integrity tag) | `integrity` | `tab_integrity_paper.tex` |
| Numbers quoted in the text | all | `results/<mode>/SUMMARY.md`, `figures/<mode>/macros.tex` |

The complete data behind some of these tables and statements are in further files that the paper does not
print: `tab_blindissue_all.tex` (BlindIssue cost of every party, one and 16 threads), `tab_e2e_all.tex` and
`tab_e2e_tail.tex` (end-to-end latency of all configurations and delays, with tail quantiles), `tab_quant.tex`
(score error of the quantized encoding), `tab_ecmem.tex` (memory of the EC), `fig_blindissue` and
`fig_e2e_composition`. The remaining files in `figures/<mode>/` are diagnostic plots and tables, for example
LocalRetrieve as a function of the score range.

## Experiments

| Command | What it measures |
|---|---|
| `selftest` | 162 correctness checks: both protocols in all modes (fixed-base exponentiation, product pairing, multi-threading), BSGS boundaries 짹R, rejection outside the range, the CP cannot decode without z, the unblinded baseline decodes, the integrity tag (all cases), and the BlindIssue token equals the IssueToken(y) token and decrypts |
| `micro` | unit costs (1,000 iterations): exponentiations in G1, G2, G_T, pairing, product pairing, fixed-base exponentiation, G_T multiplication; parameter loading and fixed-base table construction |
| `proto` | Setup, Encrypt, BlindFactorGen, IssueToken, CloudEval, LocalRetrieve (split into G_T exponentiation and BSGS) and the non-delegated KLMM/BJK decryption, for n = 16..512 |
| `retrieve` | LocalRetrieve as a function of n (unit-norm embeddings, ? = 2^7) and of the score range R = 2^8..2^24 |
| `parallel` | IssueToken and CloudEval as a function of the number of threads |
| `scale` | one query over N = 1..1000 records; Q = 1..64 concurrent queries (CP latency p50/p95, throughput), at n = 16 and 64 |
| `e2e` | end-to-end latency EC -> DP -> CP -> EC over TCP with 0, 2.5 and 7.5 ms one-way delay per hop; configurations `naive-1t` (one thread, direct issuance), `opt-maxT` (all threads, direct issuance) and `opt-maxT-blind` (all threads, BlindIssue); 200 queries per cell for n <= 32 |
| `sizes` | message sizes per party and route; EC memory |
| `integrity` | cost of the integrity tag; acceptance of substituted, inverted, squared, replayed (same z / fresh z), tampered-ciphertext and random results, with and without the tag |
| `blindissue` | BlindIssue per token: CP mask encryption, DP homomorphic masking (offline), CP pre-computation, EC masking, DP online issuance vs IssueToken, CP unmasking; one thread and all threads |
| `edge` | EC-only operations (BlindFactorGen, LocalRetrieve) for a client device |
| `py/quant.py` | score error of the quantized encoding for n = 16..512, ? = 2^5..2^8, cosine 0..1; check that every score lies in [-R, R] |
| `py/quant.py fr` | EER, FRR at FAR = 1e-2 and 1e-3, and 10-fold accuracy of the floating-point vs quantized matcher, and the decisions that change at the floating-point thresholds |

## Implementation notes

* Input domain: unit-norm embeddings quantized with scale ? (`--delta`, default 128). By Cauchy-Schwarz,
  |<x^, y^>| <= (? + sqrt(n)/2)^2 = R, so the BSGS range hardly depends on n.
* LocalRetrieve (`src/nbts/BSGS.java`): `T = D2^(1/z)` (L-DP) or `T = D1^(1/z)` (HA-DP), then baby-step
  giant-step for s in [-R, R]; rejects if no s is in range.
* L-DP ciphertext: the exponent is the row vector `beta * x * B*` with `B* = det(B) (B^{-1})^T`, so that
  `<yB, xB*> = det(B) <x, y>`.
* HA-DP anchors: ciphertext anchors b*_{2n+1}, b*_{2n+3}; key anchors b_{2n+2}, b_{2n+4}
  (ePrint 2015/672, Sec. 3); `K1 = tpk^{alpha(yB_top + b_{2n+2}) + alpha~(yB_bot + b_{2n+4})}`, `K2 = g2^{alpha d1 + alpha~ d2}`.
* BlindIssue (`src/nbts/BlindIssue.java`): the y-dependent token part is `tpk^{yA + o}`. Offline, the CP sends
  `Enc_CP(tpk^{r_i})` for a one-time mask r shared with the EC; the DP computes `Enc_CP(tpk^{rA})` homomorphically
  with Pippenger multi-exponentiations (`src/nbts/Msm.java`) and re-randomizes it. Online, the EC sends
  `u = y + r mod q`, the DP computes `tpk^{uA + o}` and removes the mask under encryption, and the CP decrypts to
  the IssueToken(y) token. In `e2e` the offline state is prepared before timing; `blindissue` measures its cost.
* Integrity tag (`src/nbts/Integrity.java`): `x~ = (x, tau_j)`, `y~ = (y, c)`; the EC knows `tau_j * c` and
  rejects any result that does not decode into [-R, R] after removing it.
* End-to-end measurement: three threads (EC, DP, CP) exchange serialized group elements over loopback TCP;
  the delay is injected before every transmission. BlindFactorGen is offline (pool).
* Face verification: decryption is exact, so the encrypted matcher decides exactly like a plaintext matcher on
  the quantized embeddings; `quant.py` measures the difference from the floating-point matcher. `lfw_embed.py`
  downloads LFW through scikit-learn into `./data/sklearn`, aligns faces with MTCNN and embeds them with FaceNet
  (InceptionResnetV1, VGGFace2 weights, downloaded into `./data/torch`).
* Statistics: every CSV holds raw samples; `py/analyze.py` reports mean, s.d., 95% confidence intervals
  (Student t), median, p95 and p99.

## Third-party code

`lib/jpbc-api-2.0.0.jar`, `lib/jpbc-plaf-2.0.0.jar` and `params/d224.properties` are the unmodified JPBC 2.0.0
binaries and curve file from the JPBC repository (github.com/emilianobonassi/jpbc), LGPL-3.0
(`lib/LICENSE-JPBC-LGPL-3.0.txt`). SHA-256:
`6455a9f9fadab943ec589b4300236a09fdbfe3f626f1069f855a79058d71411a` (jpbc-api),
`dd87ce69e4ea1fcf46d715a772fb47eaed8bb900a7ab5114484a52af6e810419` (jpbc-plaf).
