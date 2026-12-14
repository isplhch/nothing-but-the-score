package nbts;

import it.unisa.dia.gas.jpbc.Element;
import it.unisa.dia.gas.jpbc.ElementPowPreProcessing;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Benchmark driver: java nbts.Bench <cmd> --out <dir> [--key value ...].
 * Commands: selftest, micro, proto, retrieve, parallel, scale, e2e, sizes, integrity, blindissue, edge.
 * Each command writes raw samples (ms) to CSV; py/analyze.py computes the statistics.
 */
public final class Bench {

    // CLI
    static Map<String, String> opts = new HashMap<>();

    static String opt(String k, String d) { return opts.getOrDefault(k, d); }
    static int optInt(String k, int d) { return Integer.parseInt(opt(k, Integer.toString(d))); }
    static long optLong(String k, long d) { return Long.parseLong(opt(k, Long.toString(d))); }
    static int[] optInts(String k, String d) {
        String[] p = opt(k, d).split(",");
        int[] o = new int[p.length];
        for (int i = 0; i < p.length; i++) o[i] = p[i].equals("max") ? maxThreads() : Integer.parseInt(p[i].trim());
        return o;
    }
    static int maxThreads() { return Runtime.getRuntime().availableProcessors(); }

    static Grp G;
    static String OUT;
    static long DELTA;
    static Random DATA_RND;

    public static void main(String[] args) throws Exception {
        if (args.length == 0) { System.err.println("usage: Bench <cmd> [--key value ...]"); System.exit(2); }
        String cmd = args[0];
        for (int i = 1; i + 1 < args.length; i += 2) opts.put(args[i].replaceFirst("^--", ""), args[i + 1]);
        OUT = opt("out", "results");
        DELTA = optLong("delta", 128);
        DATA_RND = new Random(optLong("seed", 20261210L));
        G = new Grp(opt("params", "params/d224.properties"));
        Out.writeEnv(OUT, opt("tag", cmd));
        long t0 = System.nanoTime();
        switch (cmd) {
            case "selftest": selftest(); break;
            case "micro": micro(); break;
            case "proto": proto(); break;
            case "retrieve": retrieve(); break;
            case "parallel": parallel(); break;
            case "scale": scale(); break;
            case "e2e": E2E.run(G, opts, OUT, DELTA, DATA_RND); break;
            case "sizes": sizes(); break;
            case "integrity": integrity(); break;
            case "blindissue": blindissue(); break;
            case "edge": edge(); break;
            default: System.err.println("unknown command " + cmd); System.exit(2);
        }
        Grp.Par.shutdown();
        System.out.printf("[%s] done in %.1f s%n", cmd, (System.nanoTime() - t0) / 1e9);
    }

    static Proto make(String name, int n) {
        return name.equals("L-DP") ? new LDP(G, n) : new HADP(G, n);
    }

    static void log(String fmt, Object... a) { System.out.printf(fmt + "%n", a); System.out.flush(); }

    // warm-up
    static void warmup(int rounds) {
        Element a = G.g1, b = G.g2;
        Element t = G.e.pairing(a, b).getImmutable();
        for (int i = 0; i < rounds; i++) {
            BigInteger e = G.randZr();
            a = a.pow(e).getImmutable();
            b = b.pow(e).getImmutable();
            t = G.e.pairing(a, b).getImmutable().pow(e).getImmutable();
        }
        Proto p = new LDP(G, 4);
        p.setup(1);
        long[][] xy = Data.embeddingPair(4, DELTA, 0.8, new Random(1));
        Proto.Blind bl = p.blindFactorGen();
        for (int i = 0; i < Math.max(2, rounds / 10); i++) {
            Proto.Out o = p.cloudEval(p.issueToken(Data.big(xy[1]), bl.tpk, i % 2 == 0, 1), p.encrypt(Data.big(xy[0]), i % 2 == 0, 1), i % 2 == 0, 1);
            p.localRetrieve(bl, o, Data.rBoundEmbedding(4, DELTA), null);
        }
    }

    // selftest
    static void selftest() throws Exception {
        int fails = 0, checks = 0;
        Random rnd = new Random(7);
        for (String name : new String[]{"L-DP", "HA-DP"}) {
            for (int n : new int[]{1, 4, 16}) {
                Proto p = make(name, n);
                p.setup(2);
                long R = Data.rBoundEmbedding(n, DELTA);
                for (int t = 0; t < 4; t++) {
                    long[][] xy = Data.embeddingPair(n, DELTA, rnd.nextDouble(), rnd);
                    long s = Data.dot(xy[0], xy[1]);
                    boolean pre = (t & 1) == 1, prod = (t & 2) == 2;
                    int thr = (t == 3) ? 4 : 1;
                    Proto.Ct ct = p.encrypt(Data.big(xy[0]), pre, thr);
                    Proto.Blind bl = p.blindFactorGen();
                    Proto.Tok tk = p.issueToken(Data.big(xy[1]), bl.tpk, pre, thr);
                    Proto.Out o = p.cloudEval(tk, ct, prod, thr);
                    Proto.Retrieved r = p.localRetrieve(bl, o, R, null);
                    checks++;
                    if (r.s == null || r.s != s) { fails++; log("FAIL %s n=%d mode=%d: got %s want %d", name, n, t, r.s, s); }
                    // without z, the CP cannot decode
                    Proto.Retrieved cp = p.baselineDecrypt(tk, ct, R, prod);
                    checks++;
                    if (cp.s != null && cp.s == s) { fails++; log("FAIL %s: blinded pair decodes without z", name); }
                    // non-outsourced baseline with an unblinded key decodes
                    Proto.Tok sk = p.issueToken(Data.big(xy[1]), p.tpkIdentity(), false, 1);
                    Proto.Retrieved base = p.baselineDecrypt(sk, ct, R, prod);
                    checks++;
                    if (base.s == null || base.s != s) { fails++; log("FAIL %s baseline", name); }
                }
                // uniform mode with explicit range at the boundary
                long bmax = 7;
                long Ru = (long) n * bmax * bmax;
                long[] x = new long[n], y = new long[n];
                java.util.Arrays.fill(x, bmax); java.util.Arrays.fill(y, -bmax); // s = -R exactly
                Proto.Ct ct = p.encrypt(Data.big(x), false, 1);
                Proto.Blind bl = p.blindFactorGen();
                Proto.Retrieved r = p.localRetrieve(bl, p.cloudEval(p.issueToken(Data.big(y), bl.tpk, false, 1), ct, true, 1), Ru, null);
                checks++;
                if (r.s == null || r.s != -Ru) { fails++; log("FAIL %s boundary -R", name); }
                java.util.Arrays.fill(y, bmax);                                  // s = +R
                r = p.localRetrieve(bl, p.cloudEval(p.issueToken(Data.big(y), bl.tpk, false, 1), ct, true, 1), Ru, null);
                checks++;
                if (r.s == null || r.s != Ru) { fails++; log("FAIL %s boundary +R", name); }
                r = p.localRetrieve(bl, p.cloudEval(p.issueToken(Data.big(y), bl.tpk, false, 1), ct, true, 1), Ru - 1, null);
                checks++;
                if (r.s != null) { fails++; log("FAIL %s out-of-range accepted", name); }
            }
            // integrity extension: correct result accepted, manipulated results rejected
            int n = 8;
            Proto p = make(name, n + 1);
            p.setup(1);
            long R = Data.rBoundEmbedding(n, DELTA);
            for (int t = 0; t < 3; t++) {
                Integrity.Case c = Integrity.run(p, n, R, rnd);
                checks += 8;
                if (!c.honestOk) { fails++; log("FAIL %s integrity honest", name); }
                if (c.substitutionAccepted) { fails++; log("FAIL %s integrity substitution accepted", name); }
                if (c.scalingAccepted) { fails++; log("FAIL %s integrity negation accepted", name); }
                if (c.scale2Accepted) { fails++; log("FAIL %s integrity squaring accepted", name); }
                if (c.replayAccepted) { fails++; log("FAIL %s integrity replay accepted", name); }
                if (c.replayFreshZAccepted) { fails++; log("FAIL %s integrity replay (fresh z) accepted", name); }
                if (c.ctTamperAccepted) { fails++; log("FAIL %s integrity tampered ciphertext accepted", name); }
                if (c.garbageAccepted) { fails++; log("FAIL %s integrity garbage accepted", name); }
            }
        }
        // BlindIssue must give the same token as IssueToken(y)
        for (String name : new String[]{"L-DP", "HA-DP"}) {
            for (int nb : new int[]{1, 4, 16}) {
                Proto q = make(name, nb);
                q.setup(2);
                long Rb = Data.rBoundEmbedding(nb, DELTA);
                BlindIssue.Key key = new BlindIssue.Key(G, q.tpkInG1());
                for (int t = 0; t < 2; t++) {
                    int thr = (t == 0) ? 1 : 4;
                    long[][] xy = Data.embeddingPair(nb, DELTA, 0.3 + 0.6 * rnd.nextDouble(), rnd);
                    long s = Data.dot(xy[0], xy[1]);
                    Proto.Ct ct = q.encrypt(Data.big(xy[0]), true, thr);
                    Proto.Blind bl = q.blindFactorGen();
                    BlindIssue.Mask m = BlindIssue.cpMask(key, bl.tpk, nb, thr);
                    BlindIssue.Prepared st = BlindIssue.dpOffline(q, key, m, thr);
                    Element[] P = BlindIssue.cpPrecompute(key, st.hatA, thr);
                    BigInteger[] y = Data.big(xy[1]);
                    BigInteger[] u = BlindIssue.ecMask(G, y, m.r);
                    Element[] W = BlindIssue.dpOnline(q, st, u, t == 1, thr);
                    Proto.Tok tk = BlindIssue.cpFinish(q, W, P, st.lt.indep, thr);
                    checks++;
                    if (!sameTok(tk, BlindIssue.direct(q, st, y))) { fails++; log("FAIL %s n=%d BlindIssue token differs from IssueToken(y)", name, nb); }
                    Proto.Retrieved r = q.localRetrieve(bl, q.cloudEval(tk, ct, true, thr), Rb, null);
                    checks++;
                    if (r.s == null || r.s != s) { fails++; log("FAIL %s n=%d BlindIssue token decrypts to %s, want %d", name, nb, r.s, s); }
                }
            }
        }
        log("selftest: %d checks, %d failures", checks, fails);
        try (Out o = new Out(OUT, "selftest.csv", "checks,failures")) { o.row(checks, fails); }
        if (fails > 0) System.exit(1);
    }

    static boolean sameTok(Proto.Tok a, Proto.Tok b) {
        if (a.a.length != b.a.length || a.b.length != b.b.length) return false;
        for (int i = 0; i < a.a.length; i++) if (!a.a[i].isEqual(b.a[i])) return false;
        for (int i = 0; i < a.b.length; i++) if (!a.b[i].isEqual(b.b[i])) return false;
        return true;
    }

    // micro
    static void micro() throws Exception {
        int iters = optInt("iters", 1000);
        warmup(optInt("warmup", 50));
        try (Out o = new Out(OUT, "micro.csv", "op,iter,ms")) {
            Element[] a1 = new Element[16], a2 = new Element[16], at = new Element[16];
            for (int i = 0; i < 16; i++) {
                a1[i] = G.G1.newRandomElement().getImmutable();
                a2[i] = G.G2.newRandomElement().getImmutable();
                at[i] = G.e.pairing(a1[i], a2[i]).getImmutable();
            }
            ElementPowPreProcessing pp1 = G.g1.getElementPowPreProcessing();
            ElementPowPreProcessing pp2 = G.g2.getElementPowPreProcessing();
            String[] ops = {"E_G1", "E_G2", "E_GT", "P", "E_G1_fixedbase", "E_G2_fixedbase", "M_GT_x100", "P_product32_perpair"};
            for (String op : ops) {
                for (int it = 0; it < iters; it++) {
                    BigInteger e = G.randZr();
                    int k = it & 15;
                    long t0 = System.nanoTime();
                    switch (op) {
                        case "E_G1": a1[k].pow(e); break;
                        case "E_G2": a2[k].pow(e); break;
                        case "E_GT": at[k].pow(e); break;
                        case "P": G.e.pairing(a1[k], a2[(k + 1) & 15]); break;
                        case "E_G1_fixedbase": pp1.pow(e); break;
                        case "E_G2_fixedbase": pp2.pow(e); break;
                        case "M_GT_x100": { Element m = at[k]; for (int j = 0; j < 100; j++) m = m.mul(at[j & 15]); break; }
                        case "P_product32_perpair": {
                            if (it >= Math.max(30, iters / 10)) { it = iters; continue; }   // expensive: fewer iterations
                            Element[] x = new Element[32], y = new Element[32];
                            for (int j = 0; j < 32; j++) { x[j] = a1[j & 15].duplicate(); y[j] = a2[(j + 3) & 15].duplicate(); }
                            t0 = System.nanoTime();
                            G.e.pairing(x, y);
                            long dt = System.nanoTime() - t0;
                            o.row(op, it, Out.ms(dt) / 32.0);
                            continue;
                        }
                    }
                    long dt = System.nanoTime() - t0;
                    o.row(op, it, (op.equals("M_GT_x100") ? Out.ms(dt) / 100.0 : Out.ms(dt)));
                }
                log("micro %s done", op);
            }
            // parameter loading (once per process) and fixed-base tables (once per base)
            String params = opt("params", "params/d224.properties");
            it.unisa.dia.gas.plaf.jpbc.pairing.PairingFactory pf = it.unisa.dia.gas.plaf.jpbc.pairing.PairingFactory.getInstance();
            int setIters = Math.min(iters, 20);
            for (int it = 0; it < setIters; it++) {
                long t0 = System.nanoTime();
                it.unisa.dia.gas.jpbc.Pairing fresh = pf.initPairing(params);
                fresh.getG1().newRandomElement();
                o.row("setup_load_params", it, Out.ms(System.nanoTime() - t0));
            }
            for (int it = 0; it < setIters; it++) {
                Element b1 = G.G1.newRandomElement().getImmutable(), b2 = G.G2.newRandomElement().getImmutable();
                long t0 = System.nanoTime();
                b1.getElementPowPreProcessing();
                o.row("setup_fixedbase_table_G1", it, Out.ms(System.nanoTime() - t0));
                t0 = System.nanoTime();
                b2.getElementPowPreProcessing();
                o.row("setup_fixedbase_table_G2", it, Out.ms(System.nanoTime() - t0));
            }
            log("micro parameter handling done");
        }
    }

    // proto
    static void proto() throws Exception {
        int[] ns = optInts("ns", "16,32,64,128,256,512");
        int reps = optInt("reps", 5);
        int repsBase = optInt("reps_baseline", Math.min(3, reps));
        int setupThreads = optInts("setup_threads", "max")[0];
        String[] protos = opt("protocols", "L-DP,HA-DP").split(",");
        warmup(optInt("warmup", 30));
        try (Out o = new Out(OUT, "proto.csv", "protocol,n,variant,algo,rep,ms,ok,extra")) {
            for (String name : protos) {
                for (int n : ns) {
                    Proto p = make(name, n);
                    long t0 = System.nanoTime();
                    p.setup(setupThreads);
                    o.row(name, n, "offline", "Setup", 0, Out.ms(System.nanoTime() - t0), true, "threads=" + setupThreads);
                    long R = Data.rBoundEmbedding(n, DELTA);
                    {   // one untimed run per (protocol, n): JIT-compiles the n-dependent code paths
                        long[][] w = Data.embeddingPair(n, DELTA, 0.7, new Random(3));
                        Proto.Blind wb = p.blindFactorGen();
                        p.localRetrieve(wb, p.cloudEval(p.issueToken(Data.big(w[1]), wb.tpk, false, 1), p.encrypt(Data.big(w[0]), false, 1), false, 1), R, null);
                    }
                    for (int rep = 0; rep < reps; rep++) {
                        long[][] xy = Data.embeddingPair(n, DELTA, 0.5 + 0.45 * DATA_RND.nextDouble(), DATA_RND);
                        long s = Data.dot(xy[0], xy[1]);
                        for (String variant : new String[]{"naive", "opt"}) {
                            boolean pre = variant.equals("opt"), prod = variant.equals("opt");
                            long a = System.nanoTime();
                            Proto.Ct ct = p.encrypt(Data.big(xy[0]), pre, 1);
                            long b = System.nanoTime();
                            Proto.Blind bl = p.blindFactorGen();
                            long c = System.nanoTime();
                            Proto.Tok tk = p.issueToken(Data.big(xy[1]), bl.tpk, pre, 1);
                            long d = System.nanoTime();
                            Proto.Out out = p.cloudEval(tk, ct, prod, 1);
                            long e = System.nanoTime();
                            Proto.Retrieved r = p.localRetrieve(bl, out, R, null);
                            long f = System.nanoTime();
                            boolean ok = r.s != null && r.s == s;
                            o.row(name, n, variant, "Encrypt", rep, Out.ms(b - a), ok, "");
                            o.row(name, n, variant, "BlindFactorGen", rep, Out.ms(c - b), ok, "");
                            o.row(name, n, variant, "IssueToken", rep, Out.ms(d - c), ok, "");
                            o.row(name, n, variant, "CloudEval", rep, Out.ms(e - d), ok, "");
                            o.row(name, n, variant, "LocalRetrieve", rep, Out.ms(f - e), ok, "R=" + R);
                            o.row(name, n, variant, "LocalRetrieve_GTexp", rep, Out.ms(r.nsExp), ok, "");
                            o.row(name, n, variant, "LocalRetrieve_BSGS", rep, Out.ms(r.nsBsgs), ok, "mults=" + r.mults + ";m=" + r.m);
                            if (!ok) log("!! %s n=%d %s: retrieve mismatch (%s vs %d)", name, n, variant, r.s, s);
                        }
                        if (rep < repsBase) {   // non-outsourced baseline: EC holds sk_y and decrypts itself
                            Proto.Ct ct = p.encrypt(Data.big(xy[0]), true, 1);
                            Proto.Tok sk = p.issueToken(Data.big(xy[1]), p.tpkIdentity(), true, 1);
                            for (String variant : new String[]{"naive", "opt"}) {
                                long a = System.nanoTime();
                                Proto.Retrieved r = p.baselineDecrypt(sk, ct, R, variant.equals("opt"));
                                long b = System.nanoTime();
                                boolean ok = r.s != null && r.s == s;
                                o.row(name, n, variant, "BaselineLocalDecrypt", rep, Out.ms(b - a), ok, "pairing_ms=" + Out.ms(r.nsPairing));
                            }
                        }
                        log("proto %s n=%d rep %d/%d", name, n, rep + 1, reps);
                    }
                }
            }
        }
    }

    // retrieve
    static void retrieve() throws Exception {
        int reps = optInt("reps", 200);
        int[] ns = optInts("ns", "16,32,64,128,256,512");
        int[] logR = optInts("logR", "8,10,12,14,16,18,20,22,24");
        warmup(optInt("warmup", 30));
        try (Out o = new Out(OUT, "retrieve.csv", "protocol,mode,n,param,R,rep,ms_total,ms_exp,ms_bsgs,mults,ok")) {
            for (String name : new String[]{"L-DP", "HA-DP"}) {
                boolean lde = name.equals("L-DP");
                // (a) embedding mode: realistic score distribution (half genuine, half impostor)
                for (int n : ns) {
                    long R = Data.rBoundEmbedding(n, DELTA);
                    for (int rep = 0; rep < reps; rep++) {
                        double rho = (rep % 2 == 0) ? 0.5 + 0.45 * DATA_RND.nextDouble() : 0.1 * DATA_RND.nextGaussian();
                        long[][] xy = Data.embeddingPair(n, DELTA, Math.max(-0.99, Math.min(0.99, rho)), DATA_RND);
                        long s = Data.dot(xy[0], xy[1]);
                        Sample sm = synthOut(lde, s);
                        long t0 = System.nanoTime();
                        Proto.Retrieved r = retrieveSynth(lde, sm, R);
                        long dt = System.nanoTime() - t0;
                        o.row(name, "embedding", n, "delta=" + DELTA, R, rep, Out.ms(dt), Out.ms(r.nsExp), Out.ms(r.nsBsgs), r.mults, r.s != null && r.s == s);
                    }
                    log("retrieve %s embedding n=%d", name, n);
                }
                // (b) explicit range sweep, s uniform in [-R, R] (cost depends on R only)
                for (int lr : logR) {
                    long R = 1L << lr;
                    int rr = Math.max(10, (lr >= 22) ? reps / 10 : reps / 2);
                    for (int rep = 0; rep < rr; rep++) {
                        long s = (long) ((DATA_RND.nextDouble() * 2 - 1) * R);
                        Sample sm = synthOut(lde, s);
                        long t0 = System.nanoTime();
                        Proto.Retrieved r = retrieveSynth(lde, sm, R);
                        long dt = System.nanoTime() - t0;
                        o.row(name, "range", 0, "logR=" + lr, R, rep, Out.ms(dt), Out.ms(r.nsExp), Out.ms(r.nsBsgs), r.mults, r.s != null && r.s == s);
                    }
                    log("retrieve %s range 2^%d", name, lr);
                }
            }
        }
    }

    /** A blinded output (base, blinded target) distributed exactly like a real ct_out for score s:
     *  base = gt^u with u uniform, target = base^{z s}. (For HA-DP the roles of D1/D2 are swapped.) */
    static final class Sample { Element base, target; BigInteger zinv; }

    static Element GT_GEN;

    static Sample synthOut(boolean ldp, long s) {
        Sample sm = new Sample();
        if (GT_GEN == null) GT_GEN = G.e.pairing(G.g1, G.g2).getImmutable();
        Element base = GT_GEN.pow(G.randZr()).getImmutable();
        BigInteger z = G.randZr();
        sm.base = base;
        sm.target = base.pow(z.multiply(BigInteger.valueOf(s)).mod(G.r)).getImmutable();
        sm.zinv = G.inv(z);
        return sm;
    }

    static Proto.Retrieved retrieveSynth(boolean ldp, Sample sm, long R) {
        Proto p = ldp ? new LDP(G, 1) : new HADP(G, 1);
        Proto.Blind b = new Proto.Blind();
        b.zinv = sm.zinv;
        Proto.Out o = new Proto.Out();
        if (ldp) { o.D1 = sm.base; o.D2 = sm.target; } else { o.D2 = sm.base; o.D1 = sm.target; }
        return p.localRetrieve(b, o, R, null);
    }

    // parallel
    static void parallel() throws Exception {
        int[] ns = optInts("ns", "16,64,256,512");
        int[] ths = optInts("threads", "1,2,4,8,max");
        int reps = optInt("reps", 3);
        int setupThreads = optInts("setup_threads", "max")[0];
        warmup(optInt("warmup", 30));
        try (Out o = new Out(OUT, "parallel.csv", "protocol,n,op,threads,rep,ms,ok")) {
            for (String name : new String[]{"L-DP", "HA-DP"}) {
                for (int n : ns) {
                    Proto p = make(name, n);
                    p.setup(setupThreads);
                    long R = Data.rBoundEmbedding(n, DELTA);
                    long[][] xy = Data.embeddingPair(n, DELTA, 0.8, DATA_RND);
                    long s = Data.dot(xy[0], xy[1]);
                    Proto.Ct ct = p.encrypt(Data.big(xy[0]), true, maxThreads());
                    Proto.Blind bl = p.blindFactorGen();
                    for (int th : ths) {
                        for (int rep = 0; rep < reps; rep++) {
                            for (boolean pre : new boolean[]{false, true}) {
                                long a = System.nanoTime();
                                Proto.Tok tk = p.issueToken(Data.big(xy[1]), bl.tpk, pre, th);
                                long b = System.nanoTime();
                                o.row(name, n, pre ? "IssueToken_fixedbase" : "IssueToken_naive", th, rep, Out.ms(b - a), true);
                                for (boolean prod : new boolean[]{false, true}) {
                                    if (pre != prod) continue;   // naive pairs with naive, opt with opt
                                    long c = System.nanoTime();
                                    Proto.Out out = p.cloudEval(tk, ct, prod, th);
                                    long d = System.nanoTime();
                                    Proto.Retrieved r = p.localRetrieve(bl, out, R, null);
                                    o.row(name, n, prod ? "CloudEval_product" : "CloudEval_independent", th, rep, Out.ms(d - c), r.s != null && r.s == s);
                                }
                            }
                        }
                        log("parallel %s n=%d threads=%d", name, n, th);
                    }
                }
            }
        }
    }

    // scale
    static void scale() throws Exception {
        int[] nsS = opts.containsKey("ns") ? optInts("ns", "64") : new int[]{optInt("n", 64)};
        int[] Ns = optInts("N", "1,10,100,1000");
        int[] Qs = optInts("Q", "1,4,16,64");
        int th = optInts("threads", "max")[0];
        int reps = optInt("reps", 3);
        warmup(optInt("warmup", 30));
        try (Out o = new Out(OUT, "scale.csv", "protocol,n,exp,N,Q,threads,rep,ms_cp_wall,ms_ec_total,ms_p50,ms_p95,ok")) {
            for (String name : new String[]{"L-DP", "HA-DP"}) for (int n : nsS) {
                Proto p = make(name, n);
                p.setup(th);
                long R = Data.rBoundEmbedding(n, DELTA);
                int maxN = 0;
                for (int v : Ns) maxN = Math.max(maxN, v);
                // database of maxN records (offline, DP side, fixed-base + parallel)
                List<long[]> xs = new ArrayList<>();
                Proto.Ct[] db = new Proto.Ct[maxN];
                long tdb = System.nanoTime();
                for (int j = 0; j < maxN; j++) {
                    long[] x = Data.quantize(Data.unit(n, DATA_RND), DELTA);
                    xs.add(x);
                    db[j] = p.encrypt(Data.big(x), true, th);
                }
                log("scale %s: encrypted %d records in %.1f s", name, maxN, (System.nanoTime() - tdb) / 1e9);
                // (a) one query against N records: CP evaluates in parallel over records, EC unblinds N scores
                for (int N : Ns) {
                    for (int rep = 0; rep < reps; rep++) {
                        long[] y = Data.quantize(Data.unit(n, DATA_RND), DELTA);
                        Proto.Blind bl = p.blindFactorGen();
                        Proto.Tok tk = p.issueToken(Data.big(y), bl.tpk, true, th);
                        Proto.Out[] outs = new Proto.Out[N];
                        Runnable[] jobs = new Runnable[N];
                        for (int j = 0; j < N; j++) { final int jj = j; jobs[j] = () -> outs[jj] = p.cloudEval(tk, db[jj], true, 1); }
                        long a = System.nanoTime();
                        if (N >= th) Grp.Par.run(jobs, th);
                        else for (int j = 0; j < N; j++) outs[j] = p.cloudEval(tk, db[j], true, th); // few records: parallelize inside
                        long b = System.nanoTime();
                        boolean ok = true;
                        for (int j = 0; j < N; j++) {
                            Proto.Retrieved r = p.localRetrieve(bl, outs[j], R, null);
                            ok &= r.s != null && r.s == Data.dot(xs.get(j), y);
                        }
                        long c = System.nanoTime();
                        o.row(name, n, "db_size", N, 1, th, rep, Out.ms(b - a), Out.ms(c - b), "", "", ok);
                    }
                    log("scale %s N=%d", name, N);
                }
                // (b) Q concurrent queries (distinct ECs) against one record each: CP throughput/latency
                for (int Q : Qs) {
                    for (int rep = 0; rep < reps; rep++) {
                        Proto.Tok[] tks = new Proto.Tok[Q];
                        Proto.Blind[] bls = new Proto.Blind[Q];
                        long[][] ys = new long[Q][];
                        for (int q = 0; q < Q; q++) {
                            ys[q] = Data.quantize(Data.unit(n, DATA_RND), DELTA);
                            bls[q] = p.blindFactorGen();
                            tks[q] = p.issueToken(Data.big(ys[q]), bls[q].tpk, true, th);
                        }
                        ExecutorService ex = Executors.newFixedThreadPool(th);
                        List<Future<long[]>> fs = new ArrayList<>();
                        final long start = System.nanoTime();
                        final Proto.Out[] outs = new Proto.Out[Q];
                        for (int q = 0; q < Q; q++) {
                            final int qq = q;
                            fs.add(ex.submit((Callable<long[]>) () -> {
                                outs[qq] = p.cloudEval(tks[qq], db[qq % db.length], true, 1);
                                return new long[]{System.nanoTime() - start};
                            }));
                        }
                        double[] lat = new double[Q];
                        for (int q = 0; q < Q; q++) lat[q] = Out.ms(fs.get(q).get()[0]);
                        long wall = System.nanoTime() - start;
                        ex.shutdown();
                        boolean ok = true;
                        for (int q = 0; q < Q; q++) {
                            Proto.Retrieved r = p.localRetrieve(bls[q], outs[q], R, null);
                            ok &= r.s != null && r.s == Data.dot(xs.get(q % db.length), ys[q]);
                        }
                        java.util.Arrays.sort(lat);
                        o.row(name, n, "concurrency", 1, Q, th, rep, Out.ms(wall), "", lat[(int) Math.floor(0.5 * (Q - 1))], lat[(int) Math.floor(0.95 * (Q - 1))], ok);
                    }
                    log("scale %s Q=%d", name, Q);
                }
            }
        }
    }

    // sizes
    static void sizes() throws Exception {
        int[] ns = optInts("ns", "16,32,64,128,256,512");
        int b1 = G.bytesG1(), b2 = G.bytesG2(), bt = G.bytesGT(), b1c = G.bytesG1c(), b2c = G.bytesG2c();
        try (Out o = new Out(OUT, "sizes.csv", "protocol,n,message,route,elements,bytes,bytes_compressed")) {
            o.row("-", 0, "element_G1", "-", 1, b1, b1c);
            o.row("-", 0, "element_G2", "-", 1, b2, b2c);
            o.row("-", 0, "element_GT", "-", 1, bt, bt);
            o.row("-", 0, "element_Zr", "-", 1, G.bytesZr(), G.bytesZr());
            for (String name : new String[]{"L-DP", "HA-DP"}) {
                for (int n : ns) {
                    Proto p = make(name, n);
                    boolean ldp = name.equals("L-DP");
                    int tpkB = ldp ? b1 : b2, tpkBc = ldp ? b1c : b2c;
                    // with IssueToken, y travels to the DP in the clear; counted as int16 coordinates
                    o.row(name, n, "query_y_plus_tpk", "EC->DP", n + 1, 2 * n + tpkB, 2 * n + tpkBc);
                    o.row(name, n, "token", "DP->CP", p.tokenG1() + p.tokenG2(), p.tokenG1() * b1 + p.tokenG2() * b2, p.tokenG1() * b1c + p.tokenG2() * b2c);
                    o.row(name, n, "ct_out", "CP->EC", 2, 2 * bt, 2 * bt);
                    o.row(name, n, "ciphertext_per_record", "DP->CP (offline)", p.ctG1() + p.ctG2(), p.ctG1() * b1 + p.ctG2() * b2, p.ctG1() * b1c + p.ctG2() * b2c);
                    o.row(name, n, "baseline_download_ct_and_key", "CP->EC + DP->EC", p.ctG1() + p.ctG2() + p.tokenG1() + p.tokenG2(),
                            p.ctG1() * b1 + p.ctG2() * b2 + p.tokenG1() * b1 + p.tokenG2() * b2,
                            p.ctG1() * b1c + p.ctG2() * b2c + p.tokenG1() * b1c + p.tokenG2() * b2c);
                    // BlindIssue (the DP never sees y): token-group elements are G1 for L-DP, G2 for HA-DP
                    int tg = ldp ? b1 : b2, tgc = ldp ? b1c : b2c, zr = G.bytesZr(), dim = p.linDim();
                    o.row(name, n, "blind_mask_ciphertexts", "CP->DP (offline)", 2 * n, 2 * n * tg, 2 * n * tgc);
                    o.row(name, n, "blind_hatA", "DP->CP (offline)", dim, dim * tg, dim * tgc);
                    o.row(name, n, "blind_masked_query_u_plus_tpk", "EC->DP", n + 1, n * zr + tpkB, n * zr + tpkBc);
                    o.row(name, n, "blind_token_parts", "DP->CP", p.tokenG1() + p.tokenG2(), p.tokenG1() * b1 + p.tokenG2() * b2, p.tokenG1() * b1c + p.tokenG2() * b2c);
                    // EC footprint (memory): long-term state, transient BSGS table, parameters, BlindIssue mask
                    long Rn = Data.rBoundEmbedding(n, DELTA);
                    int m = (int) Math.ceil(Math.sqrt(2.0 * Rn + 1));
                    long paramsB = new java.io.File(opt("params", "params/d224.properties")).length();
                    o.row(name, n, "ec_state_z_tpk", "EC memory (per blinding factor)", 2, zr + tpkB, zr + tpkBc);
                    o.row(name, n, "ec_bsgs_table", "EC memory (transient, LocalRetrieve)", m, (long) m * bt, (long) m * bt);
                    o.row(name, n, "ec_public_params", "EC memory (once)", 1, paramsB + tpkB, paramsB + tpkBc);
                    o.row(name, n, "ec_blind_mask_explicit", "EC memory (per pending token, BlindIssue)", n, (long) n * zr, (long) n * zr);
                    o.row(name, n, "ec_blind_mask_seed", "EC memory (once, BlindIssue PRF seed)", 1, 32, 32);
                }
            }
        }
        log("sizes: G1=%dB (%dB compressed), G2=%dB (%dB), GT=%dB", b1, b1c, b2, b2c, bt);
    }

    // integrity
    static void integrity() throws Exception {
        int n = optInt("n", 64);
        int reps = optInt("reps", 10);
        int trials = optInt("trials", 50);
        int nd = optInt("n_detect", 16);
        warmup(optInt("warmup", 20));
        try (Out o = new Out(OUT, "integrity.csv", "protocol,n,variant,algo,rep,ms,ok")) {
            for (String name : new String[]{"L-DP", "HA-DP"}) {
                Proto plain = make(name, n), tagged = make(name, n + 1);
                plain.setup(maxThreads());
                tagged.setup(maxThreads());
                long R = Data.rBoundEmbedding(n, DELTA);
                for (int rep = 0; rep < reps; rep++) {
                    long[][] xy = Data.embeddingPair(n, DELTA, 0.8, DATA_RND);
                    long s = Data.dot(xy[0], xy[1]);
                    BigInteger tau = G.randZr(), c = G.randZr();
                    for (int v = 0; v < 2; v++) {
                        Proto p = (v == 0) ? plain : tagged;
                        BigInteger[] x = (v == 0) ? Data.big(xy[0]) : Data.append(xy[0], tau);
                        BigInteger[] y = (v == 0) ? Data.big(xy[1]) : Data.append(xy[1], c);
                        BigInteger off = (v == 0) ? null : tau.multiply(c).mod(G.r);
                        String var = (v == 0) ? "plain" : "tagged";
                        long a = System.nanoTime();
                        Proto.Ct ct = p.encrypt(x, true, 1);
                        long b = System.nanoTime();
                        Proto.Blind bl = p.blindFactorGen();
                        long cc = System.nanoTime();
                        Proto.Tok tk = p.issueToken(y, bl.tpk, true, 1);
                        long d = System.nanoTime();
                        Proto.Out out = p.cloudEval(tk, ct, true, 1);
                        long e = System.nanoTime();
                        Proto.Retrieved r = p.localRetrieve(bl, out, R, off);
                        long f = System.nanoTime();
                        boolean ok = r.s != null && r.s == s;
                        o.row(name, n, var, "Encrypt", rep, Out.ms(b - a), ok);
                        o.row(name, n, var, "IssueToken", rep, Out.ms(d - cc), ok);
                        o.row(name, n, var, "CloudEval", rep, Out.ms(e - d), ok);
                        o.row(name, n, var, "LocalRetrieve", rep, Out.ms(f - e), ok);
                    }
                }
                log("integrity cost %s done", name);
            }
        }
        try (Out o = new Out(OUT, "integrity_detection.csv", "protocol,variant,n,trials,honest_correct,wrong_accepted_substitution,wrong_accepted_negation,wrong_accepted_replay,accepted_garbage,wrong_accepted_scale2,wrong_accepted_replay_freshz,wrong_accepted_ct_tamper")) {
            Random rnd = new Random(11);
            for (String name : new String[]{"L-DP", "HA-DP"}) {
                for (boolean tagged : new boolean[]{false, true}) {
                    Proto p = make(name, tagged ? nd + 1 : nd);
                    p.setup(maxThreads());
                    long R = Data.rBoundEmbedding(nd, DELTA);
                    int h = 0, sub = 0, sc = 0, rp = 0, ga = 0, s2 = 0, rpf = 0, ctt = 0;
                    for (int t = 0; t < trials; t++) {
                        Integrity.Case cs = Integrity.run(p, nd, R, rnd, tagged);
                        if (cs.honestOk) h++;
                        if (cs.substitutionAccepted) sub++;
                        if (cs.scalingAccepted) sc++;
                        if (cs.replayAccepted) rp++;
                        if (cs.garbageAccepted) ga++;
                        if (cs.scale2Accepted) s2++;
                        if (cs.replayFreshZAccepted) rpf++;
                        if (cs.ctTamperAccepted) ctt++;
                    }
                    String var = tagged ? "tagged" : "plain";
                    o.row(name, var, nd, trials, h, sub, sc, rp, ga, s2, rpf, ctt);
                    log("integrity detection %s/%s: honest %d/%d; wrong results accepted: substitution %d, negation %d, squaring %d, replay %d (fresh z: %d), tampered ct %d, garbage %d",
                            name, var, h, trials, sub, sc, s2, rp, rpf, ctt, ga);
                }
            }
        }
    }

    // blindissue
    static void blindissue() throws Exception {
        int[] ns = optInts("ns", "16,32,64,128,256,512");
        int[] ths = optInts("threads", "1,max");
        int reps = optInt("reps", 3);
        int stMax = optInt("single_thread_max_n", 128);
        int repsSingle = optInt("reps_single", 1);
        String[] protos = opt("protocols", "L-DP,HA-DP").split(",");
        warmup(optInt("warmup", 20));
        try (Out o = new Out(OUT, "blindissue.csv", "protocol,n,dim,threads,rep,party,phase,op,ms,ok")) {
            for (String name : protos) {
                {   // JIT warm-up of the MSM / ElGamal code paths on a small instance (untimed)
                    Proto w = make(name, 8);
                    w.setup(1);
                    BlindIssue.Key wk = new BlindIssue.Key(G, w.tpkInG1());
                    for (int i = 0; i < 3; i++) {
                        Proto.Blind wb = w.blindFactorGen();
                        BlindIssue.Mask wm = BlindIssue.cpMask(wk, wb.tpk, 8, 1);
                        BlindIssue.Prepared ws = BlindIssue.dpOffline(w, wk, wm, 1);
                        Element[] wp = BlindIssue.cpPrecompute(wk, ws.hatA, 1);
                        BlindIssue.cpFinish(w, BlindIssue.dpOnline(w, ws, BlindIssue.ecMask(G, Data.big(new long[8]), wm.r), false, 1), wp, ws.lt.indep, 1);
                    }
                }
                for (int n : ns) {
                    Proto p = make(name, n);
                    p.setup(maxThreads());
                    long R = Data.rBoundEmbedding(n, DELTA);
                    BlindIssue.Key key = new BlindIssue.Key(G, p.tpkInG1());
                    long[] x = Data.quantize(Data.unit(n, DATA_RND), DELTA);
                    Proto.Ct ct = p.encrypt(Data.big(x), true, maxThreads());
                    int dim = p.linDim();
                    for (int th : ths) {
                        if (th == 1 && n > stMax) continue;          // single-thread offline cost grows as n^2
                        boolean pre = dim / Math.max(1, th) >= 8;   // same adaptive fixed-base rule as e2e
                        int rr = (th == 1 && ths.length > 1) ? Math.min(reps, repsSingle) : reps;
                        for (int rep = 0; rep < rr; rep++) {
                            long[] y = Data.quantize(Data.unit(n, DATA_RND), DELTA);
                            long s = Data.dot(x, y);
                            Proto.Blind bl = p.blindFactorGen();
                            long a = System.nanoTime();
                            BlindIssue.Mask m = BlindIssue.cpMask(key, bl.tpk, n, th);
                            long b = System.nanoTime();
                            BlindIssue.Prepared st = BlindIssue.dpOffline(p, key, m, th);
                            long c = System.nanoTime();
                            Element[] P = BlindIssue.cpPrecompute(key, st.hatA, th);
                            long d = System.nanoTime();
                            BigInteger[] u = BlindIssue.ecMask(G, Data.big(y), m.r);
                            long e = System.nanoTime();
                            Element[] W = BlindIssue.dpOnline(p, st, u, pre, th);
                            long f = System.nanoTime();
                            Proto.Tok tk = BlindIssue.cpFinish(p, W, P, st.lt.indep, th);
                            long gg = System.nanoTime();
                            p.issueToken(Data.big(y), bl.tpk, pre, th);
                            long h = System.nanoTime();
                            // reference: IssueToken with its y-independent parts precomputed, as in BlindIssue
                            Proto.LinTok lt = p.tokenRandomness(1);
                            long h1 = System.nanoTime();
                            p.place(G.powMany(bl.tpk.getImmutable(), p.linExp(lt, Data.big(y), th), pre, th), lt.indep);
                            long h2 = System.nanoTime();
                            Proto.Retrieved r = p.localRetrieve(bl, p.cloudEval(tk, ct, true, th), R, null);
                            boolean ok = r.s != null && r.s == s;
                            o.row(name, n, dim, th, rep, "CP", "offline", "mask_encrypt", Out.ms(b - a), ok);
                            o.row(name, n, dim, th, rep, "DP", "offline", "homomorphic_mask", Out.ms(c - b), ok);
                            o.row(name, n, dim, th, rep, "CP", "offline", "precompute", Out.ms(d - c), ok);
                            o.row(name, n, dim, th, rep, "EC", "online", "mask_query", Out.ms(e - d), ok);
                            o.row(name, n, dim, th, rep, "DP", "online", "issue_on_masked_query", Out.ms(f - e), ok);
                            o.row(name, n, dim, th, rep, "CP", "online", "unmask_token", Out.ms(gg - f), ok);
                            o.row(name, n, dim, th, rep, "DP", "online", "IssueToken_plain", Out.ms(h - gg), ok);
                            o.row(name, n, dim, th, rep, "DP", "online", "IssueToken_plain_rand_precomputed", Out.ms(h2 - h1), ok);
                            if (!ok) log("!! blindissue %s n=%d: retrieve mismatch (%s vs %d)", name, n, r.s, s);
                            log("blindissue %s n=%d threads=%d rep %d/%d: DP offline %.1f s, DP online %.1f ms (plain %.1f ms)",
                                    name, n, th, rep + 1, rr, (c - b) / 1e9, Out.ms(f - e), Out.ms(h - gg));
                        }
                    }
                }
            }
        }
    }

    // edge (EC only)
    static void edge() throws Exception {
        int reps = optInt("reps", 100);
        int[] ns = optInts("ns", "16,64,128,256,512");
        String host = opt("tag", "edge");
        warmup(optInt("warmup", 20));
        try (Out o = new Out(OUT, "edge_" + host + ".csv", "host,protocol,op,n,R,rep,ms,ok")) {
            String cpu = Out.cpuModel().replace(',', ' ');
            for (int rep = 0; rep < reps; rep++) {
                long a = System.nanoTime(); G.g1.pow(G.randZr()); long b = System.nanoTime();
                G.g2.pow(G.randZr()); long c = System.nanoTime();
                o.row(cpu, "L-DP", "BlindFactorGen", 0, 0, rep, Out.ms(b - a), true);
                o.row(cpu, "HA-DP", "BlindFactorGen", 0, 0, rep, Out.ms(c - b), true);
            }
            for (int n : ns) {
                long R = Data.rBoundEmbedding(n, DELTA);
                for (int rep = 0; rep < reps; rep++) {
                    for (boolean ldp : new boolean[]{true, false}) {
                        long[][] xy = Data.embeddingPair(n, DELTA, (rep % 2 == 0) ? 0.8 : 0.0, DATA_RND);
                        long s = Data.dot(xy[0], xy[1]);
                        Sample sm = synthOut(ldp, s);
                        long t0 = System.nanoTime();
                        Proto.Retrieved r = retrieveSynth(ldp, sm, R);
                        long dt = System.nanoTime() - t0;
                        o.row(cpu, ldp ? "L-DP" : "HA-DP", "LocalRetrieve", n, R, rep, Out.ms(dt), r.s != null && r.s == s);
                    }
                }
                log("edge n=%d", n);
            }
        }
    }
}
