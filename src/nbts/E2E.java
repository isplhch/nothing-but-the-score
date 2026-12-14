package nbts;

import it.unisa.dia.gas.jpbc.Element;
import it.unisa.dia.gas.jpbc.Field;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.math.BigInteger;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.locks.LockSupport;

/**
 * End-to-end latency over loopback TCP. EC, DP and CP run as threads and exchange serialized elements;
 * a one-way delay (optionally with jitter) is added before every send.
 *   naive-1t, opt-maxT:  EC -(y, tpk)-> DP -(tk_y)-> CP -(ct_out)-> EC
 *   opt-maxT-blind:      EC -(u, tpk)-> DP -(W)-> CP -(ct_out)-> EC
 * The BlindIssue offline state is prepared once per (protocol, n) and reused for the timed queries;
 * its cost is measured by the blindissue command.
 */
public final class E2E {
    private E2E() {}

    static final Map<Integer, double[]> partyMs = new ConcurrentHashMap<>();   // qid -> {issue, eval, unmask}

    /** Offline state of BlindIssue, prepared once per (protocol, n) for the timed online runs. */
    static final class BlindState {
        Proto.Blind bl; BlindIssue.Key key; BlindIssue.Mask m; BlindIssue.Prepared st; Element[] P; double offlineMs;
    }

    static BlindState prepareBlind(Grp G, Proto p, int n, int th) {
        BlindState bs = new BlindState();
        long t0 = System.nanoTime();
        bs.bl = p.blindFactorGen();
        bs.key = new BlindIssue.Key(G, p.tpkInG1());
        bs.m = BlindIssue.cpMask(bs.key, bs.bl.tpk, n, th);
        bs.st = BlindIssue.dpOffline(p, bs.key, bs.m, th);
        bs.P = BlindIssue.cpPrecompute(bs.key, bs.st.hatA, th);
        bs.offlineMs = Out.ms(System.nanoTime() - t0);
        return bs;
    }

    static void sleepMs(double ms) {
        if (ms <= 0) return;
        long end = System.nanoTime() + (long) (ms * 1e6);
        while (true) {
            long left = end - System.nanoTime();
            if (left <= 0) return;
            if (left > 200_000) LockSupport.parkNanos(left - 100_000);
        }
    }

    static void writeElems(DataOutputStream o, Element... es) throws IOException {
        o.writeInt(es.length);
        for (Element e : es) { byte[] b = e.toBytes(); o.writeInt(b.length); o.write(b); }
    }

    static Element[] readElems(DataInputStream in, Field f) throws IOException {
        int k = in.readInt();
        Element[] es = new Element[k];
        for (int i = 0; i < k; i++) {
            byte[] b = new byte[in.readInt()];
            in.readFully(b);
            Element e = f.newElement();
            e.setFromBytes(b);
            es[i] = e.getImmutable();
        }
        return es;
    }

    public static void run(Grp G, Map<String, String> opts, String OUT, long DELTA, Random rnd) throws Exception {
        int[] ns = Bench.optInts("ns", "16,32,64,128,256,512");
        String[] owdS = Bench.opt("owd", "0,5,7.5").split(",");
        double jitter = Double.parseDouble(Bench.opt("jitter", "0"));
        int reps = Bench.optInt("reps", 10);
        int tailReps = Bench.optInt("tail_reps", 0);        // more repetitions for small n (tail latency)
        int tailMaxN = Bench.optInt("tail_max_n", 0);
        int naiveMaxN = Bench.optInt("naive_max_n", 64);
        boolean blindOn = Bench.optInt("blind", 1) != 0;
        int maxT = Bench.maxThreads();
        Bench.warmup(Bench.optInt("warmup", 20));
        try (Out out = new Out(OUT, "e2e.csv", "protocol,n,config,threads,owd_ms,rep,ms_e2e,ms_issue,ms_eval,ms_retrieve,ms_network_and_io,ok,fixedbase_issue,ms_unmask")) {
            for (String name : Bench.opt("protocols", "L-DP,HA-DP").split(",")) {
                for (int n : ns) {
                    Proto p = Bench.make(name, n);
                    p.setup(maxT);
                    long R = Data.rBoundEmbedding(n, DELTA);
                    long[][] xy = Data.embeddingPair(n, DELTA, 0.8, rnd);
                    Proto.Ct ct = p.encrypt(Data.big(xy[0]), true, maxT);
                    for (String cfg : new String[]{"naive-1t", "opt-maxT", "opt-maxT-blind"}) {
                        if (cfg.equals("naive-1t") && n > naiveMaxN) continue;
                        boolean blind = cfg.endsWith("-blind");
                        if (blind && !blindOn) continue;
                        boolean opt = cfg.startsWith("opt");
                        int th = opt ? maxT : 1;
                        BlindState bs = blind ? prepareBlind(G, p, n, th) : null;
                        if (blind) Bench.log("e2e %s n=%d BlindIssue offline state prepared in %.1f s (untimed)", name, n, bs.offlineMs / 1000);
                        for (String ow : owdS) {
                            double owd = Double.parseDouble(ow);
                            int rr = (opt && n <= tailMaxN) ? Math.max(reps, tailReps) : reps;
                            runConfig(G, p, ct, xy, R, n, opt, th, owd, jitter, rr, rnd, out, name, cfg, bs);
                            Bench.log("e2e %s n=%d %s owd=%.1fms", name, n, cfg, owd);
                        }
                    }
                }
            }
        }
    }

    static void runConfig(Grp G, Proto p, Proto.Ct ct, long[][] xy, long R, int n, boolean opt, int th,
                          double owd, double jitter, int reps, Random rnd, Out out, String name, String cfg,
                          BlindState bs) throws Exception {
        final boolean blind = bs != null;
        final Random jr = new Random(rnd.nextLong());
        final java.util.function.DoubleSupplier delay = () -> owd + (jitter > 0 ? -jitter * Math.log(1 - jr.nextDouble()) : 0);
        boolean tpkG1 = p.tpkInG1();
        // a fixed-base table for a fresh tpk pays off only with enough exponentiations per worker (about 6-8)
        final boolean preIssue = opt && (p.tokenG1() + p.tokenG2()) / Math.max(1, th) >= 8;
        Field tkFieldA = (p instanceof LDP) ? G.G1 : G.G2;
        Field tpkField = tpkG1 ? G.G1 : G.G2;
        InetAddress lo = InetAddress.getLoopbackAddress();
        try (ServerSocket dpSrv = new ServerSocket(0, 1, lo); ServerSocket cpSrv = new ServerSocket(0, 1, lo); ServerSocket ecSrv = new ServerSocket(0, 1, lo)) {
            // DP
            Thread dp = new Thread(() -> {
                try (Socket in = dpSrv.accept(); Socket toCp = new Socket(lo, cpSrv.getLocalPort())) {
                    in.setTcpNoDelay(true); toCp.setTcpNoDelay(true);
                    DataInputStream din = new DataInputStream(new BufferedInputStream(in.getInputStream()));
                    DataOutputStream dout = new DataOutputStream(new BufferedOutputStream(toCp.getOutputStream()));
                    while (true) {
                        int qid = din.readInt();
                        if (qid < 0) { dout.writeInt(-1); dout.flush(); return; }
                        int k = din.readInt();
                        BigInteger[] y = new BigInteger[k];
                        if (blind) {                    // masked query u = y + r (full-size Z_p elements)
                            for (int i = 0; i < k; i++) { byte[] b = new byte[din.readInt()]; din.readFully(b); y[i] = new BigInteger(b); }
                        } else {
                            for (int i = 0; i < k; i++) y[i] = BigInteger.valueOf(din.readLong());
                        }
                        Element tpk = readElems(din, tpkField)[0];
                        long a = System.nanoTime();
                        Element[] first, second;
                        if (blind) {
                            first = BlindIssue.dpOnline(p, bs.st, y, preIssue, th);
                            second = bs.st.lt.indep;
                        } else {
                            Proto.Tok tk = p.issueToken(y, tpk, preIssue, th);
                            first = tk.a; second = tk.b;
                        }
                        double ms = Out.ms(System.nanoTime() - a);
                        partyMs.computeIfAbsent(qid, q -> new double[3])[0] = ms;
                        sleepMs(delay.getAsDouble());
                        dout.writeInt(qid);
                        writeElems(dout, first);
                        writeElems(dout, second);
                        dout.flush();
                    }
                } catch (IOException e) { throw new RuntimeException(e); }
            }, "DP");
            // CP
            Thread cp = new Thread(() -> {
                try (Socket in = cpSrv.accept(); Socket toEc = new Socket(lo, ecSrv.getLocalPort())) {
                    in.setTcpNoDelay(true); toEc.setTcpNoDelay(true);
                    DataInputStream din = new DataInputStream(new BufferedInputStream(in.getInputStream()));
                    DataOutputStream dout = new DataOutputStream(new BufferedOutputStream(toEc.getOutputStream()));
                    while (true) {
                        int qid = din.readInt();
                        if (qid < 0) { dout.writeInt(-1); dout.flush(); return; }
                        Element[] first = readElems(din, tkFieldA), second = readElems(din, tkFieldA);
                        long a0 = System.nanoTime();
                        Proto.Tok tk;
                        if (blind) tk = BlindIssue.cpFinish(p, first, bs.P, second, th);   // K = W * hatA^{sk}
                        else { tk = new Proto.Tok(); tk.a = first; tk.b = second; }
                        long a = System.nanoTime();
                        Proto.Out o = p.cloudEval(tk, ct, opt, th);
                        double ms = Out.ms(System.nanoTime() - a);
                        double[] pm = partyMs.computeIfAbsent(qid, q -> new double[3]);
                        pm[1] = ms;
                        pm[2] = Out.ms(a - a0);
                        sleepMs(delay.getAsDouble());
                        dout.writeInt(qid);
                        writeElems(dout, o.D1, o.D2);
                        dout.flush();
                    }
                } catch (IOException e) { throw new RuntimeException(e); }
            }, "CP");
            dp.setDaemon(true); cp.setDaemon(true);
            dp.start(); cp.start();
            // EC
            try (Socket toDp = new Socket(lo, dpSrv.getLocalPort()); Socket fromCp = ecSrv.accept()) {
                toDp.setTcpNoDelay(true); fromCp.setTcpNoDelay(true);
                DataOutputStream eout = new DataOutputStream(new BufferedOutputStream(toDp.getOutputStream()));
                DataInputStream ein = new DataInputStream(new BufferedInputStream(fromCp.getInputStream()));
                long s = Data.dot(xy[0], xy[1]);
                int warm = 2;
                for (int q = 0; q < reps + warm; q++) {
                    // offline pool of blinding factors: not on the critical path (blind config: see BlindState)
                    Proto.Blind bl = blind ? bs.bl : p.blindFactorGen();
                    long t0 = System.nanoTime();
                    BigInteger[] u = blind ? BlindIssue.ecMask(G, Data.big(xy[1]), bs.m.r) : null;
                    sleepMs(delay.getAsDouble());
                    eout.writeInt(q);
                    eout.writeInt(n);
                    if (blind) for (BigInteger v : u) { byte[] b = v.toByteArray(); eout.writeInt(b.length); eout.write(b); }
                    else for (long v : xy[1]) eout.writeLong(v);
                    writeElems(eout, bl.tpk);
                    eout.flush();
                    int qid = ein.readInt();
                    Element[] d = readElems(ein, G.GT);
                    Proto.Out o = new Proto.Out();
                    o.D1 = d[0]; o.D2 = d[1];
                    long t1 = System.nanoTime();
                    Proto.Retrieved r = p.localRetrieve(bl, o, R, null);
                    long t2 = System.nanoTime();
                    if (q >= warm) {
                        double[] pm = partyMs.getOrDefault(qid, new double[3]);
                        double e2e = Out.ms(t2 - t0), ret = Out.ms(t2 - t1);
                        out.row(name, n, cfg, th, owd, q - warm, e2e, pm[0], pm[1], ret, e2e - pm[0] - pm[1] - pm[2] - ret,
                                r.s != null && r.s == s, preIssue, pm[2]);
                    }
                    partyMs.remove(qid);
                }
                eout.writeInt(-1);
                eout.flush();
                ein.readInt();
            }
            dp.join(10000); cp.join(10000);
        }
    }
}
