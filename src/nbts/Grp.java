package nbts;

import it.unisa.dia.gas.jpbc.Element;
import it.unisa.dia.gas.jpbc.ElementPowPreProcessing;
import it.unisa.dia.gas.jpbc.Field;
import it.unisa.dia.gas.jpbc.Pairing;
import it.unisa.dia.gas.jpbc.Point;
import it.unisa.dia.gas.plaf.jpbc.pairing.PairingFactory;

import java.math.BigInteger;
import java.security.SecureRandom;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.ArrayList;
import java.util.List;

/** JPBC pairing (Type D, MNT224), pure Java. Returned elements are immutable and can be shared between threads. */
public final class Grp {
    public final Pairing e;
    public final Field Zr, G1, G2, GT;
    public final BigInteger r;
    public final Element g1, g2;
    public final SecureRandom rnd = new SecureRandom();

    public Grp(String paramsPath) {
        PairingFactory.getInstance().setUsePBCWhenPossible(false); // pure Java
        e = PairingFactory.getPairing(paramsPath);
        Zr = e.getZr(); G1 = e.getG1(); G2 = e.getG2(); GT = e.getGT();
        r = Zr.getOrder();
        Element a = G1.newRandomElement();
        while (a.isZero()) a = G1.newRandomElement();
        Element b = G2.newRandomElement();
        while (b.isZero()) b = G2.newRandomElement();
        g1 = a.getImmutable();
        g2 = b.getImmutable();
    }

    /** Uniform element of Z_r^*. */
    public BigInteger randZr() {
        BigInteger v;
        do { v = new BigInteger(r.bitLength() + 64, rnd).mod(r); } while (v.signum() == 0);
        return v;
    }

    public BigInteger inv(BigInteger v) { return v.mod(r).modInverse(r); }

    /** Plain square-and-multiply exponentiation (JPBC default); exponent reduced mod r. */
    public static Element pow(Element base, BigInteger exp, BigInteger r) {
        return base.pow(exp.mod(r));
    }

    /** Exponentiate a fixed base to many exponents, optionally with JPBC fixed-base pre-processing,
     *  optionally in parallel. Returns immutable elements. */
    public Element[] powMany(Element base, BigInteger[] exps, boolean preprocess, int threads) {
        final Element[] out = new Element[exps.length];
        final ElementPowPreProcessing pp = preprocess ? base.getElementPowPreProcessing() : null;
        Runnable[] jobs = new Runnable[exps.length];
        for (int i = 0; i < exps.length; i++) {
            final int k = i;
            jobs[i] = () -> {
                Element v = (pp != null) ? pp.pow(exps[k].mod(r)) : base.pow(exps[k].mod(r));
                out[k] = v.getImmutable();
            };
        }
        Par.run(jobs, threads);
        return out;
    }

    public int bytesG1() { return G1.getLengthInBytes(); }
    public int bytesG2() { return G2.getLengthInBytes(); }
    public int bytesGT() { return GT.getLengthInBytes(); }
    public int bytesZr() { return Zr.getLengthInBytes(); }
    public int bytesG1c() { return ((Point) g1.duplicate()).getLengthInBytesCompressed(); }
    public int bytesG2c() { return ((Point) g2.duplicate()).getLengthInBytesCompressed(); }

    /** Fixed-size thread pool; threads <= 1 runs inline. */
    public static final class Par {
        private static ExecutorService pool;
        private static int poolSize = -1;

        static synchronized ExecutorService pool(int threads) {
            if (pool == null || poolSize != threads) {
                if (pool != null) pool.shutdownNow();
                pool = Executors.newFixedThreadPool(threads, r -> {
                    Thread t = new Thread(r, "nbts-worker");
                    t.setDaemon(true);
                    return t;
                });
                poolSize = threads;
            }
            return pool;
        }

        /** Runs jobs on `threads` workers (contiguous chunks); inline if threads<=1. */
        public static void run(Runnable[] jobs, int threads) {
            if (threads <= 1 || jobs.length <= 1) {
                for (Runnable j : jobs) j.run();
                return;
            }
            int t = Math.min(threads, jobs.length);
            ExecutorService ex = pool(threads);
            List<Future<?>> fs = new ArrayList<>();
            int per = (jobs.length + t - 1) / t;
            for (int c = 0; c < t; c++) {
                final int lo = c * per, hi = Math.min(jobs.length, lo + per);
                if (lo >= hi) break;
                fs.add(ex.submit(() -> { for (int i = lo; i < hi; i++) jobs[i].run(); }));
            }
            try { for (Future<?> f : fs) f.get(); }
            catch (Exception ex2) { throw new RuntimeException(ex2); }
        }

        public static synchronized void shutdown() {
            if (pool != null) { pool.shutdownNow(); pool = null; poolSize = -1; }
        }
    }
}
