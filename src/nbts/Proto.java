package nbts;

import it.unisa.dia.gas.jpbc.Element;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.List;

/**
 * Common part of L-DP and HA-DP: Setup and Encrypt (DP), BlindFactorGen (EC), IssueToken (DP),
 * CloudEval (CP) and LocalRetrieve (EC). BlindIssue is in BlindIssue.java.
 */
public abstract class Proto {
    public final Grp g;
    public final int n;           // vector dimension seen by the scheme (n, or n+1 with the integrity tag)

    protected Proto(Grp g, int n) { this.g = g; this.n = n; }

    public abstract String name();
    public abstract void setup(int threads);
    public abstract Ct encrypt(BigInteger[] x, boolean preprocess, int threads);
    public abstract Blind blindFactorGen();

    // A token is tpk^{yA + offset} (dim elements) plus a few y-independent elements; A depends on the
    // token randomness.

    /** Fresh token randomness and the y-independent parts of the token. */
    public static final class LinTok {
        public BigInteger[] rho;     // alpha (L-DP) or (alpha, alpha~) (HA-DP)
        public BigInteger[] offset;  // y-independent exponent added to the tpk-part (HA-DP anchors), or null
        public Element[] indep;      // y-independent token elements (L-DP: K1 in G1; HA-DP: K2 in G2)
    }
    public abstract LinTok tokenRandomness(int threads);
    /** Number of tpk-powered token elements (L-DP: n; HA-DP: 2n+4). */
    public abstract int linDim();
    /** Exponents of the tpk-part for query y:  y A + offset  (length linDim()). */
    public abstract BigInteger[] linExp(LinTok lt, BigInteger[] y, int threads);
    /** The matrix A (n x linDim()) for this randomness, as scalars mod r. */
    public abstract BigInteger[][] linMatrix(LinTok lt, int threads);
    /** Arrange the tpk-part and the y-independent elements into the token layout of the protocol. */
    public abstract Tok place(Element[] tpkPart, Element[] indep);

    /** IssueToken(msk, y, tpk), the reference issuance in which the DP sees y. */
    public Tok issueToken(BigInteger[] y, Element tpk, boolean preprocess, int threads) {
        LinTok lt = tokenRandomness(threads);
        BigInteger[] w = linExp(lt, y, threads);
        return place(g.powMany(tpk.getImmutable(), w, preprocess, threads), lt.indep);
    }

    public abstract Out cloudEval(Tok tk, Ct ct, boolean productPairing, int threads);
    /** Recover s from ct_out. offset (may be null) is the known tag term tau*c of the integrity extension. */
    public abstract Retrieved localRetrieve(Blind b, Out o, long R, BigInteger offset);
    /** Unblinded token (z = 1) for the non-outsourced baseline in which the EC decrypts itself. */
    public abstract Element tpkIdentity();
    /** The non-outsourced baseline decryption, run entirely at the EC: pairings + BSGS. */
    public Retrieved baselineDecrypt(Tok skUnblinded, Ct ct, long R, boolean productPairing) {
        long t0 = System.nanoTime();
        Out o = cloudEval(skUnblinded, ct, productPairing, 1);
        long t1 = System.nanoTime();
        Retrieved r = solve(o, BigInteger.ONE, R, null);
        r.nsPairing = t1 - t0;
        return r;
    }
    protected abstract Retrieved solve(Out o, BigInteger zinv, long R, BigInteger offset);

    // sizes, in group elements
    public abstract int tokenG1();
    public abstract int tokenG2();
    public abstract int ctG1();
    public abstract int ctG2();
    public abstract boolean tpkInG1();

    public static final class Ct { public Element[] a, b; }
    public static final class Tok { public Element[] a, b; }
    public static final class Out { public Element D1, D2; }
    public static final class Blind { public BigInteger z, zinv; public Element tpk; }
    public static final class Retrieved {
        public Long s; public long mults; public int m;
        public long nsExp, nsBsgs, nsPairing;
    }


    /** Products of pairings for several groups of pairs, executed on `threads` workers.
     *  pairs[k] = {G1 elements, G2 elements}; returns one G_T element per group. */
    protected Element[] pairProducts(Element[][] g1s, Element[][] g2s, boolean prod, int threads) {
        final int groups = g1s.length;
        final Element[] res = new Element[groups];
        int total = 0;
        for (Element[] a : g1s) total += a.length;
        int chunk = Math.max(1, (total + Math.max(1, threads) - 1) / Math.max(1, threads));
        List<int[]> spans = new ArrayList<>();          // {group, lo, hi}
        for (int q = 0; q < groups; q++)
            for (int lo = 0; lo < g1s[q].length; lo += chunk)
                spans.add(new int[]{q, lo, Math.min(g1s[q].length, lo + chunk)});
        final Element[] partial = new Element[spans.size()];
        Runnable[] jobs = new Runnable[spans.size()];
        for (int s = 0; s < spans.size(); s++) {
            final int[] sp = spans.get(s);
            final int si = s;
            jobs[s] = () -> partial[si] = pairRange(g1s[sp[0]], g2s[sp[0]], sp[1], sp[2], prod);
        }
        Grp.Par.run(jobs, threads);
        for (int s = 0; s < spans.size(); s++) {
            int q = spans.get(s)[0];
            res[q] = (res[q] == null) ? partial[s] : res[q].mul(partial[s]).getImmutable();
        }
        return res;
    }

    private Element pairRange(Element[] a, Element[] b, int lo, int hi, boolean prod) {
        if (prod) {
            Element[] x = new Element[hi - lo], y = new Element[hi - lo];
            for (int i = lo; i < hi; i++) { x[i - lo] = a[i].duplicate(); y[i - lo] = b[i].duplicate(); }
            return g.e.pairing(x, y).getImmutable();
        }
        Element acc = null;
        for (int i = lo; i < hi; i++) {
            Element p = g.e.pairing(a[i], b[i]).getImmutable();
            acc = (acc == null) ? p : acc.mul(p).getImmutable();
        }
        return acc;
    }

    protected Retrieved bsgs(Element base, Element blindedTarget, BigInteger zinv, long R, BigInteger offset) {
        Retrieved out = new Retrieved();
        long t0 = System.nanoTime();
        Element T = (zinv.equals(BigInteger.ONE)) ? blindedTarget.getImmutable()
                                                  : blindedTarget.getImmutable().pow(zinv.mod(g.r));
        if (offset != null && offset.signum() != 0)
            T = T.mul(base.getImmutable().pow(offset.negate().mod(g.r))).getImmutable();
        long t1 = System.nanoTime();
        BSGS.Result r = BSGS.solve(base, T, R);
        long t2 = System.nanoTime();
        out.s = r.s; out.mults = r.mults; out.m = r.m;
        out.nsExp = t1 - t0; out.nsBsgs = t2 - t1;
        return out;
    }
}
