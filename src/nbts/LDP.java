package nbts;

import it.unisa.dia.gas.jpbc.Element;

import java.math.BigInteger;

/**
 * L-DP: KLMM with the key scaled by the client's z (tpk = z G1).
 *
 *   msk:  B <- GL_n(Z_r), B* = det(B) (B^{-1})^T
 *   ct_x: C1 = g2^beta, C2_j = g2^{beta (x B*)_j}
 *   tk_y: K1 = g1^{alpha det B}, K2_j = tpk^{alpha (y B)_j}
 *   eval: D1 = e(K1, C1), D2 = prod_j e(K2_j, C2_j) = D1^{z <x,y>};  retrieve: s with D1^s = D2^{1/z}
 */
public final class LDP extends Proto {
    private BigInteger[][] B, Bs;
    private BigInteger detB;

    public LDP(Grp g, int n) { super(g, n); }

    @Override public String name() { return "L-DP"; }

    @Override public void setup(int threads) {
        ModMat.Inv inv = ModMat.randomInvertible(n, g.r, g.rnd, threads);
        B = inv.B; detB = inv.det;
        Bs = ModMat.scaledTranspose(inv.Binv, detB, g.r);
    }

    @Override public Ct encrypt(BigInteger[] x, boolean pre, int threads) {
        BigInteger beta = g.randZr();
        BigInteger[] v = ModMat.scale(ModMat.vecMat(x, Bs, 0, g.r, threads), beta, g.r);
        BigInteger[] exps = new BigInteger[n + 1];
        exps[0] = beta;
        System.arraycopy(v, 0, exps, 1, n);
        Element[] all = g.powMany(g.g2, exps, pre, threads);
        Ct ct = new Ct();
        ct.a = new Element[]{all[0]};
        ct.b = new Element[n];
        System.arraycopy(all, 1, ct.b, 0, n);
        return ct;
    }

    @Override public Blind blindFactorGen() {
        Blind b = new Blind();
        b.z = g.randZr();
        b.zinv = g.inv(b.z);
        b.tpk = g.g1.pow(b.z).getImmutable();
        return b;
    }

    @Override public Element tpkIdentity() { return g.g1; }

    @Override public LinTok tokenRandomness(int threads) {
        BigInteger alpha = g.randZr();
        LinTok lt = new LinTok();
        lt.rho = new BigInteger[]{alpha};
        lt.offset = null;
        // K1 = g1^{alpha det B}: a power of the fixed generator, independent of y
        lt.indep = new Element[]{ g.g1.pow(alpha.multiply(detB).mod(g.r)).getImmutable() };
        return lt;
    }

    @Override public int linDim() { return n; }

    /** K2 = tpk^{alpha (y B)}: exponents alpha * (y B). */
    @Override public BigInteger[] linExp(LinTok lt, BigInteger[] y, int threads) {
        return ModMat.scale(ModMat.vecMat(y, B, 0, g.r, threads), lt.rho[0], g.r);
    }

    /** A = alpha * B  (n x n). */
    @Override public BigInteger[][] linMatrix(LinTok lt, int threads) {
        final BigInteger a = lt.rho[0];
        final BigInteger[][] A = new BigInteger[n][];
        Runnable[] jobs = new Runnable[n];
        for (int i = 0; i < n; i++) {
            final int ii = i;
            jobs[i] = () -> A[ii] = ModMat.scale(B[ii], a, g.r);
        }
        Grp.Par.run(jobs, threads);
        return A;
    }

    @Override public Tok place(Element[] tpkPart, Element[] indep) {
        Tok tk = new Tok();
        tk.a = indep;        // K1
        tk.b = tpkPart;      // K2 (n powers of tpk)
        return tk;
    }

    @Override public Out cloudEval(Tok tk, Ct ct, boolean prod, int threads) {
        Element[] res = pairProducts(new Element[][]{tk.a, tk.b}, new Element[][]{ct.a, ct.b}, prod, threads);
        Out o = new Out();
        o.D1 = res[0]; o.D2 = res[1];
        return o;
    }

    @Override public Retrieved localRetrieve(Blind b, Out o, long R, BigInteger offset) {
        return bsgs(o.D1, o.D2, b.zinv, R, offset);           // D1^s = D2^{1/z}
    }

    @Override protected Retrieved solve(Out o, BigInteger zinv, long R, BigInteger offset) {
        return bsgs(o.D1, o.D2, zinv, R, offset);
    }

    @Override public int tokenG1() { return n + 1; }
    @Override public int tokenG2() { return 0; }
    @Override public int ctG1() { return 0; }
    @Override public int ctG2() { return n + 1; }
    @Override public boolean tpkInG1() { return true; }
}
