package nbts;

import it.unisa.dia.gas.jpbc.Element;

import java.math.BigInteger;
import java.util.Arrays;

/**
 * HA-DP on BJK (ePrint 2015/672) with bases of dimension 2n+4.
 *
 *   msk:  B <- GL_{2n+4}, B* = psi (B^{-1})^T;  D <- GL_2, D* = psi (D^{-1})^T
 *   ct_x: C1 = g1^{beta (sum x_i b*_i + b*_{2n+1}) + beta~ (sum x_i b*_{n+i} + b*_{2n+3})},  C2 = g1^{beta d*_1 + beta~ d*_2}
 *   tk_y: K1 = tpk^{alpha (sum y_i b_i + b_{2n+2}) + alpha~ (sum y_i b_{n+i} + b_{2n+4})},  K2 = g2^{alpha d_1 + alpha~ d_2}
 *   eval: D1 = e(C1, K1), D2 = e(C2, K2);  retrieve: s with D2^s = D1^{1/z}
 *
 * Indices in the code are 0-based (b_{2n+1} is row 2n).
 */
public final class HADP extends Proto {
    private BigInteger[][] B, Bs, D, Ds;
    private final int N;    // basis dimension 2n + 4

    public HADP(Grp g, int n) { super(g, n); N = 2 * n + 4; }

    @Override public String name() { return "HA-DP"; }

    @Override public void setup(int threads) {
        BigInteger psi = g.randZr();
        ModMat.Inv ib = ModMat.randomInvertible(N, g.r, g.rnd, threads);
        ModMat.Inv id = ModMat.randomInvertible(2, g.r, g.rnd, 1);
        B = ib.B; D = id.B;
        Bs = ModMat.scaledTranspose(ib.Binv, psi, g.r);
        Ds = ModMat.scaledTranspose(id.Binv, psi, g.r);
    }

    @Override public Ct encrypt(BigInteger[] x, boolean pre, int threads) {
        BigInteger beta = g.randZr(), betaT = g.randZr();
        BigInteger[] v1 = ModMat.vecMat(x, Bs, 0, g.r, threads);     // sum x_i b*_i
        BigInteger[] v2 = ModMat.vecMat(x, Bs, n, g.r, threads);     // sum x_i b*_{n+i}
        BigInteger[] exps = new BigInteger[N + 2];
        for (int k = 0; k < N; k++)
            exps[k] = beta.multiply(v1[k].add(Bs[2 * n][k]))               // + anchor b*_{2n+1}
                    .add(betaT.multiply(v2[k].add(Bs[2 * n + 2][k])))      // + anchor b*_{2n+3}
                    .mod(g.r);
        for (int k = 0; k < 2; k++) exps[N + k] = beta.multiply(Ds[0][k]).add(betaT.multiply(Ds[1][k])).mod(g.r);
        Element[] all = g.powMany(g.g1, exps, pre, threads);
        Ct ct = new Ct();
        ct.a = Arrays.copyOfRange(all, 0, N);
        ct.b = new Element[]{all[N], all[N + 1]};
        return ct;
    }

    @Override public Blind blindFactorGen() {
        Blind b = new Blind();
        b.z = g.randZr();
        b.zinv = g.inv(b.z);
        b.tpk = g.g2.pow(b.z).getImmutable();
        return b;
    }

    @Override public Element tpkIdentity() { return g.g2; }

    @Override public LinTok tokenRandomness(int threads) {
        BigInteger alpha = g.randZr(), alphaT = g.randZr();
        LinTok lt = new LinTok();
        lt.rho = new BigInteger[]{alpha, alphaT};
        lt.offset = new BigInteger[N];                                    // anchors alpha b_{2n+2} + alpha~ b_{2n+4}
        for (int k = 0; k < N; k++)
            lt.offset[k] = alpha.multiply(B[2 * n + 1][k]).add(alphaT.multiply(B[2 * n + 3][k])).mod(g.r);
        BigInteger t0 = alpha.multiply(D[0][0]).add(alphaT.multiply(D[1][0])).mod(g.r);
        BigInteger t1 = alpha.multiply(D[0][1]).add(alphaT.multiply(D[1][1])).mod(g.r);
        lt.indep = new Element[]{ g.g2.pow(t0).getImmutable(), g.g2.pow(t1).getImmutable() };   // K2
        return lt;
    }

    @Override public int linDim() { return N; }

    /** K1 exponents: alpha (y B_top) + alpha~ (y B_bot) + anchors. */
    @Override public BigInteger[] linExp(LinTok lt, BigInteger[] y, int threads) {
        BigInteger[] w1 = ModMat.vecMat(y, B, 0, g.r, threads);
        BigInteger[] w2 = ModMat.vecMat(y, B, n, g.r, threads);
        BigInteger a = lt.rho[0], aT = lt.rho[1];
        BigInteger[] w = new BigInteger[N];
        for (int k = 0; k < N; k++) w[k] = a.multiply(w1[k]).add(aT.multiply(w2[k])).add(lt.offset[k]).mod(g.r);
        return w;
    }

    /** A_{ik} = alpha B[i][k] + alpha~ B[n+i][k]  (n x (2n+4)). */
    @Override public BigInteger[][] linMatrix(LinTok lt, int threads) {
        final BigInteger a = lt.rho[0], aT = lt.rho[1];
        final BigInteger[][] A = new BigInteger[n][N];
        Runnable[] jobs = new Runnable[n];
        for (int i = 0; i < n; i++) {
            final int ii = i;
            jobs[i] = () -> {
                for (int k = 0; k < N; k++) A[ii][k] = a.multiply(B[ii][k]).add(aT.multiply(B[n + ii][k])).mod(g.r);
            };
        }
        Grp.Par.run(jobs, threads);
        return A;
    }

    @Override public Tok place(Element[] tpkPart, Element[] indep) {
        Tok tk = new Tok();
        tk.a = tpkPart;      // K1 (2n+4 powers of tpk)
        tk.b = indep;        // K2
        return tk;
    }

    @Override public Out cloudEval(Tok tk, Ct ct, boolean prod, int threads) {
        Element[] res = pairProducts(new Element[][]{ct.a, ct.b}, new Element[][]{tk.a, tk.b}, prod, threads);
        Out o = new Out();
        o.D1 = res[0]; o.D2 = res[1];
        return o;
    }

    @Override public Retrieved localRetrieve(Blind b, Out o, long R, BigInteger offset) {
        return bsgs(o.D2, o.D1, b.zinv, R, offset);           // D2^s = D1^{1/z}
    }

    @Override protected Retrieved solve(Out o, BigInteger zinv, long R, BigInteger offset) {
        return bsgs(o.D2, o.D1, zinv, R, offset);
    }

    @Override public int tokenG1() { return 0; }
    @Override public int tokenG2() { return N + 2; }
    @Override public int ctG1() { return N + 2; }
    @Override public int ctG2() { return 0; }
    @Override public boolean tpkInG1() { return false; }
}
