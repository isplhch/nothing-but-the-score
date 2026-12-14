package nbts;

import it.unisa.dia.gas.jpbc.Element;
import it.unisa.dia.gas.jpbc.ElementPowPreProcessing;
import it.unisa.dia.gas.jpbc.Field;

import java.math.BigInteger;

/**
 * BlindIssue: the DP issues tk_y on u = y + r and never sees y. Each Mask/Prepared pair is used once.
 *
 *   offline  CP: r, c_i = (g^{t_i}, pk^{t_i} tpk^{r_i})                        -> DP
 *            DP: hatA_k = prod_i c1_i^{A_ik} g^{t'_k}, hatB_k = prod_i c2_i^{A_ik} pk^{t'_k}; hatA -> CP
 *            CP: P_k = hatA_k^{sk}
 *   online   EC: u = y + r mod p                                               -> DP
 *            DP: W_k = tpk^{(uA + offset)_k} / hatB_k                          -> CP
 *            CP: K_k = W_k P_k = tpk^{(yA + offset)_k}
 */
public final class BlindIssue {
    private BlindIssue() {}

    /** The CP's ElGamal key pair in the group of tpk (G1 for L-DP, G2 for HA-DP). */
    public static final class Key {
        public final Grp g;
        public final Field G;
        public final BigInteger sk;
        public final Element gen, pk;
        final ElementPowPreProcessing ppGen, ppPk;

        public Key(Grp g, boolean inG1) {
            this.g = g;
            G = inG1 ? g.G1 : g.G2;
            gen = inG1 ? g.g1 : g.g2;
            sk = g.randZr();
            pk = gen.pow(sk).getImmutable();
            ppGen = gen.getElementPowPreProcessing();
            ppPk = pk.getElementPowPreProcessing();
        }
    }

    /** CP offline output for one future token: r stays with the CP (and the EC); (c1, c2, tpk) go to the DP. */
    public static final class Mask { public BigInteger[] r; public Element[] c1, c2; public Element tpk; }

    /** DP state for one future token after its offline phase; hatA is sent to the CP. */
    public static final class Prepared { public Proto.LinTok lt; public Element tpk; public Element[] hatA, hatBinv; }

    // offline
    public static Mask cpMask(Key key, Element tpk, int n, int threads) {
        final Grp g = key.g;
        final Mask m = new Mask();
        m.tpk = tpk.getImmutable();
        m.r = new BigInteger[n];
        final BigInteger[] t = new BigInteger[n];
        for (int i = 0; i < n; i++) { m.r[i] = g.randZr(); t[i] = g.randZr(); }
        final Element[] tr = g.powMany(m.tpk, m.r, n >= 16, threads);
        m.c1 = new Element[n];
        m.c2 = new Element[n];
        Runnable[] jobs = new Runnable[n];
        for (int i = 0; i < n; i++) {
            final int ii = i;
            jobs[i] = () -> {
                m.c1[ii] = key.ppGen.pow(t[ii]).getImmutable();
                m.c2[ii] = key.ppPk.pow(t[ii]).mul(tr[ii]).getImmutable();
            };
        }
        Grp.Par.run(jobs, threads);
        return m;
    }

    /** DP offline. Uses only (m.c1, m.c2, m.tpk) and the CP's public key: m.r is never read here. */
    public static Prepared dpOffline(Proto p, Key cpPub, Mask m, int threads) {
        final Grp g = p.g;
        final Prepared st = new Prepared();
        st.tpk = m.tpk;
        st.lt = p.tokenRandomness(1);
        final BigInteger[][] A = p.linMatrix(st.lt, threads);
        final int n = p.n, dim = p.linDim(), bits = g.r.bitLength();
        final Element[] c1 = m.c1, c2 = m.c2;
        st.hatA = new Element[dim];
        st.hatBinv = new Element[dim];
        Runnable[] jobs = new Runnable[dim];
        for (int k = 0; k < dim; k++) {
            final int kk = k;
            jobs[k] = () -> {
                BigInteger[] col = new BigInteger[n];
                for (int i = 0; i < n; i++) col[i] = A[i][kk];
                BigInteger tp = g.randZr();                               // re-randomization
                Element a = Msm.msm(cpPub.G, c1, col, bits).duplicate().mul(cpPub.ppGen.pow(tp));
                Element b = Msm.msm(cpPub.G, c2, col, bits).duplicate().mul(cpPub.ppPk.pow(tp));
                st.hatA[kk] = a.getImmutable();
                st.hatBinv[kk] = b.invert().getImmutable();
            };
        }
        Grp.Par.run(jobs, threads);
        return st;
    }

    /** CP offline, after receiving hatA: P_k = hatA_k^{sk}. */
    public static Element[] cpPrecompute(Key key, Element[] hatA, int threads) {
        final Element[] P = new Element[hatA.length];
        Runnable[] jobs = new Runnable[hatA.length];
        for (int k = 0; k < hatA.length; k++) {
            final int kk = k;
            jobs[k] = () -> P[kk] = hatA[kk].pow(key.sk).getImmutable();
        }
        Grp.Par.run(jobs, threads);
        return P;
    }

    // online
    /** EC: u = y + r mod p (no group operation). */
    public static BigInteger[] ecMask(Grp g, BigInteger[] y, BigInteger[] r) {
        BigInteger[] u = new BigInteger[y.length];
        for (int i = 0; i < y.length; i++) u[i] = y[i].add(r[i]).mod(g.r);
        return u;
    }

    /** DP: W_k = tpk^{(uA + offset)_k} * hatB_k^{-1}. The y-independent token parts are st.lt.indep. */
    public static Element[] dpOnline(Proto p, Prepared st, BigInteger[] u, boolean pre, int threads) {
        BigInteger[] w = p.linExp(st.lt, u, threads);
        final Element[] T = p.g.powMany(st.tpk, w, pre, threads);
        final Element[] W = new Element[T.length];
        Runnable[] jobs = new Runnable[T.length];
        for (int k = 0; k < T.length; k++) {
            final int kk = k;
            jobs[k] = () -> W[kk] = T[kk].mul(st.hatBinv[kk]).getImmutable();
        }
        Grp.Par.run(jobs, threads);
        return W;
    }

    /** CP: K_k = W_k * P_k, then the token layout of the protocol. */
    public static Proto.Tok cpFinish(Proto p, Element[] W, Element[] P, Element[] indep, int threads) {
        final Element[] K = new Element[W.length];
        Runnable[] jobs = new Runnable[W.length];
        for (int k = 0; k < W.length; k++) {
            final int kk = k;
            jobs[k] = () -> K[kk] = W[kk].mul(P[kk]).getImmutable();
        }
        Grp.Par.run(jobs, threads);
        return p.place(K, indep);
    }

    /** Reference: the token IssueToken(y) would produce with the same randomness (for correctness checks). */
    public static Proto.Tok direct(Proto p, Prepared st, BigInteger[] y) {
        return p.place(p.g.powMany(st.tpk, p.linExp(st.lt, y, 1), false, 1), st.lt.indep);
    }
}
