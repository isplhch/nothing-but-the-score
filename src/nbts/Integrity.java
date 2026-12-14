package nbts;

import it.unisa.dia.gas.jpbc.Element;

import java.math.BigInteger;
import java.util.Random;

/**
 * Optional integrity tag: x~ = (x, tau_j), y~ = (y, c), and the EC knows tau_j c. The EC accepts only
 * if D^{1/z} base^{-tau_j c} decodes into [-R, R].
 * run(...) plays one honest query and the manipulations below, with the tag (dimension n+1) or, for
 * comparison, without it (tagged = false).
 */
public final class Integrity {
    private Integrity() {}

    public static final class Case {
        public boolean honestOk;
        public boolean substitutionAccepted;  // evaluated against another record; EC accepted a wrong value
        public boolean scalingAccepted;       // blinded component inverted (s -> -s); EC accepted
        public boolean replayAccepted;        // old answer replayed for a new query (same z); EC accepted
        public boolean replayFreshZAccepted;  // old answer replayed for a new query with a fresh z; EC accepted
        public boolean scale2Accepted;        // blinded component squared (s -> 2s); EC accepted a wrong value
        public boolean garbageAccepted;       // random G_T elements; EC accepted something
        public boolean ctTamperAccepted;      // CP evaluated a tampered ciphertext; EC accepted a wrong value
    }

    public static Case run(Proto p, int n, long R, Random rnd) {
        return run(p, n, R, rnd, true);
    }

    public static Case run(Proto p, int n, long R, Random rnd, boolean tagged) {
        Grp g = p.g;
        long delta = 128;
        long[][] xy = Data.embeddingPair(n, delta, 0.5 + 0.45 * rnd.nextDouble(), rnd);
        long[] x1 = Data.quantize(Data.unit(n, rnd), delta);
        long[] y2 = Data.embeddingPair(n, delta, 0.9, rnd)[1];
        BigInteger tau0 = g.randZr(), tau1 = g.randZr(), c1 = g.randZr(), c2 = g.randZr();
        Proto.Ct ct0 = p.encrypt(tagged ? Data.append(xy[0], tau0) : Data.big(xy[0]), true, 1);
        Proto.Ct ct1 = p.encrypt(tagged ? Data.append(x1, tau1) : Data.big(x1), true, 1);
        Proto.Blind bl = p.blindFactorGen();             // the same z for both queries (same-z replay below)
        Proto.Tok tk1 = p.issueToken(tagged ? Data.append(xy[1], c1) : Data.big(xy[1]), bl.tpk, true, 1);
        Proto.Tok tk2 = p.issueToken(tagged ? Data.append(y2, c2) : Data.big(y2), bl.tpk, true, 1);
        BigInteger off1 = tagged ? tau0.multiply(c1).mod(g.r) : null;
        BigInteger off2 = tagged ? tau0.multiply(c2).mod(g.r) : null;
        long s1 = Data.dot(xy[0], xy[1]);
        long s2 = Data.dot(xy[0], y2);

        Case cs = new Case();
        Proto.Out honest = p.cloudEval(tk1, ct0, true, 1);
        Proto.Retrieved r = p.localRetrieve(bl, honest, R, off1);
        cs.honestOk = r.s != null && r.s == s1;

        Proto.Out sub = p.cloudEval(tk1, ct1, true, 1);   // wrong record
        r = p.localRetrieve(bl, sub, R, off1);
        cs.substitutionAccepted = r.s != null && r.s != s1;

        Proto.Out neg = new Proto.Out();                   // invert the component carrying z*s
        boolean ldp = p instanceof LDP;
        neg.D1 = ldp ? honest.D1 : honest.D1.invert().getImmutable();
        neg.D2 = ldp ? honest.D2.invert().getImmutable() : honest.D2;
        r = p.localRetrieve(bl, neg, R, off1);
        cs.scalingAccepted = r.s != null && r.s != s1;

        r = p.localRetrieve(bl, honest, R, off2);          // replay answer of query 1 for query 2
        cs.replayAccepted = r.s != null && r.s != s2;

        // the same replay when query 2 uses a fresh blinding factor z' (fresh z per query)
        Proto.Blind bl2 = p.blindFactorGen();
        r = p.localRetrieve(bl2, honest, R, off2);
        cs.replayFreshZAccepted = r.s != null && r.s != s2;

        Proto.Out sq = new Proto.Out();                    // square the component carrying z*s: s -> 2s
        sq.D1 = ldp ? honest.D1 : honest.D1.duplicate().square().getImmutable();
        sq.D2 = ldp ? honest.D2.duplicate().square().getImmutable() : honest.D2;
        r = p.localRetrieve(bl, sq, R, off1);
        cs.scale2Accepted = r.s != null && r.s != s1;

        Proto.Ct tam = new Proto.Ct();                     // tamper with one vector component of the ciphertext
        tam.a = ct0.a.clone();
        tam.b = ct0.b.clone();
        Element[] vec = ldp ? tam.b : tam.a;
        vec[0] = vec[0].duplicate().mul(vec[0].getField().newRandomElement()).getImmutable();
        r = p.localRetrieve(bl, p.cloudEval(tk1, tam, true, 1), R, off1);
        cs.ctTamperAccepted = r.s != null && r.s != s1;

        Proto.Out garbage = new Proto.Out();
        Element gt = g.e.pairing(g.g1, g.g2).getImmutable();
        garbage.D1 = gt.pow(g.randZr()).getImmutable();
        garbage.D2 = gt.pow(g.randZr()).getImmutable();
        r = p.localRetrieve(bl, garbage, R, off1);
        cs.garbageAccepted = r.s != null;
        return cs;
    }
}
