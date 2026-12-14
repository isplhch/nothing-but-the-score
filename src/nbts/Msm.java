package nbts;

import it.unisa.dia.gas.jpbc.Element;
import it.unisa.dia.gas.jpbc.Field;

import java.math.BigInteger;

/** Multi-scalar multiplication prod_i P_i^{s_i} by the bucket (Pippenger) method, in G1 or G2. */
public final class Msm {
    private Msm() {}

    /** Window width minimizing ceil(bits/c) * (n + 2^{c+1}) group operations. */
    public static int window(int n, int bits) {
        int best = 2;
        double cost = Double.MAX_VALUE;
        for (int c = 2; c <= 14; c++) {
            double v = Math.ceil(bits / (double) c) * (n + Math.pow(2, c + 1));
            if (v < cost) { cost = v; best = c; }
        }
        return best;
    }

    /** prod_i P[i]^{s[i]}; P immutable, s reduced mod the group order. Returns an immutable element. */
    public static Element msm(Field G, Element[] P, BigInteger[] s, int bits) {
        final int n = P.length;
        final int c = window(n, bits);
        final int windows = (bits + c - 1) / c;
        final int nb = (1 << c) - 1;
        Element res = G.newOneElement();
        for (int w = windows - 1; w >= 0; w--) {
            for (int k = 0; k < c; k++) res.square();          // multiplicative notation: doubling
            Element[] bucket = new Element[nb];
            for (int i = 0; i < n; i++) {
                int d = 0;
                for (int k = c - 1; k >= 0; k--) d = (d << 1) | (s[i].testBit(w * c + k) ? 1 : 0);
                if (d != 0) {
                    if (bucket[d - 1] == null) bucket[d - 1] = P[i].duplicate();
                    else bucket[d - 1].mul(P[i]);
                }
            }
            Element acc = G.newOneElement(), sum = G.newOneElement();
            for (int d = nb; d >= 1; d--) {
                if (bucket[d - 1] != null) acc.mul(bucket[d - 1]);
                sum.mul(acc);
            }
            res.mul(sum);
        }
        return res.getImmutable();
    }
}
