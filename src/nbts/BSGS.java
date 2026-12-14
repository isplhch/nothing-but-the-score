package nbts;

import it.unisa.dia.gas.jpbc.Element;

import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.util.HashMap;

/** Baby-step giant-step: finds s in [-R, R] with base^s = target, or returns null. */
public final class BSGS {
    private BSGS() {}

    public static final class Result {
        public Long s;          // recovered exponent, or null (= reject / out of range)
        public long mults;      // G_T multiplications performed (baby + giant)
        public int m;           // table size
    }

    private static ByteBuffer key(Element e) { return ByteBuffer.wrap(e.toBytes()); }

    public static Result solve(Element base, Element target, long R) {
        Result res = new Result();
        long span = 2 * R + 1;
        int m = (int) Math.ceil(Math.sqrt((double) span));
        res.m = m;
        HashMap<ByteBuffer, Integer> table = new HashMap<>(4 * m / 3 + 2);
        Element b = base.getImmutable();
        Element cur = base.getField().newOneElement().getImmutable();
        for (int j = 0; j < m; j++) {
            table.putIfAbsent(key(cur), j);
            cur = cur.mul(b);
            res.mults++;
        }
        Element giant = cur.invert().getImmutable();                    // base^{-m}
        Element T = target.getImmutable().mul(b.pow(BigInteger.valueOf(R))).getImmutable(); // exponent t = s + R
        long maxI = span / m + 1;
        for (long i = 0; i <= maxI; i++) {
            Integer j = table.get(key(T));
            if (j != null) {
                long t = i * (long) m + j;
                if (t < span) { res.s = t - R; return res; }
            }
            T = T.mul(giant);
            res.mults++;
        }
        res.s = null;
        return res;
    }
}
