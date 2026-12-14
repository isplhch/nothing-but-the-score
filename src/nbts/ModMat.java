package nbts;

import java.math.BigInteger;
import java.security.SecureRandom;
import java.util.concurrent.ForkJoinPool;
import java.util.stream.IntStream;

/** Dense matrices over Z_r (BigInteger). Used for the dual orthogonal bases of KLMM / BJK. */
public final class ModMat {
    private ModMat() {}

    public static final class Inv {
        public BigInteger[][] B;     // the sampled matrix
        public BigInteger[][] Binv;  // its inverse
        public BigInteger det;       // det(B) mod r
    }

    public static BigInteger[][] random(int n, BigInteger r, SecureRandom rnd) {
        BigInteger[][] M = new BigInteger[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                M[i][j] = new BigInteger(r.bitLength() + 64, rnd).mod(r);
        return M;
    }

    /** Uniform B in GL_n(Z_r) together with B^{-1} and det(B). */
    public static Inv randomInvertible(int n, BigInteger r, SecureRandom rnd, int threads) {
        while (true) {
            BigInteger[][] B = random(n, r, rnd);
            Inv inv = invert(B, r, threads);
            if (inv != null) return inv;
        }
    }

    /** Gauss-Jordan inversion mod r (row updates parallelized). Returns null if singular. */
    public static Inv invert(BigInteger[][] A, BigInteger r, int threads) {
        final int n = A.length;
        final BigInteger[][] M = new BigInteger[n][2 * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) M[i][j] = A[i][j].mod(r);
            for (int j = 0; j < n; j++) M[i][n + j] = (i == j) ? BigInteger.ONE : BigInteger.ZERO;
        }
        BigInteger det = BigInteger.ONE;
        ForkJoinPool fj = new ForkJoinPool(Math.max(1, threads));
        try {
            for (int c = 0; c < n; c++) {
                int p = c;
                while (p < n && M[p][c].signum() == 0) p++;
                if (p == n) return null;
                if (p != c) { BigInteger[] t = M[p]; M[p] = M[c]; M[c] = t; det = det.negate(); }
                BigInteger piv = M[c][c];
                det = det.multiply(piv).mod(r);
                BigInteger pinv = piv.modInverse(r);
                BigInteger[] prow = M[c];
                for (int j = c; j < 2 * n; j++) if (prow[j].signum() != 0) prow[j] = prow[j].multiply(pinv).mod(r);
                final int cc = c;
                Runnable elim = () -> IntStream.range(0, n).parallel().forEach(i -> {
                    if (i == cc) return;
                    BigInteger f = M[i][cc];
                    if (f.signum() == 0) return;
                    BigInteger[] row = M[i];
                    for (int j = cc; j < 2 * n; j++) {
                        BigInteger pj = prow[j];
                        if (pj.signum() == 0) continue;
                        row[j] = row[j].subtract(f.multiply(pj)).mod(r);
                    }
                });
                if (threads > 1) fj.submit(elim).join(); else elim.run();
            }
        } finally {
            fj.shutdown();
        }
        Inv out = new Inv();
        out.B = new BigInteger[n][];
        for (int i = 0; i < n; i++) out.B[i] = A[i].clone();
        out.Binv = new BigInteger[n][n];
        for (int i = 0; i < n; i++) System.arraycopy(M[i], n, out.Binv[i], 0, n);
        out.det = det.mod(r);
        return out;
    }

    /** s * (A^{-1})^T given A^{-1}. */
    public static BigInteger[][] scaledTranspose(BigInteger[][] Ainv, BigInteger s, BigInteger r) {
        int n = Ainv.length;
        BigInteger[][] T = new BigInteger[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                T[i][j] = Ainv[j][i].multiply(s).mod(r);
        return T;
    }

    /** Row vector times matrix: out_j = sum_i v_i * M[i][j] mod r, rows restricted to [rowOff, rowOff+v.length). */
    public static BigInteger[] vecMat(BigInteger[] v, BigInteger[][] M, int rowOff, BigInteger r, int threads) {
        final int cols = M[0].length;
        final BigInteger[] out = new BigInteger[cols];
        Runnable[] jobs = new Runnable[cols];
        for (int j = 0; j < cols; j++) {
            final int jj = j;
            jobs[j] = () -> {
                BigInteger acc = BigInteger.ZERO;
                for (int i = 0; i < v.length; i++) {
                    if (v[i].signum() == 0) continue;
                    acc = acc.add(v[i].multiply(M[rowOff + i][jj]));
                }
                out[jj] = acc.mod(r);
            };
        }
        Grp.Par.run(jobs, threads);
        return out;
    }

    public static BigInteger[] toBig(long[] v) {
        BigInteger[] o = new BigInteger[v.length];
        for (int i = 0; i < v.length; i++) o[i] = BigInteger.valueOf(v[i]);
        return o;
    }

    public static BigInteger[] scale(BigInteger[] v, BigInteger s, BigInteger r) {
        BigInteger[] o = new BigInteger[v.length];
        for (int i = 0; i < v.length; i++) o[i] = v[i].multiply(s).mod(r);
        return o;
    }

    public static BigInteger[] add(BigInteger[] a, BigInteger[] b, BigInteger r) {
        BigInteger[] o = new BigInteger[a.length];
        for (int i = 0; i < a.length; i++) o[i] = a[i].add(b[i]).mod(r);
        return o;
    }
}
