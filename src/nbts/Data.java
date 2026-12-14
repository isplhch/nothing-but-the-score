package nbts;

import java.math.BigInteger;
import java.util.Random;

/**
 * Test vectors. Embedding mode (default): unit vectors quantized with scale Delta, so that
 * |<x^, y^>| <= (Delta + sqrt(n)/2)^2 = R. Uniform mode: entries in [-Bmax, Bmax], R = n Bmax^2.
 */
public final class Data {
    private Data() {}

    public static long rBoundEmbedding(int n, long delta) {
        double b = delta + Math.sqrt(n) / 2.0;
        return (long) Math.ceil(b * b);
    }

    public static double[] unit(int n, Random rnd) {
        double[] v = new double[n];
        double s = 0;
        for (int i = 0; i < n; i++) { v[i] = rnd.nextGaussian(); s += v[i] * v[i]; }
        s = Math.sqrt(s);
        for (int i = 0; i < n; i++) v[i] /= s;
        return v;
    }

    public static long[] quantize(double[] v, long delta) {
        long[] q = new long[v.length];
        for (int i = 0; i < v.length; i++) q[i] = Math.round(v[i] * delta);
        return q;
    }

    /** A (template, probe) pair with cosine similarity about rho (genuine ~0.5-0.95, impostor ~0). */
    public static long[][] embeddingPair(int n, long delta, double rho, Random rnd) {
        double[] x = unit(n, rnd), gsn = unit(n, rnd);
        double[] y = new double[n];
        double c = Math.sqrt(Math.max(0, 1 - rho * rho)), s = 0;
        for (int i = 0; i < n; i++) { y[i] = rho * x[i] + c * gsn[i]; s += y[i] * y[i]; }
        s = Math.sqrt(s);
        for (int i = 0; i < n; i++) y[i] /= s;
        return new long[][]{quantize(x, delta), quantize(y, delta)};
    }

    public static long[] uniform(int n, long bmax, Random rnd) {
        long[] v = new long[n];
        for (int i = 0; i < n; i++) v[i] = (long) (rnd.nextDouble() * (2 * bmax + 1)) - bmax;
        return v;
    }

    public static long dot(long[] a, long[] b) {
        long s = 0;
        for (int i = 0; i < a.length; i++) s += a[i] * b[i];
        return s;
    }

    public static BigInteger[] big(long[] v) { return ModMat.toBig(v); }

    /** Append one extra coordinate (integrity tag / challenge). */
    public static BigInteger[] append(long[] v, BigInteger extra) {
        BigInteger[] o = new BigInteger[v.length + 1];
        for (int i = 0; i < v.length; i++) o[i] = BigInteger.valueOf(v[i]);
        o[v.length] = extra;
        return o;
    }
}
