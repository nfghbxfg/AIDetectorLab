package com.aidetector.lab.ml;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.Pointer;

/**
 * Tensor compute primitives on native memory.
 *
 * <p>GEMM goes through OpenBLAS when its shared library loads; otherwise a portable
 * blocked Java kernel takes over so the app still runs (slower) instead of failing.
 *
 * <p>Every element-wise kernel below works on a bulk-copied Java array: one JNI memcpy
 * per direction instead of millions of per-element JNI calls. The float arithmetic and
 * its order are identical to the naive per-element versions, so results are bit-for-bit
 * the same.
 */
public final class Nn {

    public static final int ROW_MAJOR = 101;
    public static final int NO_TRANS = 111;
    public static final int TRANS = 112;

    /** GEMM backend. */
    public interface Blas {
        void sgemm(int m, int n, int k, float alpha, FloatPointer a, int lda,
                   boolean transA, FloatPointer b, int ldb, boolean transB,
                   float beta, FloatPointer c, int ldc);

        String name();

        int threads();
    }

    private static volatile Blas blas;
    private static volatile String backendReport = "not initialised";

    static {
        // Load the JNI bridge first: every FloatPointer allocation depends on it.
        try {
            org.bytedeco.javacpp.Loader.load(org.bytedeco.javacpp.presets.javacpp.class);
        } catch (Throwable ignored) {
        }
        try {
            org.bytedeco.javacpp.Loader.load(org.bytedeco.openblas.global.openblas.class);
        } catch (Throwable ignored) {
        }
    }

    public static Blas blas() {
        Blas b = blas;
        if (b != null) return b;
        synchronized (Nn.class) {
            if (blas == null) blas = createBlas();
            return blas;
        }
    }

    public static String backendReport() {
        blas();
        return backendReport;
    }

    private static Blas createBlas() {
        try {
            Blas b = new OpenBlasBackend();
            // warm-up: a tiny multiply forces the native library to actually resolve
            try (org.bytedeco.javacpp.PointerScope s = new org.bytedeco.javacpp.PointerScope()) {
                FloatPointer a = new FloatPointer(4);
                FloatPointer c = new FloatPointer(4);
                s.attach(a);
                s.attach(c);
                a.put(new float[]{1, 2, 3, 4});
                b.sgemm(2, 2, 2, 1f, a, 2, false, a, 2, false, 0f, c, 2);
                if (Float.isNaN(c.get(0))) throw new IllegalStateException("OpenBLAS produced NaN");
            }
            backendReport = "OpenBLAS · arm64 · " + b.threads() + " cores";
            return b;
        } catch (Throwable t) {
            backendReport = "Java fallback GEMM (" + t.getClass().getSimpleName()
                    + ": " + String.valueOf(t.getMessage()) + ")";
            return new JavaBlas();
        }
    }

    static final class OpenBlasBackend implements Blas {
        @Override public void sgemm(int m, int n, int k, float alpha, FloatPointer a, int lda,
                                    boolean transA, FloatPointer b, int ldb, boolean transB,
                                    float beta, FloatPointer c, int ldc) {
            org.bytedeco.openblas.global.openblas.cblas_sgemm(ROW_MAJOR,
                    transA ? TRANS : NO_TRANS, transB ? TRANS : NO_TRANS,
                    m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        }

        @Override public String name() { return "openblas"; }

        @Override public int threads() {
            return Runtime.getRuntime().availableProcessors();
        }
    }

    /** Portable blocked kernel; correctness first, roughly 1-2 GFLOP/s on a phone. */
    static final class JavaBlas implements Blas {
        private final int nThreads = Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors()));
        private final java.util.concurrent.ExecutorService pool =
                java.util.concurrent.Executors.newFixedThreadPool(nThreads, r -> {
                    Thread t = new Thread(r, "java-blas");
                    t.setDaemon(true);
                    return t;
                });

        @Override public void sgemm(final int m, final int n, final int k, final float alpha,
                                    final FloatPointer a, final int lda, final boolean transA,
                                    final FloatPointer b, final int ldb, final boolean transB,
                                    final float beta, final FloatPointer c, final int ldc) {
            if (beta == 0f) {
                for (int i = 0; i < m; i++) {
                    for (int j = 0; j < n; j++) c.put((long) i * ldc + j, 0f);
                }
            } else if (beta != 1f) {
                for (int i = 0; i < m; i++) {
                    for (int j = 0; j < n; j++) c.put((long) i * ldc + j, c.get((long) i * ldc + j) * beta);
                }
            }
            int chunk = Math.max(1, (m + nThreads - 1) / nThreads);
            java.util.concurrent.Future<?>[] fs = new java.util.concurrent.Future<?>[nThreads];
            for (int t = 0; t < nThreads; t++) {
                final int i0 = t * chunk;
                final int i1 = Math.min(m, i0 + chunk);
                if (i0 >= i1) break;
                fs[t] = pool.submit(() -> {
                    float[] bv = new float[k];
                    for (int i = i0; i < i1; i++) {
                        for (int j = 0; j < n; j++) {
                            for (int p = 0; p < k; p++) {
                                bv[p] = transB ? b.get((long) j * ldb + p) : b.get((long) p * ldb + j);
                            }
                            float acc = 0f;
                            for (int p = 0; p < k; p++) {
                                float av = transA ? a.get((long) p * lda + i) : a.get((long) i * lda + p);
                                acc += av * bv[p];
                            }
                            long idx = (long) i * ldc + j;
                            c.put(idx, c.get(idx) + alpha * acc);
                        }
                    }
                });
            }
            for (java.util.concurrent.Future<?> f : fs) {
                if (f == null) continue;
                try {
                    f.get();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } catch (java.util.concurrent.ExecutionException e) {
                    throw new RuntimeException(e.getCause());
                }
            }
        }

        @Override public String name() { return "java"; }

        @Override public int threads() { return nThreads; }
    }

    private Nn() {}

    // ------------------------------------------------------------- bulk helpers

    /** One-JNI-copy snapshot of {@code n} elements starting at the pointer's position. */
    static float[] snapshot(FloatPointer p, int n) {
        float[] a = new float[n];
        p.get(a, 0, n);
        return a;
    }

    /** One-JNI-copy write-back of a snapshot. */
    static void writeBack(FloatPointer p, float[] a) {
        p.put(a, 0, a.length);
    }

    private static void require(float[] scratch, int n) {
        if (scratch.length < n) {
            throw new IllegalArgumentException("scratch too small: " + scratch.length + " < " + n);
        }
    }

    // ---------------------------------------------------------------- element-wise
    // Scratch-reusing variants: the caller owns the buffers, so repeated layer calls do
    // not allocate. All variants are single-threaded per model instance (the app runs
    // inference on one serial executor thread).

    // ------------------------------------------------------------------ linear

    /** y[m,n] = x[m,k] * w[n,k]^T + b[n]; w is stored row-major as [out, in]. */
    public static void linear(FloatPointer x, int m, int k, FloatPointer w, FloatPointer b,
                              int n, FloatPointer y) {
        blas().sgemm(m, n, k, 1f, x, k, false, w, k, true, 0f, y, n);
        if (b != null) addRowVector(y, m, n, b);
    }

    public static void addRowVector(FloatPointer y, int rows, int cols, FloatPointer bias) {
        float[] a = snapshot(y, rows * cols);
        float[] bv = snapshot(bias, cols);
        for (int i = 0; i < rows; i++) {
            int base = i * cols;
            for (int j = 0; j < cols; j++) a[base + j] += bv[j];
        }
        writeBack(y, a);
    }

    public static void layerNorm(FloatPointer x, int rows, int cols, FloatPointer w, FloatPointer b,
                                 float eps) {
        int n = rows * cols;
        float[] a = snapshot(x, n);
        float[] wv = w == null ? null : snapshot(w, cols);
        float[] bv = b == null ? null : snapshot(b, cols);
        for (int i = 0; i < rows; i++) {
            int base = i * cols;
            float mean = 0f;
            for (int j = 0; j < cols; j++) mean += a[base + j];
            mean /= cols;
            float var = 0f;
            for (int j = 0; j < cols; j++) {
                float d = a[base + j] - mean;
                var += d * d;
            }
            var /= cols;
            float inv = (float) (1.0 / Math.sqrt(var + eps));
            for (int j = 0; j < cols; j++) {
                float v = (a[base + j] - mean) * inv;
                if (wv != null) v *= wv[j];
                if (bv != null) v += bv[j];
                a[base + j] = v;
            }
        }
        writeBack(x, a);
    }

    public static void gelu(FloatPointer x, long n) {
        int count = (int) n;
        float[] a = snapshot(x, count);
        for (int i = 0; i < count; i++) {
            float v = a[i];
            a[i] = 0.5f * v * (1f + (float) erf(v * 0.7071067811865476));
        }
        x.put(a, 0, count);
    }

    public static void quickGelu(FloatPointer x, long n) {
        int count = (int) n;
        float[] a = snapshot(x, count);
        for (int i = 0; i < count; i++) {
            float v = a[i];
            a[i] = v / (1f + (float) Math.exp(-1.702f * v));
        }
        x.put(a, 0, count);
    }

    public static void relu(FloatPointer x, long n) {
        int count = (int) n;
        float[] a = snapshot(x, count);
        for (int i = 0; i < count; i++) {
            if (a[i] < 0f) a[i] = 0f;
        }
        writeBack(x, a);
    }

    public static void scale(FloatPointer x, long n, float s) {
        int count = (int) n;
        float[] a = snapshot(x, count);
        for (int i = 0; i < count; i++) a[i] *= s;
        writeBack(x, a);
    }

    /** Row-wise softmax over the last dimension. */
    public static void softmax(FloatPointer x, int rows, int cols) {
        float[] a = snapshot(x, rows * cols);
        for (int i = 0; i < rows; i++) {
            int base = i * cols;
            float max = Float.NEGATIVE_INFINITY;
            for (int j = 0; j < cols; j++) max = Math.max(max, a[base + j]);
            float sum = 0f;
            for (int j = 0; j < cols; j++) {
                float e = (float) Math.exp(a[base + j] - max);
                a[base + j] = e;
                sum += e;
            }
            float inv = 1f / sum;
            for (int j = 0; j < cols; j++) a[base + j] *= inv;
        }
        writeBack(x, a);
    }

    /** dst[i] += add[i], element-wise on native buffers (bulk copied). */
    public static void addInPlace(FloatPointer dst, FloatPointer add, long n) {
        int count = (int) n;
        float[] d = snapshot(dst, count);
        float[] s = snapshot(add, count);
        for (int i = 0; i < count; i++) d[i] += s[i];
        writeBack(dst, d);
    }

    /** dst[i] += add[i] * scale[i % cols] on the first {@code rows * cols} elements (bulk). */
    public static void addScaledRowwise(FloatPointer dst, FloatPointer add, FloatPointer scale,
                                        int rows, int cols) {
        int n = rows * cols;
        float[] d = snapshot(dst, n);
        float[] s = snapshot(add, n);
        float[] sc = snapshot(scale, cols);
        for (int i = 0; i < rows; i++) {
            int base = i * cols;
            for (int j = 0; j < cols; j++) d[base + j] += s[base + j] * sc[j];
        }
        writeBack(dst, d);
    }

    /** dst[i] += add[i] * g, element-wise (bulk). */
    public static void addScaledScalar(FloatPointer dst, FloatPointer add, float g, int n) {
        float[] d = snapshot(dst, n);
        float[] s = snapshot(add, n);
        for (int i = 0; i < n; i++) d[i] += g * s[i];
        writeBack(dst, d);
    }

    /** dst[i] *= scale[i % cols] on the first {@code rows * cols} elements (bulk). */
    public static void mulRowwise(FloatPointer dst, FloatPointer scale, int rows, int cols) {
        int n = rows * cols;
        float[] d = snapshot(dst, n);
        float[] sc = snapshot(scale, cols);
        for (int i = 0; i < rows; i++) {
            int base = i * cols;
            for (int j = 0; j < cols; j++) d[base + j] *= sc[j];
        }
        writeBack(dst, d);
    }

    /** Error function, |err| < 1.2e-7 (Numerical Recipes approximation). */
    public static double erf(double x) {
        if (x < 0) return -erf(-x);
        double t = 1.0 / (1.0 + 0.5 * x);
        double y = t * Math.exp(-x * x - 1.26551223
                + t * (1.00002368
                + t * (0.37409196
                + t * (0.09678418
                + t * (-0.18628806
                + t * (0.27886807
                + t * (-1.13520398
                + t * (1.48851587
                + t * (-0.82215223
                + t * 0.17087277)))))))));
        return 1.0 - y;
    }

    /** dst[i] = src[i] (native copy). */
    public static void copy(FloatPointer src, FloatPointer dst, long n) {
        Pointer.memcpy(dst, src, n * 4L);
    }

    // ------------------------------------------------------- scratch variants

    public static void layerNorm(FloatPointer x, int rows, int cols, FloatPointer w, FloatPointer b,
                                 float eps, float[] scratch) {
        int n = rows * cols;
        require(scratch, n);
        float[] a = scratch;
        x.get(a, 0, n);
        float[] wv = w == null ? null : snapshot(w, cols);
        float[] bv = b == null ? null : snapshot(b, cols);
        for (int i = 0; i < rows; i++) {
            int base = i * cols;
            float mean = 0f;
            for (int j = 0; j < cols; j++) mean += a[base + j];
            mean /= cols;
            float var = 0f;
            for (int j = 0; j < cols; j++) {
                float d = a[base + j] - mean;
                var += d * d;
            }
            var /= cols;
            float inv = (float) (1.0 / Math.sqrt(var + eps));
            for (int j = 0; j < cols; j++) {
                float v = (a[base + j] - mean) * inv;
                if (wv != null) v *= wv[j];
                if (bv != null) v += bv[j];
                a[base + j] = v;
            }
        }
        x.put(a, 0, n);   // scratch may be longer than n: write back exactly n
    }

    public static void softmax(FloatPointer x, int rows, int cols, float[] scratch) {
        int n = rows * cols;
        require(scratch, n);
        float[] a = scratch;
        x.get(a, 0, n);
        for (int i = 0; i < rows; i++) {
            int base = i * cols;
            float max = Float.NEGATIVE_INFINITY;
            for (int j = 0; j < cols; j++) max = Math.max(max, a[base + j]);
            float sum = 0f;
            for (int j = 0; j < cols; j++) {
                float e = (float) Math.exp(a[base + j] - max);
                a[base + j] = e;
                sum += e;
            }
            float inv = 1f / sum;
            for (int j = 0; j < cols; j++) a[base + j] *= inv;
        }
        x.put(a, 0, n);
    }

    public static void gelu(FloatPointer x, long n, float[] scratch) {
        int count = (int) n;
        require(scratch, count);
        float[] a = scratch;
        x.get(a, 0, count);
        for (int i = 0; i < count; i++) {
            float v = a[i];
            a[i] = 0.5f * v * (1f + (float) erf(v * 0.7071067811865476));
        }
        x.put(a, 0, count);
    }

    public static void quickGelu(FloatPointer x, long n, float[] scratch) {
        int count = (int) n;
        require(scratch, count);
        float[] a = scratch;
        x.get(a, 0, count);
        for (int i = 0; i < count; i++) {
            float v = a[i];
            a[i] = v / (1f + (float) Math.exp(-1.702f * v));
        }
        x.put(a, 0, count);
    }

    public static void addInPlace(FloatPointer dst, FloatPointer add, long n,
                                  float[] dBuf, float[] sBuf) {
        int count = (int) n;
        require(dBuf, count);
        require(sBuf, count);
        dst.get(dBuf, 0, count);
        add.get(sBuf, 0, count);
        for (int i = 0; i < count; i++) dBuf[i] += sBuf[i];
        dst.put(dBuf, 0, count);
    }

    public static void addScaledRowwise(FloatPointer dst, FloatPointer add, FloatPointer scale,
                                        int rows, int cols, float[] dBuf, float[] sBuf) {
        int n = rows * cols;
        require(dBuf, n);
        require(sBuf, n);
        dst.get(dBuf, 0, n);
        add.get(sBuf, 0, n);
        float[] sc = snapshot(scale, cols);
        for (int i = 0; i < rows; i++) {
            int base = i * cols;
            for (int j = 0; j < cols; j++) dBuf[base + j] += sBuf[base + j] * sc[j];
        }
        dst.put(dBuf, 0, n);
    }

    public static void addScaledScalar(FloatPointer dst, FloatPointer add, float g, int n,
                                       float[] dBuf, float[] sBuf) {
        require(dBuf, n);
        require(sBuf, n);
        dst.get(dBuf, 0, n);
        add.get(sBuf, 0, n);
        for (int i = 0; i < n; i++) dBuf[i] += g * sBuf[i];
        dst.put(dBuf, 0, n);
    }
}
