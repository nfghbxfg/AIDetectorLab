package com.aidetector.lab.ml;

/**
 * Pure-Java image pipeline shared by the device UI and the desktop parity tests.
 *
 * <p>The resampling kernels replicate the reference implementations used by the two
 * official repos: PIL's scaled bilinear filter (OmniAID, v1 transforms on PIL images)
 * and PyTorch's bicubic filter with {@code a=-0.75} plus antialias (VINA, torchvision v2).
 * Pixels are kept in ARGB ints and converted to CHW float planes at the end.
 */
public final class ImageOps {

    public enum Filter {
        BILINEAR(1.0, 0.0),
        BICUBIC_TORCH(2.0, -0.75),
        BICUBIC_PIL(2.0, -0.5);

        final double support;
        final double a;

        Filter(double support, double a) {
            this.support = support;
            this.a = a;
        }

        double eval(double x) {
            x = Math.abs(x);
            if (this == BILINEAR) {
                return x < 1.0 ? 1.0 - x : 0.0;
            }
            double aa = this.a;
            if (x < 1.0) return ((aa + 2) * x - (aa + 3)) * x * x + 1;
            if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * aa;
            return 0.0;
        }
    }

    private ImageOps() {}

    /** Separable resample of an RGB float image stored planar [3][h][w], values 0..255. */
    public static float[][] resize(float[][] src, int sw, int sh, int dw, int dh, Filter f) {
        float[][] tmp = new float[3][sh * dw];
        float[][] out = new float[3][dh * dw];
        double scaleX = (double) sw / dw;
        double scaleY = (double) sh / dh;

        int[] xmin = new int[dw];
        float[][] xw = new float[dw][];
        buildWeights(sw, dw, scaleX, f, xmin, xw);
        int[] ymin = new int[dh];
        float[][] yw = new float[dh][];
        buildWeights(sh, dh, scaleY, f, ymin, yw);

        for (int c = 0; c < 3; c++) {
            float[] s = src[c];
            float[] t = tmp[c];
            for (int y = 0; y < sh; y++) {
                int srow = y * sw;
                int trow = y * dw;
                for (int x = 0; x < dw; x++) {
                    float acc = 0f;
                    float[] w = xw[x];
                    int x0 = xmin[x];
                    for (int i = 0; i < w.length; i++) acc += s[srow + x0 + i] * w[i];
                    // PIL resamples uint8 images pass by pass: the horizontal result is
                    // rounded and clamped back to 8 bits before the vertical pass.
                    t[trow + x] = quantize(acc);
                }
            }
            float[] o = out[c];
            for (int y = 0; y < dh; y++) {
                float[] w = yw[y];
                int y0 = ymin[y];
                int orow = y * dw;
                for (int x = 0; x < dw; x++) {
                    float acc = 0f;
                    for (int i = 0; i < w.length; i++) acc += t[(y0 + i) * dw + x] * w[i];
                    o[orow + x] = quantize(acc);
                }
            }
        }
        return out;
    }

    /** PIL keeps intermediate images in 8 bits; mirror that exactly. */
    private static float quantize(float v) {
        float r = (float) Math.floor(v + 0.5f);
        if (r < 0f) return 0f;
        if (r > 255f) return 255f;
        return r;
    }

    private static void buildWeights(int in, int out, double scale, Filter f,
                                     int[] lo, float[][] weights) {
        double fscale = Math.max(scale, 1.0);
        double support = f.support * fscale;
        for (int i = 0; i < out; i++) {
            double center = (i + 0.5) * scale;
            int xmin = (int) (center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = (int) (center + support + 0.5);
            if (xmax > in) xmax = in;
            int n = xmax - xmin;
            if (n <= 0) { n = 1; xmin = Math.min(in - 1, Math.max(0, xmin)); }
            float[] w = new float[n];
            double sum = 0;
            for (int k = 0; k < n; k++) {
                double v = f.eval(((k + xmin) - center + 0.5) / fscale);
                w[k] = (float) v;
                sum += v;
            }
            if (sum == 0) {
                java.util.Arrays.fill(w, 1f / n);
            } else {
                for (int k = 0; k < n; k++) w[k] /= (float) sum;
            }
            lo[i] = xmin;
            weights[i] = w;
        }
    }

    /** Scales the short side to {@code target}, preserving aspect ratio (PIL/torchvision Resize). */
    public static float[][] resizeShortSide(float[][] src, int sw, int sh, int target, Filter f) {
        int dw, dh;
        if (sw <= sh) {
            dw = target;
            dh = (int) Math.round((double) sh * target / sw);
        } else {
            dh = target;
            dw = (int) Math.round((double) sw * target / sh);
        }
        if (dw == sw && dh == sh) return src;
        return resize(src, sw, sh, dw, dh, f);
    }

    /** Center crop; if the image is smaller than the target it is first scaled up. */
    public static float[][] centerCrop(float[][] src, int sw, int sh, int cw, int ch) {
        if (sw < cw || sh < ch) {
            float[][] up = resize(src, sw, sh, Math.max(sw, cw), Math.max(sh, ch), Filter.BILINEAR);
            return centerCrop(up, Math.max(sw, cw), Math.max(sh, ch), cw, ch);
        }
        // torchvision uses Python round() (half-to-even), not Java's half-up
        int left = (int) Math.rint((sw - cw) / 2.0);
        int top = (int) Math.rint((sh - ch) / 2.0);
        float[][] out = new float[3][ch * cw];
        for (int c = 0; c < 3; c++) {
            for (int y = 0; y < ch; y++) {
                System.arraycopy(src[c], (top + y) * sw + left, out[c], y * cw, cw);
            }
        }
        return out;
    }

    /** Converts ARGB ints to planar RGB floats in 0..255. */
    public static float[][] toPlanar(int[] argb, int w, int h) {
        float[][] p = new float[3][w * h];
        for (int i = 0; i < w * h; i++) {
            int v = argb[i];
            p[0][i] = (v >> 16) & 0xff;
            p[1][i] = (v >> 8) & 0xff;
            p[2][i] = v & 0xff;
        }
        return p;
    }

    /** Planar RGB 0..255 -> normalized CHW, optionally 0..1 scaled. */
    public static float[] toChw(float[][] planar, int w, int h, float[] mean, float[] std) {
        float[] out = new float[3 * w * h];
        int plane = w * h;
        for (int c = 0; c < 3; c++) {
            float m = mean[c];
            float s = std[c];
            for (int i = 0; i < plane; i++) {
                out[c * plane + i] = (planar[c][i] / 255f - m) / s;
            }
        }
        return out;
    }

    // ---------------------------------------------------------- model recipes

    private static final float[] CLIP_MEAN = {0.48145466f, 0.4578275f, 0.40821073f};
    private static final float[] CLIP_STD = {0.26862954f, 0.26130258f, 0.27577711f};
    private static final float[] IMAGENET_MEAN = {0.485f, 0.456f, 0.406f};
    private static final float[] IMAGENET_STD = {0.229f, 0.224f, 0.225f};

    /**
     * OmniAID (paper checkpoint, v1): two successive PIL bilinear resizes to 512 then 336,
     * CLIP normalization. The double resize is what the official v1 pipeline specifies.
     */
    public static float[] forOmniAid(int[] argb, int w, int h) {
        float[][] p = toPlanar(argb, w, h);
        p = resize(p, w, h, 512, 512, Filter.BILINEAR);
        p = resize(p, 512, 512, 336, 336, Filter.BILINEAR);
        return toChw(p, 336, 336, CLIP_MEAN, CLIP_STD);
    }

    /** VINA: short side to 256 with bicubic antialias, centre crop 256, ImageNet normalization. */
    public static float[] forVina(int[] argb, int w, int h) {
        float[][] p = toPlanar(argb, w, h);
        int dw, dh;
        if (w <= h) {
            dw = 256;
            dh = (int) Math.round((double) h * 256 / w);
        } else {
            dh = 256;
            dw = (int) Math.round((double) w * 256 / h);
        }
        if (dw != w || dh != h) p = resize(p, w, h, dw, dh, Filter.BICUBIC_TORCH);
        p = centerCrop(p, dw, dh, 256, 256);
        return toChw(p, 256, 256, IMAGENET_MEAN, IMAGENET_STD);
    }
}
