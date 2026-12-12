package com.aidetector.lab.ml;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.PointerScope;

import java.io.IOException;

/**
 * DINOv3 ViT-L/16 at 256x256, the backbone of VINA.
 *
 * <p>Distinctive details reproduced faithfully: four register tokens, 2D axial RoPE applied
 * only to patch tokens (never to CLS/registers), per-block LayerScale, and a key projection
 * without bias.
 *
 * <p>All element-wise passes run on bulk-copied Java arrays (see {@link Nn#snapshot}); the
 * float arithmetic matches the reference implementation exactly.
 */
public final class DinoVit {

    public static final int DIM = 1024;
    public static final int LAYERS = 24;
    public static final int HEADS = 16;
    public static final int HD = 64;
    public static final int PATCH = 16;
    public static final int GRID = 16;
    public static final int NP = GRID * GRID;        // 256
    public static final int NREG = 4;
    public static final int PREFIX = 1 + NREG;       // CLS + registers
    public static final int SEQ = NP + PREFIX;       // 261
    public static final float EPS = 1e-5f;
    public static final float SCALE = 0.125f;
    public static final float ROPE_THETA = 100f;
    public static final int IMG = 256;

    public static boolean DEBUG = Boolean.getBoolean("aid.debug");

    private final PthArchive w;
    private final float[] cos;
    private final float[] sin;

    // Reusable scratch buffers: inference runs on one serial thread, so layer calls can
    // share them instead of allocating ~350 MB of temporaries per forward pass.
    private final float[] bufA = new float[SEQ * DIM];       // layerNorm / residual dst
    private final float[] bufB = new float[SEQ * DIM];       // residual addend
    private final float[] mlpBuf = new float[SEQ * 4096];    // gelu
    private final float[] scoreBuf = new float[SEQ * SEQ];   // attention softmax
    private final float[] ropeBuf = new float[NP * DIM];     // rotary embedding

    public DinoVit(PthArchive weights) {
        this.w = weights;
        this.cos = new float[NP * HD];
        this.sin = new float[NP * HD];
        buildRope();
    }

    /** 2D axial RoPE: patch centres normalised to [-1,1], frequencies tiled twice over head_dim. */
    private void buildRope() {
        int half = HD / 4;               // 16 frequencies per axis
        float[] invFreq = new float[half];
        for (int i = 0; i < half; i++) {
            invFreq[i] = (float) (1.0 / Math.pow(ROPE_THETA, i * (4.0 / HD)));
        }
        for (int py = 0; py < GRID; py++) {
            for (int px = 0; px < GRID; px++) {
                int t = py * GRID + px;
                float cy = 2f * ((py + 0.5f) / GRID) - 1f;
                float cx = 2f * ((px + 0.5f) / GRID) - 1f;
                for (int i = 0; i < half; i++) {
                    double ay = 2 * Math.PI * cy * invFreq[i];
                    double ax = 2 * Math.PI * cx * invFreq[i];
                    cos[t * HD + i] = (float) Math.cos(ay);
                    sin[t * HD + i] = (float) Math.sin(ay);
                    cos[t * HD + half + i] = (float) Math.cos(ax);
                    sin[t * HD + half + i] = (float) Math.sin(ax);
                }
                for (int i = 0; i < HD / 2; i++) {
                    cos[t * HD + HD / 2 + i] = cos[t * HD + i];
                    sin[t * HD + HD / 2 + i] = sin[t * HD + i];
                }
            }
        }
    }

    /** chw: [3,256,256]; returns [261,1024] with CLS, registers then patches. */
    public FloatPointer embed(float[] chw, PointerScope scope) throws IOException {
        int c = 3 * PATCH * PATCH;
        FloatPointer col = new FloatPointer((long) NP * c);
        scope.attach(col);
        float[] buf = new float[c];
        for (int py = 0; py < GRID; py++) {
            for (int px = 0; px < GRID; px++) {
                int idx = 0;
                for (int ch = 0; ch < 3; ch++) {
                    int base = ch * IMG * IMG;
                    for (int r = 0; r < PATCH; r++) {
                        int row = (py * PATCH + r) * IMG + px * PATCH;
                        for (int k = 0; k < PATCH; k++) buf[idx++] = chw[base + row + k];
                    }
                }
                col.position((long) (py * GRID + px) * c);
                col.put(buf, 0, c);
                col.position(0);
            }
        }
        FloatPointer pw = load("backbone.embeddings.patch_embeddings.weight", scope);
        FloatPointer pb = load("backbone.embeddings.patch_embeddings.bias", scope);
        FloatPointer cls = load("backbone.embeddings.cls_token", scope);
        FloatPointer reg = load("backbone.embeddings.register_tokens", scope);

        FloatPointer hidden = new FloatPointer((long) SEQ * DIM);
        scope.attach(hidden);
        FloatPointer patchOut = new FloatPointer((long) NP * DIM);
        scope.attach(patchOut);
        Nn.linear(col, NP, c, pw, pb, DIM, patchOut);
        Nn.copy(cls, hidden, DIM);
        Nn.copy(reg, hidden.getPointer((long) 1 * DIM), (long) NREG * DIM);
        Nn.copy(patchOut, hidden.getPointer((long) PREFIX * DIM), (long) NP * DIM);
        return hidden;
    }

    /** Runs the tower and returns the 1024-d CLS feature after the final norm. */
    public float[] forward(FloatPointer hidden, PointerScope outer) throws IOException {
        if (DEBUG) {
            StringBuilder sb = new StringBuilder("[java] embed ");
            for (int r = 0; r < PREFIX; r++) sb.append(String.format(java.util.Locale.US, "t%d=%.4f ", r, rowNorm(hidden, r)));
            double pm = 0, px = 0;
            for (int t = 0; t < NP; t++) { double n = rowNorm(hidden, PREFIX + t); pm += n; px = Math.max(px, n); }
            sb.append(String.format(java.util.Locale.US, "patchmean=%.4f patchmax=%.4f", pm / NP, px));
            System.err.println(sb);
        }
        for (int l = 0; l < LAYERS; l++) {
            try (PointerScope s = new PointerScope()) {
                String p = "backbone.layer." + l + ".";
                FloatPointer n1w = load(p + "norm1.weight", s);
                FloatPointer n1b = load(p + "norm1.bias", s);
                FloatPointer n2w = load(p + "norm2.weight", s);
                FloatPointer n2b = load(p + "norm2.bias", s);
                FloatPointer ls1 = load(p + "layer_scale1.lambda1", s);
                FloatPointer ls2 = load(p + "layer_scale2.lambda1", s);
                FloatPointer wq = load(p + "attention.q_proj.weight", s);
                FloatPointer bq = load(p + "attention.q_proj.bias", s);
                FloatPointer wk = load(p + "attention.k_proj.weight", s);
                FloatPointer bk = w.has(p + "attention.k_proj.bias") ? load(p + "attention.k_proj.bias", s) : null;
                FloatPointer wv = load(p + "attention.v_proj.weight", s);
                FloatPointer bv = load(p + "attention.v_proj.bias", s);
                FloatPointer wo = load(p + "attention.o_proj.weight", s);
                FloatPointer bo = load(p + "attention.o_proj.bias", s);
                FloatPointer w1 = load(p + "mlp.up_proj.weight", s);
                FloatPointer b1 = load(p + "mlp.up_proj.bias", s);
                FloatPointer w2 = load(p + "mlp.down_proj.weight", s);
                FloatPointer b2 = load(p + "mlp.down_proj.bias", s);

                FloatPointer x = new FloatPointer((long) SEQ * DIM);
                s.attach(x);
                Nn.copy(hidden, x, (long) SEQ * DIM);
                Nn.layerNorm(x, SEQ, DIM, n1w, n1b, EPS, bufA);

                FloatPointer q = new FloatPointer((long) SEQ * DIM);
                FloatPointer k = new FloatPointer((long) SEQ * DIM);
                FloatPointer v = new FloatPointer((long) SEQ * DIM);
                FloatPointer o = new FloatPointer((long) SEQ * DIM);
                s.attach(q); s.attach(k); s.attach(v); s.attach(o);
                Nn.linear(x, SEQ, DIM, wq, bq, DIM, q);
                Nn.linear(x, SEQ, DIM, wk, bk, DIM, k);
                Nn.linear(x, SEQ, DIM, wv, bv, DIM, v);
                applyRope(q);
                applyRope(k);
                attention(q, k, v, o, s);
                FloatPointer proj = new FloatPointer((long) SEQ * DIM);
                s.attach(proj);
                Nn.linear(o, SEQ, DIM, wo, bo, DIM, proj);
                o = proj;
                if (DEBUG && l == 0) {
                    double mx = 0, nrm = 0;
                    for (long i = 0; i < (long) SEQ * DIM; i++) { double vv = o.get(i); mx = Math.max(mx, Math.abs(vv)); nrm += vv * vv; }
                    System.err.printf(java.util.Locale.US, "[java] L0 attnOut absmax=%.4f norm=%.3f%n", mx, Math.sqrt(nrm));
                }

                Nn.addScaledRowwise(hidden, o, ls1, SEQ, DIM, bufA, bufB);

                FloatPointer m = new FloatPointer((long) SEQ * DIM);
                s.attach(m);
                Nn.copy(hidden, m, (long) SEQ * DIM);
                Nn.layerNorm(m, SEQ, DIM, n2w, n2b, EPS, bufA);
                FloatPointer h1 = new FloatPointer((long) SEQ * 4096);
                s.attach(h1);
                Nn.linear(m, SEQ, DIM, w1, b1, 4096, h1);
                Nn.gelu(h1, (long) SEQ * 4096, mlpBuf);
                Nn.linear(h1, SEQ, 4096, w2, b2, DIM, m);
                Nn.addScaledRowwise(hidden, m, ls2, SEQ, DIM, bufA, bufB);
                if (DEBUG) {
                    double n2 = 0, s2 = 0;
                    for (long i = 0; i < (long) SEQ * DIM; i++) { double t2 = hidden.get(i); n2 += t2 * t2; }
                    System.err.printf(java.util.Locale.US, "L%d clsNorm=%.5f h0=%.6f%n", l, Math.sqrt(n2), hidden.get(0));
                }
            }
        }
        FloatPointer nw = load("backbone.norm.weight", outer);
        FloatPointer nb = load("backbone.norm.bias", outer);
        FloatPointer cls = new FloatPointer(DIM);
        outer.attach(cls);
        Nn.copy(hidden, cls, DIM);
        Nn.layerNorm(cls, 1, DIM, nw, nb, EPS, bufA);
        float[] out = new float[DIM];
        cls.get(out);
        return out;
    }

    /** Rotary embedding on the patch block only, matching the reference rotate_half layout. */
    private void applyRope(FloatPointer q) {
        int half = HD / 2;
        // patch rows live at sequence offsets PREFIX..PREFIX+NP; rope never touches them before
        FloatPointer view = q.getPointer((long) PREFIX * DIM);
        float[] a = ropeBuf;
        view.get(a, 0, NP * DIM);   // patch rows only: read from the offset view, not q
        float[] row = new float[HD];
        for (int t = 0; t < NP; t++) {
            int rowBase = t * DIM;
            int ct = t * HD;
            for (int h = 0; h < HEADS; h++) {
                int base = rowBase + h * HD;
                for (int d = 0; d < HD; d++) row[d] = a[base + d];
                for (int d = 0; d < HD; d++) {
                    float rot = d < half ? -row[d + half] : row[d - half];
                    a[base + d] = row[d] * cos[ct + d] + rot * sin[ct + d];
                }
            }
        }
        view.put(a, 0, NP * DIM);   // ropeBuf is exactly view-sized, write back explicitly
    }

    private void attention(FloatPointer q, FloatPointer k, FloatPointer v, FloatPointer o, PointerScope s) {
        Nn.scale(q, (long) SEQ * DIM, SCALE);
        for (int h = 0; h < HEADS; h++) {
            long off = (long) h * HD;
            FloatPointer qh = q.getPointer(off);
            FloatPointer kh = k.getPointer(off);
            FloatPointer vh = v.getPointer(off);
            FloatPointer oh = o.getPointer(off);
            FloatPointer scores = new FloatPointer((long) SEQ * SEQ);
            s.attach(scores);
            Nn.blas().sgemm(SEQ, SEQ, HD, 1f, qh, DIM, false, kh, DIM, true, 0f, scores, SEQ);
            Nn.softmax(scores, SEQ, SEQ, scoreBuf);
            Nn.blas().sgemm(SEQ, HD, SEQ, 1f, scores, SEQ, false, vh, DIM, false, 0f, oh, DIM);
        }
    }

    private static double rowNorm(FloatPointer h, int row) {
        double s = 0;
        for (int j = 0; j < DIM; j++) { double v = h.get((long) row * DIM + j); s += v * v; }
        return Math.sqrt(s);
    }

    private FloatPointer load(String name, PointerScope s) throws IOException {
        PthArchive.TensorRef t = w.tensor(name);
        FloatPointer p = new FloatPointer(t.numel());
        s.attach(p);
        w.readInto(name, p);
        return p;
    }
}
