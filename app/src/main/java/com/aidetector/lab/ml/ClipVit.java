package com.aidetector.lab.ml;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.PointerScope;

import java.io.IOException;

/**
 * CLIP ViT-L/14@336 vision tower in two flavours:
 * <ul>
 *   <li>{@link #forwardClip}: the untouched tower, used by OmniAID for router features;</li>
 *   <li>{@link #forwardMoe}: the SVD mixture-of-experts rewrite of q/k/v/out projections.</li>
 * </ul>
 * Weights are streamed layer by layer straight out of the official checkpoint. All
 * element-wise passes run on bulk-copied Java arrays (see {@link Nn#snapshot}); the float
 * arithmetic matches the reference implementation exactly.
 */
public final class ClipVit {

    public static final int DIM = 1024;
    public static final int LAYERS = 24;
    public static final int HEADS = 16;
    public static final int HD = 64;
    public static final int GRID = 24;
    public static final int SEQ = GRID * GRID + 1;   // 577
    public static final int PATCH = 14;
    public static final float EPS = 1e-5f;
    public static final float SCALE = 0.125f;        // 64 ** -0.5

    private final PthArchive w;

    // Reusable scratch buffers: inference runs on one serial thread, so layer calls can
    // share them instead of allocating ~500 MB of temporaries per forward pass.
    private final float[] bufA = new float[SEQ * DIM];       // layerNorm / residual dst
    private final float[] bufB = new float[SEQ * DIM];       // residual addend
    private final float[] mlpBuf = new float[SEQ * 4096];    // quickGelu
    private final float[] scoreBuf = new float[SEQ * SEQ];   // attention softmax

    public ClipVit(PthArchive weights) { this.w = weights; }

    // ------------------------------------------------------------- embeddings

    /** chw: [3,336,336] normalized; returns [577,1024]. */
    public FloatPointer embed(float[] chw, PointerScope scope) throws IOException {
        int c = 3 * PATCH * PATCH;
        int np = GRID * GRID;
        FloatPointer col = new FloatPointer((long) np * c);
        scope.attach(col);
        float[] buf = new float[c];
        int img = 336;
        for (int py = 0; py < GRID; py++) {
            for (int px = 0; px < GRID; px++) {
                int idx = 0;
                for (int ch = 0; ch < 3; ch++) {
                    int base = ch * img * img;
                    for (int r = 0; r < PATCH; r++) {
                        int row = (py * PATCH + r) * img + px * PATCH;
                        for (int k = 0; k < PATCH; k++) buf[idx++] = chw[base + row + k];
                    }
                }
                col.position((long) (py * GRID + px) * c);
                col.put(buf, 0, c);
                col.position(0);
            }
        }
        FloatPointer pw = load("embeddings.patch_embedding.weight", scope);
        FloatPointer cls = load("embeddings.class_embedding", scope);
        FloatPointer pos = load("embeddings.position_embedding.weight", scope);

        FloatPointer hidden = new FloatPointer((long) SEQ * DIM);
        scope.attach(hidden);
        FloatPointer patchOut = new FloatPointer((long) np * DIM);
        scope.attach(patchOut);
        Nn.linear(col, np, c, pw, null, DIM, patchOut);

        // hidden[0] = cls + pos[0];  hidden[t+1] = patchOut[t] + pos[t+1]  (bulk, reusing
        // the forward-pass scratch buffers — they are free at this point)
        float[] h0 = bufB;
        cls.get(h0, 0, DIM);
        float[] p0 = bufA;
        pos.get(p0, 0, DIM);
        for (int j = 0; j < DIM; j++) h0[j] += p0[j];
        hidden.put(h0, 0, DIM);

        float[] po = bufA;
        patchOut.get(po, 0, np * DIM);
        float[] pp = bufB;
        pos.getPointer((long) 1 * DIM).get(pp, 0, np * DIM);
        for (int i = 0; i < np * DIM; i++) po[i] += pp[i];
        hidden.getPointer((long) 1 * DIM).put(po, 0, np * DIM);
        return hidden;
    }

    // ------------------------------------------------------------ plain CLIP

    /** Standard CLIP vision forward; returns the 1024-d CLS after post-layernorm. */
    public float[] forwardClip(FloatPointer hidden, PointerScope outer) throws IOException {
        FloatPointer ln = load("feature_extractor.pre_layrnorm.weight", outer);
        FloatPointer lnb = load("feature_extractor.pre_layrnorm.bias", outer);
        Nn.layerNorm(hidden, SEQ, DIM, ln, lnb, EPS, bufA);

        for (int l = 0; l < LAYERS; l++) {
            try (PointerScope s = new PointerScope()) {
                // NOTE: the untouched tower nests as "encoder.layers", while the MoE tower
                // in the same checkpoint uses the flat "encoder_layers" naming.
                String p = "feature_extractor.encoder.layers." + l + ".";
                FloatPointer n1w = load(p + "layer_norm1.weight", s);
                FloatPointer n1b = load(p + "layer_norm1.bias", s);
                FloatPointer n2w = load(p + "layer_norm2.weight", s);
                FloatPointer n2b = load(p + "layer_norm2.bias", s);
                FloatPointer wq = load(p + "self_attn.q_proj.weight", s);
                FloatPointer bq = load(p + "self_attn.q_proj.bias", s);
                FloatPointer wk = load(p + "self_attn.k_proj.weight", s);
                FloatPointer bk = load(p + "self_attn.k_proj.bias", s);
                FloatPointer wv = load(p + "self_attn.v_proj.weight", s);
                FloatPointer bv = load(p + "self_attn.v_proj.bias", s);
                FloatPointer wo = load(p + "self_attn.out_proj.weight", s);
                FloatPointer bo = load(p + "self_attn.out_proj.bias", s);
                FloatPointer w1 = load(p + "mlp.fc1.weight", s);
                FloatPointer b1 = load(p + "mlp.fc1.bias", s);
                FloatPointer w2 = load(p + "mlp.fc2.weight", s);
                FloatPointer b2 = load(p + "mlp.fc2.bias", s);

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
                attention(q, k, v, o, s);
                FloatPointer proj = new FloatPointer((long) SEQ * DIM);
                s.attach(proj);
                Nn.linear(o, SEQ, DIM, wo, bo, DIM, proj);
                Nn.addInPlace(hidden, proj, (long) SEQ * DIM, bufA, bufB);

                FloatPointer m = new FloatPointer((long) SEQ * DIM);
                s.attach(m);
                Nn.copy(hidden, m, (long) SEQ * DIM);
                Nn.layerNorm(m, SEQ, DIM, n2w, n2b, EPS, bufA);
                FloatPointer h1 = new FloatPointer((long) SEQ * 4096);
                s.attach(h1);
                Nn.linear(m, SEQ, DIM, w1, b1, 4096, h1);
                Nn.quickGelu(h1, (long) SEQ * 4096, mlpBuf);
                Nn.linear(h1, SEQ, 4096, w2, b2, DIM, m);
                Nn.addInPlace(hidden, m, (long) SEQ * DIM, bufA, bufB);
            }
        }

        FloatPointer post = load("feature_extractor.post_layernorm.weight", outer);
        FloatPointer postb = load("feature_extractor.post_layernorm.bias", outer);
        FloatPointer cls = new FloatPointer(DIM);
        outer.attach(cls);
        Nn.copy(hidden, cls, DIM);
        Nn.layerNorm(cls, 1, DIM, post, postb, EPS, bufA);
        float[] out = new float[DIM];
        cls.get(out);
        return out;
    }

    // -------------------------------------------------------------- MoE CLIP

    /**
     * @param gates  active expert indices (semantic top-k followed by the always-on
     *               artifact expert)
     * @param gw     matching gate weights (artifact weight is exactly 1)
     */
    public float[] forwardMoe(FloatPointer hidden, int[] gates, float[] gw, float[] gateLogits,
                              PointerScope outer) throws IOException {
        FloatPointer ln = load("ln_pre.weight", outer);
        FloatPointer lnb = load("ln_pre.bias", outer);
        Nn.layerNorm(hidden, SEQ, DIM, ln, lnb, EPS, bufA);

        int rank = 8;
        for (int l = 0; l < LAYERS; l++) {
            try (PointerScope s = new PointerScope()) {
                String p = "encoder_layers." + l + ".";
                FloatPointer n1w = load(p + "layer_norm1.weight", s);
                FloatPointer n1b = load(p + "layer_norm1.bias", s);
                FloatPointer n2w = load(p + "layer_norm2.weight", s);
                FloatPointer n2b = load(p + "layer_norm2.bias", s);
                FloatPointer w1 = load(p + "mlp.fc1.weight", s);
                FloatPointer b1 = load(p + "mlp.fc1.bias", s);
                FloatPointer w2 = load(p + "mlp.fc2.weight", s);
                FloatPointer b2 = load(p + "mlp.fc2.bias", s);

                FloatPointer x = new FloatPointer((long) SEQ * DIM);
                s.attach(x);
                Nn.copy(hidden, x, (long) SEQ * DIM);
                Nn.layerNorm(x, SEQ, DIM, n1w, n1b, EPS, bufA);

                FloatPointer q = moeProj(x, p + "self_attn.q_proj.", gates, gw, rank, s);
                FloatPointer k = moeProj(x, p + "self_attn.k_proj.", gates, gw, rank, s);
                FloatPointer v = moeProj(x, p + "self_attn.v_proj.", gates, gw, rank, s);
                FloatPointer o = new FloatPointer((long) SEQ * DIM);
                s.attach(o);
                attention(q, k, v, o, s);
                FloatPointer proj = moeProj(o, p + "self_attn.out_proj.", gates, gw, rank, s);
                Nn.addInPlace(hidden, proj, (long) SEQ * DIM, bufA, bufB);

                FloatPointer m = new FloatPointer((long) SEQ * DIM);
                s.attach(m);
                Nn.copy(hidden, m, (long) SEQ * DIM);
                Nn.layerNorm(m, SEQ, DIM, n2w, n2b, EPS, bufA);
                FloatPointer h1 = new FloatPointer((long) SEQ * 4096);
                s.attach(h1);
                Nn.linear(m, SEQ, DIM, w1, b1, 4096, h1);
                Nn.quickGelu(h1, (long) SEQ * 4096, mlpBuf);
                Nn.linear(h1, SEQ, 4096, w2, b2, DIM, m);
                Nn.addInPlace(hidden, m, (long) SEQ * DIM, bufA, bufB);
            }
        }

        FloatPointer post = load("ln_post.weight", outer);
        FloatPointer postb = load("ln_post.bias", outer);
        FloatPointer cls = new FloatPointer(DIM);
        outer.attach(cls);
        Nn.copy(hidden, cls, DIM);
        Nn.layerNorm(cls, 1, DIM, post, postb, EPS, bufA);
        float[] out = new float[DIM];
        cls.get(out);
        return out;
    }

    /**
     * SVD-MoE projection: main subspace plus gated low-rank expert contributions.
     * Mirrors the reference forward exactly, including the un-scaled gate sum.
     */
    private FloatPointer moeProj(FloatPointer x, String p, int[] gates, float[] gw, int rank,
                                 PointerScope s) throws IOException {
        FloatPointer wm = load(p + "weight_main", s);
        FloatPointer bias = w.has(p + "bias") ? load(p + "bias", s) : null;
        FloatPointer out = new FloatPointer((long) SEQ * DIM);
        s.attach(out);
        Nn.linear(x, SEQ, DIM, wm, null, DIM, out);

        FloatPointer tmp = new FloatPointer((long) SEQ * rank);
        s.attach(tmp);
        FloatPointer acc = new FloatPointer((long) SEQ * DIM);
        s.attach(acc);
        for (int gi = 0; gi < gates.length; gi++) {
            float g = gw[gi];
            if (g == 0f) continue;
            int e = gates[gi];
            FloatPointer u = load(p + "U_experts." + e, s);
            FloatPointer sv = load(p + "S_experts." + e, s);
            FloatPointer vv = load(p + "V_experts." + e, s);
            // tmp[S,rank] = x[S,DIM] @ V^T
            Nn.blas().sgemm(SEQ, rank, DIM, 1f, x, DIM, false, vv, DIM, true, 0f, tmp, rank);
            Nn.mulRowwise(tmp, sv, SEQ, rank);
            // acc[S,DIM] = tmp[S,rank] @ U^T
            Nn.blas().sgemm(SEQ, DIM, rank, 1f, tmp, rank, false, u, rank, true, 0f, acc, DIM);
            Nn.addScaledScalar(out, acc, g, SEQ * DIM, bufA, bufB);
        }
        if (bias != null) Nn.addRowVector(out, SEQ, DIM, bias);
        return out;
    }

    /** Multi-head self attention; q/k/v/o are [SEQ, DIM] and o is the un-projected output. */
    void attention(FloatPointer q, FloatPointer k, FloatPointer v, FloatPointer o, PointerScope s) {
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

    private FloatPointer load(String name, PointerScope s) throws IOException {
        PthArchive.TensorRef t = w.tensor(name);
        FloatPointer p = new FloatPointer(t.numel());
        s.attach(p);
        w.readInto(name, p);
        return p;
    }
}
