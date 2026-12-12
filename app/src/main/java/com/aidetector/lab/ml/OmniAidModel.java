package com.aidetector.lab.ml;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.PointerScope;

import java.io.File;
import java.io.IOException;

/**
 * OmniAID-Mirage (paper checkpoint {@code checkpoint_omniaid_v1.pth}).
 *
 * <p>Two CLIP ViT-L towers run per image: one untouched tower produces the routing feature,
 * and the MoE tower performs the actual classification with two routed semantic experts plus
 * the always-on artifact expert (index 5).
 */
public final class OmniAidModel implements AutoCloseable {

    public static final String REQUIRED_TENSOR = "feature_extractor.embeddings.class_embedding";
    public static final int NUM_EXPERTS = 6;
    public static final int ARTIFACT_EXPERT = 5;
    public static final int TOP_K = 2;

    /**
     * Semantic domain of each expert in the Mirage checkpoints. The order is the official
     * training one — {@code main_finetune.py}: {@code domain2label = {'Human': 0, 'Animal': 1,
     * 'Object': 2, 'Scene': 3, 'Anime': 4}} — with the fixed artifact expert last.
     */
    public static String expertLabel(int idx) {
        switch (idx) {
            case 0: return "人物 · Human";
            case 1: return "动物 · Animal";
            case 2: return "物体 · Object";
            case 3: return "场景 · Scene";
            case 4: return "动漫 · Anime";
            case 5: return "通用伪造痕迹 · Artifact";
            default: return "专家 " + idx;
        }
    }

    /** What kind of forgery evidence each expert contributes to the score. */
    public static String expertRole(int idx) {
        if (idx == ARTIFACT_EXPERT) {
            return "低级生成器指纹（扩散模型等固有伪影，始终参与判定）";
        }
        return "高层语义缺陷（该内容类别中的失真与不合逻辑结构）";
    }

    public static final class Result {
        public final float logitReal;
        public final float logitFake;
        public final float probFake;
        public final int[] experts;
        public final float[] gates;
        public final float[] gateLogits;
        public final long millis;
        public final String backend;

        Result(float l0, float l1, float p, int[] e, float[] g, float[] gl, long ms, String b) {
            logitReal = l0;
            logitFake = l1;
            probFake = p;
            experts = e;
            gates = g;
            gateLogits = gl;
            millis = ms;
            backend = b;
        }

        /** Compact routing summary for the desktop parity tool, e.g. "2:0.87 3:0.13 5:1.00". */
        public String routingText() {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < experts.length; i++) {
                if (i > 0) sb.append("  ");
                sb.append(experts[i]).append(':').append(String.format(java.util.Locale.US, "%.2f", gates[i]));
            }
            return sb.toString();
        }
    }

    private final PthArchive arc;
    private final ClipVit clip;
    private final float[] gW0, gB0, gW2, gB2, headW, headB;

    public OmniAidModel(File pth) throws IOException {
        this.arc = new PthArchive(pth);
        if (!arc.has(REQUIRED_TENSOR)) {
            arc.close();
            throw new IOException("not an OmniAID checkpoint: missing " + REQUIRED_TENSOR);
        }
        this.clip = new ClipVit(arc);
        this.gW0 = arc.readFloats("gating_network.network.0.weight");
        this.gB0 = arc.readFloats("gating_network.network.0.bias");
        this.gW2 = arc.readFloats("gating_network.network.2.weight");
        this.gB2 = arc.readFloats("gating_network.network.2.bias");
        this.headW = arc.readFloats("head.weight");
        this.headB = arc.readFloats("head.bias");
    }

    public int tensorCount() { return arc.tensorCount(); }

    /** @param chw normalized [3,336,336]. */
    public Result predict(float[] chw) throws IOException {
        long t0 = System.currentTimeMillis();
        try (PointerScope s = new PointerScope()) {
            // 1) router features from the untouched tower
            FloatPointer h = clip.embed(chw, s);
            FloatPointer moeInput = new FloatPointer((long) ClipVit.SEQ * ClipVit.DIM);
            s.attach(moeInput);
            Nn.copy(h, moeInput, (long) ClipVit.SEQ * ClipVit.DIM);
            float[] routeFeat = clip.forwardClip(h, s);

            // 2) gate over the five semantic experts
            int hidden = gB0.length;
            float[] act = new float[hidden];
            for (int i = 0; i < hidden; i++) {
                float acc = gB0[i];
                int base = i * ClipVit.DIM;
                for (int j = 0; j < ClipVit.DIM; j++) acc += gW0[base + j] * routeFeat[j];
                act[i] = Math.max(0f, acc);
            }
            int sem = gB2.length;
            float[] logits = new float[sem];
            for (int i = 0; i < sem; i++) {
                float acc = gB2[i];
                int base = i * hidden;
                for (int j = 0; j < hidden; j++) acc += gW2[base + j] * act[j];
                logits[i] = acc;
            }
            int[] top = topK(logits, TOP_K);
            float[] gateW = softmaxOf(logits, top);

            int[] experts = new int[top.length + 1];
            float[] gates = new float[top.length + 1];
            System.arraycopy(top, 0, experts, 0, top.length);
            System.arraycopy(gateW, 0, gates, 0, top.length);
            experts[top.length] = ARTIFACT_EXPERT;
            gates[top.length] = 1f;

            // 3) MoE tower
            float[] cls = clip.forwardMoe(moeInput, experts, gates, logits, s);

            float l0 = headB[0], l1 = headB[1];
            for (int j = 0; j < ClipVit.DIM; j++) {
                l0 += cls[j] * headW[j];
                l1 += cls[j] * headW[ClipVit.DIM + j];
            }
            float p = (float) (1.0 / (1.0 + Math.exp(l0 - l1)));
            return new Result(l0, l1, p, experts, gates, logits,
                    System.currentTimeMillis() - t0, Nn.backendReport());
        }
    }

    private static int[] topK(float[] v, int k) {
        int[] idx = new int[k];
        boolean[] used = new boolean[v.length];
        for (int i = 0; i < k; i++) {
            int best = -1;
            for (int j = 0; j < v.length; j++) {
                if (used[j]) continue;
                if (best < 0 || v[j] > v[best]) best = j;
            }
            idx[i] = best;
            used[best] = true;
        }
        return idx;
    }

    private static float[] softmaxOf(float[] logits, int[] idx) {
        float max = Float.NEGATIVE_INFINITY;
        for (int i : idx) max = Math.max(max, logits[i]);
        float sum = 0f;
        float[] e = new float[idx.length];
        for (int i = 0; i < idx.length; i++) {
            e[i] = (float) Math.exp(logits[idx[i]] - max);
            sum += e[i];
        }
        for (int i = 0; i < e.length; i++) e[i] /= sum;
        return e;
    }

    @Override public void close() throws IOException { arc.close(); }
}
