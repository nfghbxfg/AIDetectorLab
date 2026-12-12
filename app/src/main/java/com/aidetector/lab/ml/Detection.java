package com.aidetector.lab.ml;

/** Model-agnostic inference result. */
public final class Detection {

    public final String modelName;
    public final float probFake;
    /** Binary head logits; only meaningful when {@link #hasRouting} is true. */
    public final float logitReal;
    public final float logitFake;
    public final boolean hasRouting;
    public final int[] experts;
    public final float[] gates;
    public final float[] gateLogits;
    public final long preprocessMillis;
    public final long inferenceMillis;
    public final String backend;
    public final int sourceWidth;
    public final int sourceHeight;

    private Detection(String modelName, float probFake, float logitReal, float logitFake,
                      boolean hasRouting, int[] experts, float[] gates, float[] gateLogits,
                      long preprocessMillis, long inferenceMillis, String backend,
                      int sourceWidth, int sourceHeight) {
        this.modelName = modelName;
        this.probFake = probFake;
        this.logitReal = logitReal;
        this.logitFake = logitFake;
        this.hasRouting = hasRouting;
        this.experts = experts;
        this.gates = gates;
        this.gateLogits = gateLogits;
        this.preprocessMillis = preprocessMillis;
        this.inferenceMillis = inferenceMillis;
        this.backend = backend;
        this.sourceWidth = sourceWidth;
        this.sourceHeight = sourceHeight;
    }

    static Detection vina(float logit, float prob, long pre, long infer, String backend,
                          int w, int h) {
        return new Detection("VINA", prob, Float.NaN, logit, false, null, null, null,
                pre, infer, backend, w, h);
    }

    static Detection omniaid(OmniAidModel.Result r, long pre, int w, int h) {
        return new Detection("OmniAID-Mirage", r.probFake, r.logitReal, r.logitFake, true,
                r.experts, r.gates, r.gateLogits, pre, r.millis, r.backend, w, h);
    }


    /** Confidence phrasing that avoids over-claiming on borderline inputs. */
    public String confidenceLabel() {
        float p = Math.max(probFake, 1f - probFake);
        if (p >= 0.95f) return "高置信";
        if (p >= 0.75f) return "较可信";
        return "临界样本";
    }
}
