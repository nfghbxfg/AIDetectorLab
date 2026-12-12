package com.aidetector.lab.ml;

/**
 * Video-level score fusion, matching the official VINA test script
 * ({@code test.py}): frame logits are averaged over the time axis and the mean logit is
 * passed through sigmoid. The average happens in logit space, never in probability space.
 */
public final class VideoAggregation {

    /** Below this the clip is confidently real and no refinement pass runs. */
    public static final float UNCERTAIN_LOW = 0.35f;
    /** Above this the clip is confidently AI; per product spec it still gets a refine pass. */
    public static final float UNCERTAIN_HIGH = 0.65f;

    private VideoAggregation() {
    }

    /** Arithmetic mean of per-frame logits (official fusion). */
    public static float meanLogit(float[] logits) {
        if (logits.length == 0) {
            throw new IllegalArgumentException("no frames");
        }
        float sum = 0f;
        for (float v : logits) {
            sum += v;
        }
        return sum / logits.length;
    }

    public static float sigmoid(float x) {
        return (float) (1.0 / (1.0 + Math.exp(-x)));
    }

    /** Video-level P(AI) from the mean logit, exactly like the official script. */
    public static float probability(float[] logits) {
        return sigmoid(meanLogit(logits));
    }

    /**
     * Whether a second, locally denser sampling pass should run: anything not clearly
     * real (>= 0.35) is re-checked, covering both the uncertain band and confirmed AI.
     */
    public static boolean needsRefinement(float probFake) {
        return probFake >= UNCERTAIN_LOW;
    }
}
