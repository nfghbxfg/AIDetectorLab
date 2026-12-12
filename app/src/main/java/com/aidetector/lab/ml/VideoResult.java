package com.aidetector.lab.ml;

/** Video-level detection result: every sampled frame plus the fused decision. */
public final class VideoResult {

    public final float[] frameTimes;      // seconds from the start
    public final float[] frameLogits;     // raw per-frame logit (single-class head)
    public final float[] frameProbs;      // sigmoid(frameLogits[i])
    public final float meanLogit;         // official fusion of all sampled frames
    public final float probFake;          // sigmoid(meanLogit)
    public final long durationMs;
    public final int width;
    public final int height;
    public final boolean refined;         // a second, locally denser pass ran
    public final long millis;
    public final String backend;

    public VideoResult(float[] frameTimes, float[] frameLogits, float[] frameProbs,
                       float meanLogit, float probFake, long durationMs, int width, int height,
                       boolean refined, long millis, String backend) {
        this.frameTimes = frameTimes;
        this.frameLogits = frameLogits;
        this.frameProbs = frameProbs;
        this.meanLogit = meanLogit;
        this.probFake = probFake;
        this.durationMs = durationMs;
        this.width = width;
        this.height = height;
        this.refined = refined;
        this.millis = millis;
        this.backend = backend;
    }

    public int frameCount() {
        return frameTimes.length;
    }
}
