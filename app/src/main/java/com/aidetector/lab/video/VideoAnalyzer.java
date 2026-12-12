package com.aidetector.lab.video;

import android.content.Context;
import android.graphics.Bitmap;
import android.net.Uri;

import com.aidetector.lab.ml.Detection;
import com.aidetector.lab.ml.Engine;
import com.aidetector.lab.ml.Nn;
import com.aidetector.lab.ml.VideoAggregation;
import com.aidetector.lab.ml.VideoResult;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

/**
 * Video AI detection, following the official VINA test script: sample several frames,
 * run the image model on each, average the per-frame logits over time and pass the mean
 * logit through sigmoid ({@code test.py}: {@code logits.view(b,t,-1).mean(dim=1)}).
 *
 * <p>Two-pass sampling on top of the official fusion:
 * <ol>
 *   <li><b>Pass 1</b> — four frames evenly spaced across the clip (official 'uniform').</li>
 *   <li><b>Pass 2</b> — if P(AI) is not clearly low (>= 0.35, i.e. the uncertain band or a
 *       confirmed AI verdict), the two most suspicious frames get one neighbour before and
 *       after them; all eight frames are then fused with the same mean-logit rule.</li>
 * </ol>
 * Pass 2 refines the decision without ever changing the official fusion formula.
 */
public final class VideoAnalyzer {

    public interface Progress {
        void onStage(String text);
    }

    /** Probe result used by the UI before running inference. */
    public static final class VideoInfo {
        public final long durationMs;
        public final int width;
        public final int height;
        public final Bitmap cover;

        VideoInfo(long durationMs, int width, int height, Bitmap cover) {
            this.durationMs = durationMs;
            this.width = width;
            this.height = height;
            this.cover = cover;
        }
    }

    private static final int FIRST_PASS = 4;
    private static final int REFINE_ANCHORS = 2;
    private static final long MIN_GAP_MS = 300;

    private VideoAnalyzer() {
    }

    /** Reads metadata and the cover frame; cheap enough for the background thread. */
    public static VideoInfo probe(Context ctx, Uri uri) throws IOException {
        try (VideoFrameSampler sampler = new VideoFrameSampler(ctx, uri)) {
            Bitmap cover = null;
            try {
                cover = sampler.frameAt(0);
            } catch (IOException ignored) {
                // A video may fail to decode at exactly 0 ms; the UI can live without a cover.
            }
            return new VideoInfo(sampler.durationMs(), sampler.width(), sampler.height(), cover);
        }
    }

    public static VideoResult analyze(Context ctx, Uri uri, File checkpoint, Progress progress)
            throws IOException {
        long t0 = System.currentTimeMillis();
        try (VideoFrameSampler sampler = new VideoFrameSampler(ctx, uri)) {
            long duration = sampler.durationMs();

            List<long[]> sampled = new ArrayList<>();   // {timeMs, logitBits}

            long[] firstTimes = uniformTimes(duration, FIRST_PASS);
            for (int i = 0; i < firstTimes.length; i++) {
                if (progress != null) {
                    progress.onStage("抽帧分析 第 " + (i + 1) + "/" + firstTimes.length + " 帧");
                }
                sampled.add(sampleFrame(sampler, checkpoint, firstTimes[i]));
            }

            float p1 = VideoAggregation.probability(logitsOf(sampled));
            boolean refined = false;
            if (VideoAggregation.needsRefinement(p1)) {
                refined = true;
                long delta = Math.max(400, duration / 25);
                int[] anchors = topAnchors(sampled, REFINE_ANCHORS);
                List<Long> extra = new ArrayList<>();
                for (int a : anchors) {
                    long base = sampled.get(a)[0];
                    extra.add(clamp(base - delta, duration));
                    extra.add(clamp(base + delta, duration));
                }
                int idx = 0;
                for (long t : extra) {
                    idx++;
                    if (isTooClose(t, sampled, delta)) {
                        continue;   // already covered by an existing sample
                    }
                    if (progress != null) {
                        progress.onStage("边界复核 第 " + idx + "/" + extra.size()
                                + " 帧（" + String.format(java.util.Locale.US, "%.1f s", t / 1000.0) + "）");
                    }
                    sampled.add(sampleFrame(sampler, checkpoint, t));
                }
            }

            // report chronologically
            sampled.sort(Comparator.comparingLong(v -> v[0]));
            int n = sampled.size();
            float[] times = new float[n];
            float[] frameLogits = new float[n];
            float[] frameProbs = new float[n];
            for (int i = 0; i < n; i++) {
                times[i] = sampled.get(i)[0] / 1000f;
                frameLogits[i] = Float.intBitsToFloat((int) sampled.get(i)[1]);
                frameProbs[i] = VideoAggregation.sigmoid(frameLogits[i]);
            }
            float mean = VideoAggregation.meanLogit(frameLogits);
            float prob = VideoAggregation.sigmoid(mean);
            return new VideoResult(times, frameLogits, frameProbs, mean, prob,
                    duration, sampler.width(), sampler.height(), refined,
                    System.currentTimeMillis() - t0, Nn.backendReport());
        }
    }

    /** Even spacing including both ends, mirroring the official linspace(0, total-1, n). */
    static long[] uniformTimes(long durationMs, int n) {
        long[] out = new long[n];
        long last = Math.max(0, (long) (durationMs * 0.98));
        for (int i = 0; i < n; i++) {
            out[i] = n == 1 ? last / 2 : last * i / (n - 1);
        }
        return out;
    }

    /** Decodes one frame and runs VINA on it; returns {timeMs, logitBits}. */
    private static long[] sampleFrame(VideoFrameSampler sampler, File checkpoint, long timeMs)
            throws IOException {
        Bitmap bmp = sampler.frameAt(timeMs);
        float logit;
        try {
            int w = bmp.getWidth();
            int h = bmp.getHeight();
            int[] argb = new int[w * h];
            bmp.getPixels(argb, 0, w, 0, 0, w, h);
            Detection d = Engine.run(false, checkpoint, argb, w, h, null);
            logit = d.logitFake;
        } finally {
            bmp.recycle();
        }
        return new long[]{timeMs, Float.floatToIntBits(logit)};
    }

    /** Indices of the highest-logit (most AI-like) sampled frames. */
    private static int[] topAnchors(List<long[]> sampled, int k) {
        Integer[] idx = new Integer[sampled.size()];
        for (int i = 0; i < idx.length; i++) idx[i] = i;
        Arrays.sort(idx, (a, b) -> Float.compare(
                Float.intBitsToFloat((int) sampled.get(b)[1]),
                Float.intBitsToFloat((int) sampled.get(a)[1])));
        int[] out = new int[Math.min(k, idx.length)];
        for (int i = 0; i < out.length; i++) out[i] = idx[i];
        return out;
    }

    private static boolean isTooClose(long t, List<long[]> sampled, long delta) {
        long gap = Math.max(MIN_GAP_MS, delta / 4);
        for (long[] s : sampled) {
            if (Math.abs(s[0] - t) < gap) return true;
        }
        return false;
    }

    private static long clamp(long t, long duration) {
        return Math.max(0, Math.min(t, duration - 1));
    }

    private static float[] logitsOf(List<long[]> sampled) {
        float[] out = new float[sampled.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = Float.intBitsToFloat((int) sampled.get(i)[1]);
        }
        return out;
    }
}
