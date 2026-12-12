package com.aidetector.lab.ml;

import java.io.File;
import java.io.IOException;

/**
 * Facade that turns a decoded ARGB bitmap into a detection result using one of the two
 * checkpoints.
 *
 * <p>Opening a 1-3 GB archive costs a pickle walk and a central-directory scan, so the
 * most recently used model handle is cached across runs. Weights themselves are still
 * streamed layer by layer on every forward — nothing is ever held resident — and a new
 * key (different file or mode) closes the old handle first.
 *
 * <p>{@link #invalidate()} must be called whenever the checkpoint file on disk is deleted
 * or replaced, so the next run re-opens the new file instead of reading the stale handle.
 */
public final class Engine {

    public interface Stage {
        void onStage(String text);
    }

    private static final Object LOCK = new Object();
    private static String cachedKey;
    private static AutoCloseable cachedModel;

    private Engine() {
    }

    public static Detection run(boolean omniAid, File checkpoint, int[] argb, int width, int height,
                                Stage stage) throws IOException {
        if (stage != null) {
            stage.onStage("预处理图像");
        }
        long t0 = System.currentTimeMillis();
        float[] chw = omniAid
                ? ImageOps.forOmniAid(argb, width, height)
                : ImageOps.forVina(argb, width, height);
        long pre = System.currentTimeMillis() - t0;

        if (stage != null) {
            stage.onStage(omniAid ? "加载 OmniAID 权重并执行双塔前向" : "加载 VINA 权重并执行 ViT-L 前向");
        }
        if (omniAid) {
            OmniAidModel model = (OmniAidModel) acquire(true, checkpoint);
            OmniAidModel.Result r = model.predict(chw);
            return Detection.omniaid(r, pre, width, height);
        }
        VinaModel model = (VinaModel) acquire(false, checkpoint);
        VinaModel.Result r = model.predict(chw);
        return Detection.vina(r.logit, r.probFake, pre, r.millis, r.backend, width, height);
    }


    /**
     * Drops the cached model handle. Call after the checkpoint file is deleted or replaced
     * on disk; safe to call at any time from any thread.
     */
    public static void invalidate() {
        synchronized (LOCK) {
            if (cachedModel != null) {
                closeQuietly(cachedModel);
                cachedModel = null;
                cachedKey = null;
            }
        }
    }

    private static AutoCloseable acquire(boolean omni, File checkpoint) throws IOException {
        synchronized (LOCK) {
            String key = checkpoint.getAbsolutePath() + "|" + omni;
            if (cachedModel != null && !key.equals(cachedKey)) {
                closeQuietly(cachedModel);
                cachedModel = null;
                cachedKey = null;
            }
            if (cachedModel == null) {
                cachedModel = omni ? new OmniAidModel(checkpoint) : new VinaModel(checkpoint);
                cachedKey = key;
            }
            return cachedModel;
        }
    }

    private static void closeQuietly(AutoCloseable c) {
        try {
            c.close();
        } catch (Exception ignored) {
        }
    }
}
