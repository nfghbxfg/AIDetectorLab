package com.aidetector.lab.ml;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.PointerScope;

import java.io.File;
import java.io.IOException;

/** VINA: unified AI-generated image / video-frame detector (DINOv3 ViT-L/16 + linear head). */
public final class VinaModel implements AutoCloseable {

    public static final String REQUIRED_TENSOR = "backbone.embeddings.cls_token";

    public static final class Result {
        public final float logit;
        public final float probFake;
        public final long millis;
        public final String backend;

        Result(float logit, float probFake, long millis, String backend) {
            this.logit = logit;
            this.probFake = probFake;
            this.millis = millis;
            this.backend = backend;
        }
    }

    private final PthArchive arc;
    private final DinoVit vit;
    private final float[] headW;
    private final float headB;

    public VinaModel(File pth) throws IOException {
        this.arc = new PthArchive(pth);
        if (!arc.has(REQUIRED_TENSOR)) {
            arc.close();
            throw new IOException("not a VINA checkpoint: missing " + REQUIRED_TENSOR);
        }
        this.vit = new DinoVit(arc);
        this.headW = arc.readFloats("head.weight");
        this.headB = arc.readFloats("head.bias")[0];
    }

    public int tensorCount() { return arc.tensorCount(); }

    /** @param chw normalized [3,256,256]; returns the fake probability. */
    public Result predict(float[] chw) throws IOException {
        long t0 = System.currentTimeMillis();
        try (PointerScope s = new PointerScope()) {
            FloatPointer h = vit.embed(chw, s);
            float[] feat = vit.forward(h, s);
            float logit = headB;
            for (int i = 0; i < feat.length; i++) logit += feat[i] * headW[i];
            float p = (float) (1.0 / (1.0 + Math.exp(-logit)));
            return new Result(logit, p, System.currentTimeMillis() - t0, Nn.backendReport());
        }
    }

    @Override public void close() throws IOException { arc.close(); }
}
