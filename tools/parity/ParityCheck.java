import com.aidetector.lab.ml.*;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.PointerScope;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;

/** Desktop parity harness: runs the very same Java inference path used on device. */
public class ParityCheck {

    static int[] loadArgb(File f) throws Exception {
        BufferedImage img = ImageIO.read(f);
        int w = img.getWidth(), h = img.getHeight();
        int[] argb = img.getRGB(0, 0, w, h, null, 0, w);
        System.out.println("image " + w + "x" + h);
        return argb;
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            System.err.println("usage: ParityCheck <vina|omniaid> <image.png> <checkpoint.pth>");
            System.exit(2);
        }
        String mode = args[0];
        File img = new File(args[1]);
        File ckpt = new File(args[2]);

        BufferedImage bi = ImageIO.read(img);
        int w = bi.getWidth(), h = bi.getHeight();
        int[] argb = bi.getRGB(0, 0, w, h, null, 0, w);

        long t0 = System.currentTimeMillis();
        if ("vina".equals(mode)) {
            float[] chw = ImageOps.forVina(argb, w, h);
            System.out.printf("chw probes  0_0_0=%.6f 0_10_20=%.6f 1_128_128=%.6f 2_255_255=%.6f 2_100_200=%.6f%n",
                    chw[0], chw[10 * 256 + 20], chw[256 * 256 + 128 * 256 + 128],
                    chw[2 * 256 * 256 + 255 * 256 + 255], chw[2 * 256 * 256 + 100 * 256 + 200]);
            try (VinaModel m = new VinaModel(ckpt)) {
                System.out.println("tensors " + m.tensorCount());
                VinaModel.Result r = m.predict(chw);
                System.out.printf("logit=%.6f prob=%.6f  (%d ms, %s)%n", r.logit, r.probFake, r.millis, r.backend);
            }
        } else {
            float[] chw = ImageOps.forOmniAid(argb, w, h);
            try (OmniAidModel m = new OmniAidModel(ckpt)) {
                System.out.println("tensors " + m.tensorCount());
                OmniAidModel.Result r = m.predict(chw);
                System.out.printf("logitReal=%.6f logitFake=%.6f prob=%.6f%n", r.logitReal, r.logitFake, r.probFake);
                System.out.println("routing " + r.routingText());
                System.out.printf("gateLogits %s  (%d ms, %s)%n",
                        java.util.Arrays.toString(r.gateLogits), r.millis, r.backend);
            }
        }
        System.out.println("total " + (System.currentTimeMillis() - t0) + " ms");
    }
}
