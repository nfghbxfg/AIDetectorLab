import com.aidetector.lab.ml.ImageOps;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileOutputStream;

/** Dumps the exact CHW tensor fed to the network so Python can diff it. */
public class ParityImage {
    public static void main(String[] a) throws Exception {
        if (a.length < 2) {
            System.err.println("usage: ParityImage <image.png> <output-dir>");
            System.exit(2);
        }
        BufferedImage bi = ImageIO.read(new File(a[0]));
        int w = bi.getWidth(), h = bi.getHeight();
        int[] argb = bi.getRGB(0, 0, w, h, null, 0, w);
        File outDir = new File(a[1]);
        if (!outDir.isDirectory() && !outDir.mkdirs()) {
            throw new java.io.IOException("cannot create output dir: " + outDir);
        }
        float[] omni = ImageOps.forOmniAid(argb, w, h);
        try (DataOutputStream out = new DataOutputStream(
                new FileOutputStream(new File(outDir, "java_chw_omni.f32")))) {
            for (float v : omni) out.writeFloat(v);
        }
        float[] vina = ImageOps.forVina(argb, w, h);
        try (DataOutputStream out = new DataOutputStream(
                new FileOutputStream(new File(outDir, "java_chw_vina.f32")))) {
            for (float v : vina) out.writeFloat(v);
        }
        System.out.println("wrote " + omni.length + " / " + vina.length + " floats");
    }
}
