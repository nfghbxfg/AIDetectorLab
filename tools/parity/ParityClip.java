import com.aidetector.lab.ml.ClipVit;
import com.aidetector.lab.ml.ImageOps;
import com.aidetector.lab.ml.PthArchive;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.PointerScope;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;

/** Prints CLIP tower intermediates so they can be diffed against the PyTorch reference. */
public class ParityClip {
    public static void main(String[] a) throws Exception {
        if (a.length < 2) {
            System.err.println("usage: ParityClip <image.png> <checkpoint.pth>");
            System.exit(2);
        }
        BufferedImage bi = ImageIO.read(new File(a[0]));
        int w = bi.getWidth(), h = bi.getHeight();
        int[] argb = bi.getRGB(0, 0, w, h, null, 0, w);
        float[] chw = ImageOps.forOmniAid(argb, w, h);
        System.out.printf("chw 0=%.6f 100=%.6f 50000=%.6f%n", chw[0], chw[100], chw[50000]);
        try (PthArchive arc = new PthArchive(new File(a[1]));
             PointerScope s = new PointerScope()) {
            ClipVit clip = new ClipVit(arc);
            FloatPointer hd = clip.embed(chw, s);
            double n = 0;
            for (int j = 0; j < 1024; j++) n += hd.get(j) * hd.get(j);
            System.out.printf("embed cls[:8]");
            for (int j = 0; j < 8; j++) System.out.printf(" %.6f", hd.get(j));
            System.out.printf("  norm=%.5f%n", Math.sqrt(n));
            float[] pooled = clip.forwardClip(hd, s);
            System.out.printf("pooled[:8]");
            for (int j = 0; j < 8; j++) System.out.printf(" %.6f", pooled[j]);
            System.out.println();
        }
    }
}
