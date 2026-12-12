package com.aidetector.lab.model;

/**
 * Single source of truth for the two supported checkpoints.
 *
 * <p>Rules baked into these constants:
 * <ul>
 *   <li>No weights are shipped inside the APK. Both entries point at remote files.</li>
 *   <li>Hugging Face downloads go through the hf-mirror.com mirror.</li>
 *   <li>GitHub links point at github.com directly, never a GitHub mirror.</li>
 * </ul>
 *
 * <p>Both checkpoints are the unmodified official PyTorch {@code .pth} archives. The app
 * parses and executes them as-is; nothing is converted to ONNX/TFLite/LiteRT.
 */
public final class ModelCatalog {

    public static final String ID_OMNIAID = "omniaid";
    public static final String ID_VINA = "vina";

    public static final ModelSpec OMNIAID = new ModelSpec(
            ID_OMNIAID,
            "OmniAID-Mirage",
            "路由特征 + 6 专家 MoE，针对扩散模型生成的伪造图像训练",
            "checkpoint_omniaid_v1.pth",
            "https://hf-mirror.com/Yunncheng/OmniAID/resolve/main/ckpt/checkpoint_omniaid_v1.pth",
            "https://github.com/yunncheng/OmniAID",
            "https://hf-mirror.com/Yunncheng/OmniAID",
            3_269_036_790L,
            "b616d6511b52b855ea92f4952e0d46dc26082515bd658fc9545fdfd044bad9b7",
            "CLIP ViT-L/14 @336",
            "2 × ViT-L 前向 + top-2 专家",
            "MIT");

    public static final ModelSpec VINA = new ModelSpec(
            ID_VINA,
            "VINA",
            "DINOv3 ViT-L/16 统一检测器，图像与视频帧共用一套权重",
            "VINA_DINOv3-L_140k+DDA.pth",
            "https://hf-mirror.com/mgiant/VINA_checkpoints/resolve/main/VINA_DINOv3-L_140k%2BDDA.pth",
            "https://github.com/mgiant/VINA",
            "https://hf-mirror.com/mgiant/VINA_checkpoints",
            1_212_678_500L,
            "1c46c9d82be7d4ecb618b2735d9701f09321dfc90c3b338ee88af32033d1c59d",
            "DINOv3 ViT-L/16 @256",
            "单塔 ViT-L + 线性头",
            "仓库未声明");

    private ModelCatalog() {
    }

    public static ModelSpec byId(String id) {
        if (ID_VINA.equals(id)) {
            return VINA;
        }
        return OMNIAID;
    }
}
