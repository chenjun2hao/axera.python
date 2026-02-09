from axengine import InferenceSession
from ml_dtypes import bfloat16
import numpy as np
from preprocess_qwen2 import Qwen2VLImageProcessorExport
from PIL import Image
from transformers.image_utils import PILImageResampling
from glob import glob
from tqdm import tqdm


class InferenceSessionVit:
    def __init__(self, model_path):
        print("load model from", model_path)
        self.session = InferenceSession(model_path)
        print(f"""\ninputs:  {self.session.get_inputs(0)}\noutputs: {self.session.get_outputs(0)}""")

    def vit_infer(self, pixel_values):
        t, seq_len, _, _ = pixel_values.shape
        vit_outputs = []
        for i in range(t):
            # run vision model
            out = self.session.run(None, {"hidden_states": pixel_values[i, None]}, shape_group=0)[0]
            vit_outputs.append(out.astype(bfloat16))
        
        vit_output = np.concatenate(vit_outputs, axis=0)
        return vit_output[None, :, :] # [1, n_patches, hidden_size]

def cos_sim_per_row_then_mean_np(A: np.ndarray, B: np.ndarray):
    dot = np.sum(A * B, axis=1)
    norm_A = np.linalg.norm(A, axis=1)
    norm_B = np.linalg.norm(B, axis=1)
    sim = dot / (norm_A * norm_B + 1e-10)
    avg_sim = np.mean(sim)
    return avg_sim


if __name__ == "__main__":
    model_path = "/media/root/my_sdcard/1_aigc/Qwen2.5-VL-3B-Instruct/Qwen2.5-VL-3B-Instruct-AX650-chunk_prefill_512/Qwen2.5-VL-3B-Instruct_vision_nchw448.axmodel"
    image_size = 448
    model_path = "/media/root/my_sdcard/1_aigc/Qwen2.5-VL-3B-GPTQ-Int4/Qwen2.5-VL-3B-Instruct_vision_image_392.axmodel"
    image_size = 392
    vit_session = InferenceSessionVit(model_path)

    file_path = "asserts/ppl_vlm_qwen2.5-vl-3b-axera-392/vit/*.png"
    files = glob(file_path)

    # import pdb; pdb.set_trace()

    sim = 0.0
    count = 0
    for file in tqdm(files):
        image = Image.open(file)
        image = image.resize((image_size, image_size))
        img_processor = Qwen2VLImageProcessorExport(max_pixels=448*448, patch_size=14, temporal_patch_size=2, merge_size=2)
        pixel_values, grid_thw = img_processor._preprocess(image, do_resize=False, resample=PILImageResampling.BICUBIC, 
                                            do_rescale=False, do_normalize=False, 
                                            do_convert_rgb=True)
        
        image_features = vit_session.vit_infer(pixel_values)
        
        bin_file = file.replace(".png", ".bin")
        torch_image_feature = np.fromfile(bin_file, dtype=np.float32)
        torch_image_feature = torch_image_feature.reshape(image_features.shape)

        # per_sim = cos_sim_per_row_then_mean_np(image_features.astype(np.float32)[0], torch_image_feature[0])
        per_sim = cos_sim_per_row_then_mean_np(image_features[0], torch_image_feature[0])
        sim += per_sim
        count += 1
        print(f"sim {per_sim:.4f}")
    
    print(f"count {count} sim {sim / count}")


