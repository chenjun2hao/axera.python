import os
import gc
import math
import json
import torch
import numpy as np
from PIL import Image
from glob import glob
from tqdm import tqdm
from ml_dtypes import bfloat16
from axengine import InferenceSession
from transformers import AutoTokenizer, AutoConfig, AutoProcessor
from qwen_vl_utils import process_vision_info
from transformers.image_utils import PILImageResampling

# 假设这些本地工具函数已存在
from preprocess_qwen2 import Qwen2VLImageProcessorExport
from utils_qwen3 import get_rope_index
from utils_qwen2 import cross_entropy_loss_numpy


class Qwen2VLInference:
    def __init__(self, checkpoint_dir, vision_model_path, tokenizer_dir=None, 
                 prefill_len=512, chunk_len=128):
        self.checkpoint_dir = checkpoint_dir
        self.tokenizer_dir = tokenizer_dir if tokenizer_dir else checkpoint_dir
        self.prefill_len = prefill_len
        self.chunk_len = chunk_len
        
        # 1. 加载配置和 Tokenizer
        print("Loading Config and Processor...")
        self.cfg = AutoConfig.from_pretrained(self.tokenizer_dir, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_dir, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(self.tokenizer_dir)
        
        # # 2. 加载 Vision Session
        # print(f"Loading Vision Model: {vision_model_path}")
        # self.vit_session = InferenceSession(vision_model_path)
        # print(f"""\ninputs:  {self.vit_session.get_inputs(0)}\noutputs: {self.vit_session.get_outputs(0)}""")

        self.vit_session = None

        self.img_processor = Qwen2VLImageProcessorExport(
            max_pixels=448*448, patch_size=14, temporal_patch_size=2, merge_size=2
        )
        
        # 3. 加载 Prefill Decoder Sessions (Layers)
        print("Loading Decoder Layers...")
        self.prefill_sessions = []
        for i in range(self.cfg.text_config.num_hidden_layers):
            if chunk_len > 0:
                model_name = f"qwen3_vl_text_p{chunk_len}_l{i}_together.axmodel"
            else:
                model_name = f"qwen3_vl_text_p{prefill_len}_l{i}_together.axmodel"
            session = InferenceSession(os.path.join(self.checkpoint_dir, model_name))
            self.prefill_sessions.append(session)
            
        # 4. 加载 Post Session
        self.post_session = InferenceSession(os.path.join(self.checkpoint_dir, "qwen3_vl_text_post.axmodel"))

        # # 5. 加载 Embeddings
        # embed_path = os.path.join(self.checkpoint_dir, "model.embed_tokens.weight.bfloat16.bin")
        # self.embeds = np.fromfile(embed_path, dtype=bfloat16)
        # self.embeds = self.embeds.reshape(151936, -1).astype(bfloat16)
        
        print("Model Class Initialization Done!")

    def _vit_infer(self, pixel_values):
        t, seq_len, _, _ = pixel_values.shape
        vit_outputs = []
        for i in range(t):
            # run vision model
            out = self.vit_session.run(None, {"hidden_states": pixel_values[i, None]}, shape_group=0)[0]
            vit_outputs.append(out.astype(bfloat16))
        
        vit_output = np.concatenate(vit_outputs, axis=0)
        return vit_output[None, :, :] # [1, n_patches, hidden_size]

    @staticmethod
    def _post_process(data, topk=1, topp=0.001, temperature=0.1):
        def softmax(l):
            l_max = l - l.max()
            l_exp = np.exp(l_max)
            return l_exp / np.sum(l_exp)

        def top_p(l, p):
            index = np.argsort(l)
            res = l.copy()
            sum_p = 0
            for i in index[::-1]:
                if sum_p >= p: res[i] = 0
                sum_p += res[i]
            return res / sum_p

        r = data.astype(np.float32).flatten()
        candidate_index = np.argpartition(r, -topk)[-topk:]
        candidate_value = r[candidate_index] / temperature
        candidate_soft = softmax(candidate_value)
        candidate_soft = top_p(candidate_soft, topp)
        candidate_soft = candidate_soft.astype(np.float64) / candidate_soft.sum()
        
        pos = np.random.multinomial(1, candidate_soft).argmax()
        return candidate_index[pos], candidate_index, candidate_soft


    def prefill(self, prefill_data, token_ids, deepstack_visual_embeds=None):
        # # 1. 准备文本 Input
        # messages = [{"role": "user", "content": [{"type": "image", "image": image_path}, {"type": "text", "text": prompt}]}]
        # text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # image_inputs, video_inputs = process_vision_info(messages)
        # inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
        
        # token_ids = inputs['input_ids'].squeeze().numpy().tolist()
        # position_ids, _ = get_rope_index(self.cfg, inputs["input_ids"], image_grid_thw=inputs['image_grid_thw'])

        # # 2. Vision 推理
        # image = Image.open(image_path).resize((448, 448))
        # pixel_values, _ = self.img_processor._preprocess(
        #     image, do_resize=True, resample=PILImageResampling.BICUBIC, 
        #     do_rescale=False, do_normalize=False, do_convert_rgb=True
        # )
        # vit_features = self._vit_infer(pixel_values)

        # # 3. 构造 Embedding 并插入 Vision 特征
        # prefill_data = np.take(self.embeds, token_ids, axis=0).astype(bfloat16)
        # image_start_index = np.where(np.array(token_ids) == 151652)[0][0]
        # image_insert_index = image_start_index + 1
        # prefill_data[image_insert_index : image_insert_index + vit_features.shape[1]] = vit_features[0]

        # shape: prefill_data: token_len x hidden_size
        # position_ids: 3 x 1 x token_len
        # token_ids: list of token ids
        temp_ids = torch.from_numpy(np.array(token_ids))[None, :]
        temp_grid_thw = torch.tensor([[1, 24, 24]])  
        position_ids, _ = get_rope_index(self.cfg, temp_ids, image_grid_thw=temp_grid_thw)


        # 4. 准备缓存和 Mask
        token_len = len(token_ids)
        chunk_num = math.ceil(token_len / self.chunk_len)
        visual_pos_masks = np.zeros([chunk_num*self.chunk_len]).astype(bool)
        visual_pos_masks[0:token_len] = (temp_ids.squeeze().numpy()==151655) | (temp_ids.squeeze().numpy()==151656)
        visual_pos_masks = visual_pos_masks.reshape(1,-1)

        cfg = self.cfg.text_config
        sub_d = cfg.head_dim if cfg.head_dim else cfg.hidden_size // cfg.num_attention_heads
        kv_dim = sub_d * cfg.num_key_value_heads
        lastN = 2047
        
        k_caches = [np.zeros((1, lastN, kv_dim), dtype=bfloat16) for _ in range(cfg.num_hidden_layers)]
        v_caches = [np.zeros((1, lastN, kv_dim), dtype=bfloat16) for _ in range(cfg.num_hidden_layers)]

        indices = np.zeros((3, self.prefill_len), dtype=np.uint32)
        indices[:, 0:token_len] = position_ids.squeeze(1).numpy().astype(np.uint32)

        mask = (np.zeros((1, self.prefill_len, self.prefill_len)) - 65536).astype(bfloat16)
        for i in range(token_len):
            mask[:, i, : i + 1] = 0

        # 5. Prefill (Chunked)
        current_data = np.zeros((1, self.prefill_len, cfg.hidden_size)).astype(bfloat16)
        current_data[:, :token_len, :] = prefill_data
        
        # 逐层处理
        layer_input = current_data
        for i in range(cfg.num_hidden_layers):
            chunk_outputs = []
            for ck in range(chunk_num):
                gid = ck + 1
                start, end = ck * self.chunk_len, (ck + 1) * self.chunk_len
                
                if ck == 0:
                    input_feed = {
                        "K_cache": np.zeros((1, 1, cfg.hidden_size), dtype=bfloat16),
                        "V_cache": np.zeros((1, 1, cfg.hidden_size), dtype=bfloat16),
                        "indices": indices[:, start:end],
                        "input": layer_input[:, start:end],
                        "mask": mask[:, start:end, start:end],
                    }
                else:
                    input_feed = {
                        "K_cache": k_caches[i][:, :start, :],
                        "V_cache": v_caches[i][:, :start, :],
                        "indices": indices[:, start:end],
                        "input": layer_input[:, start:end],
                        "mask": mask[:, start:end, 0:end],
                    }
                
                outputs = self.prefill_sessions[i].run(None, input_feed, shape_group=gid)
                k_caches[i][:, start:end, :] = outputs[0][:, :self.chunk_len, :]
                v_caches[i][:, start:end, :] = outputs[1][:, :self.chunk_len, :]
                chunk_outputs.append(outputs[2][:, :self.chunk_len, :])
            
            layer_input = np.concatenate(chunk_outputs, axis=1)

            if deepstack_visual_embeds is not None and i in range(len(deepstack_visual_embeds)):
                layer_input[visual_pos_masks] = layer_input[visual_pos_masks] +  deepstack_visual_embeds[i]

        # 6. 过lmhead
        logits = []
        for i in range(token_len):
            token_feat = layer_input[:, i, None, :]
            t_logit = self.post_session.run(None, {"input": token_feat})[0]
            logits.append(t_logit)
        logits = np.concatenate(logits, axis=1)  
        return logits

if __name__ == "__main__":
    CKPT = "/media/root/my_sdcard/1_aigc/Qwen3-VL-2B-Instruct/Qwen3-VL-2B-Instruct-AX650-c128_p1152"
    VIT_MODEL = f"{CKPT}/Qwen3-VL-2B-Instruct_vision_nchw448.axmodel"
    TOKENIZER_PATH = "/media/root/my_sdcard/1_aigc/Qwen3-VL-2B-Instruct/qwen3-vl-tokenizer"

    engine = Qwen2VLInference(CKPT, VIT_MODEL, tokenizer_dir=TOKENIZER_PATH)

    embed_dir = "asserts/ppl_vlm_qwen3-vl-2b-axera-384/bin"
    json_files = "asserts/ppl_vlm_qwen3-vl-2b-axera-384/mmvet.json"
    with open(json_files, 'r') as f:
        datas = json.load(f)

    loss = 0.0
    num_batches = 0
    for item in tqdm(datas):
        prompt = item['prompt']
        token_ids = item['input_ids']
        gen_index = item['gen_idx']
        assert len(token_ids) <= engine.prefill_len, "Token length exceeds prefill length!"

        embed_file = os.path.join(embed_dir, os.path.basename(item['embed_name']))
        prefill_data = np.fromfile(embed_file, dtype=np.float32)
        prefill_data = prefill_data.reshape(len(token_ids), -1).astype(bfloat16)
        assert prefill_data.shape[1] == engine.cfg.text_config.hidden_size

        deepfile = embed_file.replace(".bin", ".npy")
        deepstack_visual_embeds = np.load(deepfile)
        # import pdb; pdb.set_trace()
        deepstack_visual_embeds = [emb.astype(bfloat16) for emb in deepstack_visual_embeds]

        logits = engine.prefill(prefill_data, token_ids, deepstack_visual_embeds=deepstack_visual_embeds)

        shift_logits = logits[:, gen_index:-1, :][0]
        shift_labels = token_ids[gen_index+1:]

        ce_loss = cross_entropy_loss_numpy(shift_logits, shift_labels)
        print(f"ce_loss: {ce_loss}, ppl loss: {np.exp(ce_loss)}")
        loss += ce_loss
        num_batches += 1
        if num_batches >= 100:
            break

    ppl_loss = np.exp(loss / num_batches)
    print(f"num: {num_batches}, ppl loss: {ppl_loss}")