# import llm_utils
import dataclasses
import json
from transformers import AutoTokenizer, AutoConfig
import torch
import numpy as np
from ml_dtypes import bfloat16
from axengine import InferenceSession
from tqdm import tqdm
from PIL import Image
import argparse
import os
import json
from tqdm import tqdm
from vl_utils import cross_entropy_loss_numpy


def post_process(data, topk=1, topp=0.9, temperature=0.6):
    def top_p(l: np.ndarray, p: float) -> np.ndarray:
        index = np.argsort(l)
        res = l.copy()
        sum_p = 0
        for i in index[::-1]:
            if sum_p >= p:
                res[i] = 0
            sum_p += res[i]
        return res / sum_p

    def softmax(l: np.ndarray) -> np.ndarray:
        l_max = l - l.max()
        l_exp = np.exp(l_max)
        res = l_exp / np.sum(l_exp)
        return res.astype(np.float64)

    r = data.astype(np.float32)
    r = r.flatten()
    # topk
    candidate_index = np.argpartition(r, -topk)[-topk:]
    candidate_value = r[candidate_index]
    # temperature
    candidate_value /= temperature
    # softmax
    candidate_soft = softmax(candidate_value)
    # topp
    candidate_soft = top_p(candidate_soft, topp)
    candidate_soft = candidate_soft.astype(np.float64) / candidate_soft.sum()
    pos = np.random.multinomial(1, candidate_soft).argmax()
    next_token = candidate_index[pos]
    return next_token, candidate_index, candidate_soft


def generate_slice_indices(token_len, prefill=128, expand=512):
    remaining = max(0, token_len - prefill)
    extra_blocks = (remaining + expand - 1) // expand
    return list(range(extra_blocks + 1))


class Infer_engine(object):
    def __init__(self, hf_model_path, axmodel_path, model_name):
        self.hf_model_path = hf_model_path
        self.axmodel_path = axmodel_path
        self.model_name = model_name

        self.cfg = AutoConfig.from_pretrained(hf_model_path, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(hf_model_path, trust_remote_code=True, use_fast=False)

        if os.path.exists(f"{axmodel_path}/model.embed_tokens.weight.npy"):
            self.embeds = np.load(f"{axmodel_path}/model.embed_tokens.weight.npy")
            
        elif os.path.exists(f"{axmodel_path}/model.embed_tokens.weight.bfloat16.bin"):
            embeds = np.fromfile(f"{axmodel_path}/model.embed_tokens.weight.bfloat16.bin", dtype=bfloat16)
            self.embeds = embeds.reshape(self.cfg.vocab_size, -1)
        else:
            raise ValueError("not support embed type")
        self.embed_dim = self.embeds.shape[1]

        print(f"embed dtype: {self.embeds.dtype}, shape: {self.embeds.shape}")

        prefill_decoder_sessins = []
        for i in tqdm(range(self.cfg.num_hidden_layers), desc="Init InferenceSession"):
            print(f"loading model from {axmodel_path}/{model_name}_p128_l{i}_together.axmodel")
            session = InferenceSession(f"{axmodel_path}/{model_name}_p128_l{i}_together.axmodel")
            prefill_decoder_sessins.append(session)
            # 打印模型输入输出信息
            print(f"inputs:{session.get_inputs(0)} outputs: {session.get_outputs(0)}")
            print(f"inputs:{session.get_inputs(1)} outputs: {session.get_outputs(1)}")
            print(f"inputs:{session.get_inputs(2)} outputs: {session.get_outputs(2)}")
            print(f"inputs:{session.get_inputs(3)} outputs: {session.get_outputs(3)}")
            print(f"inputs:{session.get_inputs(4)} outputs: {session.get_outputs(4)}")
            print(f"inputs:{session.get_inputs(5)} outputs: {session.get_outputs(5)}")
        self.prefill_decoder_sessins = prefill_decoder_sessins

        ## lmhead + lmhead输入输出信息
        self.post_process_session = InferenceSession(f"{axmodel_path}/{model_name}_post.axmodel")
        print(f"inputs:{self.post_process_session.get_inputs(0)} outputs: {self.post_process_session.get_outputs(0)}")
        print("model load done!")

    def prefill(self, token_ids, lastN = 2559):
        cfg = self.cfg
        prefill_data = np.take(self.embeds, token_ids, axis=0)
        token_len = len(token_ids)
        print("\nstart to prefilling.....")
        print("prefill token_len: ", token_len)

        kv_dim = cfg.hidden_size // cfg.num_attention_heads * cfg.num_key_value_heads
        kv_dim = cfg.hidden_size if self.model_name == "qwen3" else kv_dim

        k_caches = [
            np.zeros((1, lastN, kv_dim), dtype=bfloat16)
            for _ in range(cfg.num_hidden_layers)
        ]
        v_caches = [
            np.zeros((1, lastN, kv_dim), dtype=bfloat16)
            for _ in range(cfg.num_hidden_layers)
        ]

        input_prefill_len = 128
        kv_mask_expand_len = 128 # 512

        slice_indexs = generate_slice_indices(token_len, input_prefill_len, input_prefill_len)
        print(f"slice_indexs is {slice_indexs}")

        logits = []
        if input_prefill_len > 0:
            for slice_index in slice_indexs:
                if slice_index == 0:
                    current_slice_len = input_prefill_len
                else:
                    current_slice_len = kv_mask_expand_len

                indices = np.array(
                    list(
                        range(
                            slice_index * input_prefill_len,
                            (slice_index + 1) * input_prefill_len,
                        )
                    ),
                    np.uint32,
                ).reshape((1, input_prefill_len))

                ## 准备输入的mask与input_ids_embeds
                mask = (
                    np.zeros((1, input_prefill_len, current_slice_len * slice_index + input_prefill_len))
                    - 65536
                )
                data = np.zeros((1, input_prefill_len, cfg.hidden_size)).astype(bfloat16)
                for i, t in enumerate(
                    range(
                        slice_index * input_prefill_len,
                        (slice_index + 1) * input_prefill_len,
                    )
                ):
                    if t < len(token_ids):
                        mask[:, i, : slice_index * input_prefill_len + i + 1] = 0
                        data[:, i : i + 1, :] = (
                            prefill_data[t]
                            .reshape((1, 1, cfg.hidden_size))
                            .astype(bfloat16)
                        )

                if slice_index == slice_indexs[-1]:
                    curlen_procd = token_len - slice_index * input_prefill_len # curlen_procd 是当前处理数据的长度
                else:
                    curlen_procd = input_prefill_len

                ## prefill 推理
                mask = mask.astype(bfloat16)
                for i in range(cfg.num_hidden_layers):
                    input_feed = {
                        "K_cache": (
                            k_caches[i][:, 0: current_slice_len * slice_index, :]
                            if slice_index
                            else np.zeros((1, 1, cfg.hidden_size), dtype=bfloat16)
                        ),
                        "V_cache": (
                            v_caches[i][:, 0: current_slice_len * slice_index, :]
                            if slice_index
                            else np.zeros((1, 1, cfg.hidden_size), dtype=bfloat16)
                        ),
                        "indices": indices,
                        "input": data,
                        "mask": mask,
                    }
                    outputs = self.prefill_decoder_sessins[i].run(None, input_feed, shape_group=slice_index + 1)

                    k_caches[i][
                        :,
                        slice_index * input_prefill_len : 
                        slice_index * input_prefill_len + curlen_procd, # current_slice_len
                        :,
                    ] = outputs[0][:, :curlen_procd, :]

                    v_caches[i][
                        :,
                        slice_index * input_prefill_len : 
                        slice_index * input_prefill_len + curlen_procd, # current_slice_len
                        :,
                    ] = outputs[1][:, :curlen_procd, :]

                    data = outputs[2]

                logit = []
                for i in range(curlen_procd):
                    t_logit = self.post_process_session.run(
                        None,
                        {
                            "input": data[:, i, None, :]
                        })[0]
                    logit.append(t_logit)
                logit = np.concatenate(logit, axis=1)
                logits.append(logit)
                print(f"logit shape: {logit.shape}")
                print("slice prefill done", slice_index)
            
            logits = np.concatenate(logits, axis=1)
            print(f"logits shape: {logits.shape}")
        return logits




if __name__ == "__main__":

    ## qwen2.5-1.5b
    hf_model_path = "Qwen2.5-1.5B-Instruct-GPTQ-Int8"
    axmodel_path  = "Qwen2.5-1.5B-Instruct-GPTQ-Int8_axmodel"
    model_name = "qwen2"
    lastN = 2559

    ## qwen3-0.6b
    hf_model_path = "/media/root/my_sdcard/1_aigc/Qwen3-0.6B/qwen3_tokenizer"
    axmodel_path  = "/media/root/my_sdcard/1_aigc/Qwen3-0.6B/qwen3-0.6b-ax650"
    model_name = "qwen3"
    json_file = "asserts/gsm8k_17d799_qwen3_0.6B_pred.json"
    lastN = 2047

    # ## qwen3-1.7b
    # hf_model_path = "/media/root/my_sdcard/1_aigc/Qwen3-1.7B/qwen3_tokenizer"
    # axmodel_path  = "/media/root/my_sdcard/1_aigc/Qwen3-1.7B/qwen3-1.7b-ax650"
    # model_name = "qwen3"
    # json_file = "asserts/gsm8k_17d799_qwen3_1.7b_pred.json"
    # lastN = 2047

    # ## qwen3-1.7b-GPTQ-Int4
    # hf_model_path = "/media/root/my_sdcard/1_aigc/Qwen3-1.7B/qwen3_tokenizer"
    # axmodel_path  = "/media/root/my_sdcard/1_aigc/Qwen3-1.7B-GPTQ-Int4/Qwen3-1.7B-AX650-c256_p3584-int4"
    # model_name = "qwen3"
    # json_file = "asserts/gsm8k_17d799_qwen3_1.7b_pred.json"
    # lastN = 2047

    infer_engine = Infer_engine(hf_model_path, axmodel_path, model_name)

    import pdb; pdb.set_trace()

    text = "你知道 `床前明月光,疑是地上霜`是谁写的吗?"
    messages = [
        {"role": "system", "content": "你的名字叫小智(allen), 你是一个人畜无害的 AI 助手. 深圳市今天(4月1日)阴天, 愚人节, 气温在 14°C 至 19°C 之间, 微风."},
        {"role": "user", "content": text}
    ]

    tokenizer = infer_engine.tokenizer
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    model_inputs = tokenizer([text], return_tensors="np")
    token_ids = model_inputs.input_ids[0].tolist()

    logits = infer_engine.prefill(token_ids, lastN)

    with open(json_file, 'r') as f:
        datas = json.loads(f.read())

    loss = 0.0
    num_batches = 0
    for key, item in tqdm(datas.items()):
        input_ids = item['input_ids']
        gen_index = item['gen_index']

        logits = infer_engine.prefill(input_ids, lastN)

        shift_logits = logits[:, gen_index:-1, :][0]
        shift_labels = input_ids[gen_index+1:]

        ce_loss = cross_entropy_loss_numpy(shift_logits, shift_labels)
        print(f"ce_loss: {ce_loss}, ppl loss: {np.exp(ce_loss)}")
        loss += ce_loss
        num_batches += 1
        if num_batches >= 100:
            break

    ppl_loss = np.exp(loss / num_batches)
    print(f"num: {num_batches}, ppl loss: {ppl_loss}")