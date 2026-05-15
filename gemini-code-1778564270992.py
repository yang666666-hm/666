"""
LISA [SEG] Token Reverse Probe — 破解 [SEG] 的黑盒
====================================================
不想只看热力图？直接把 [SEG] 的隐空间向量"翻译"回语言。

两种方法：
  Method 1 (LM-head Probe): 用 LLM 自带的词表映射层做投影。快，但带
    有"下一token预测"的偏见。
  Method 2 (Linear Probe): 用 Ridge Regression 学习一个从隐空间到
    词表的线性映射 W。完全独立于模型的 lm_head，无预测偏见。

回答你关心的问题：
  - "Apple", "Red"       → 模型只是在做视觉定位
  - "Fragile", "Gravity" → 模型在推理物体属性
  - 语言模型内部的 [SEG] 确实承载了超越坐标的语义信息


Usage:
    python gemini-code-1778564270992.py \
        --image imgs/example2.jpg \
        --prompt "Can you segment the food that tastes spicy and hot?" \
        --version ./LISA-7B-v1 \
        --precision fp16
"""

import os
# 模型已下载到本地，不再走镜像
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "7200"

import argparse
import sys

import huggingface_hub

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, BitsAndBytesConfig, CLIPImageProcessor

from model.LISA import LISAForCausalLM
from model.llava import conversation as conversation_lib
from model.llava.mm_utils import tokenizer_image_token
from model.segment_anything.utils.transforms import ResizeLongestSide
from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                         DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX)


# ============================================================
# 语义分类词典 —— 用来判断模型是在"看"还是在"想"
# ============================================================
VISUAL_WORDS = {
    # 颜色
    "red", "blue", "green", "yellow", "white", "black", "brown", "pink",
    "orange", "purple", "gray", "grey", "dark", "light", "bright",
    # 形状 / 空间
    "round", "square", "circle", "left", "right", "top", "bottom", "center",
    "corner", "edge", "front", "back", "side", "middle", "upper", "lower",
    "above", "below", "near", "next", "behind", "small", "large", "big",
    "tiny", "long", "short", "wide", "narrow",
    # 材质 / 纹理 (纯视觉可辨)
    "wood", "metal", "glass", "plastic", "fabric", "paper", "stone",
}

ATTRIBUTE_WORDS = {
    # 物理属性 (推论)
    "heavy", "lightweight", "fragile", "soft", "hard", "sharp", "blunt",
    "rough", "smooth", "wet", "dry", "hot", "cold", "warm", "cool",
    # 功能属性 (推论)
    "edible", "drinkable", "portable", "movable", "fixed", "flexible",
    # 抽象属性
    "expensive", "cheap", "new", "old", "clean", "dirty", "broken",
    "fresh", "rotten", "ripe", "raw", "cooked", "dangerous", "safe",
    # 情感/主观
    "beautiful", "ugly", "delicious", "disgusting", "comfortable",
    "useful", "useless", "important", "necessary",
}


def categorize_token(token_str, prob):
    """把解码出的 token 分到视觉类 or 属性推理类"""
    clean = token_str.strip().lower().rstrip('.,;:!?"')
    if clean in VISUAL_WORDS:
        return "VISUAL"
    if clean in ATTRIBUTE_WORDS:
        return "ATTRIBUTE"
    return "OTHER"


# ============================================================
# 参数
# ============================================================
def parse_args(args):
    parser = argparse.ArgumentParser(description="LISA [SEG] Reverse Probe")
    parser.add_argument("--version", default="xinlai/LISA-13B-llama2-v1")
    parser.add_argument("--image", required=True, type=str)
    parser.add_argument("--prompt", required=True, type=str)
    parser.add_argument("--precision", default="fp16", type=str,
                        choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument("--vision-tower", default="openai/clip-vit-large-patch14", type=str)
    parser.add_argument("--load_in_8bit", action="store_true", default=False)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument("--conv_type", default="llava_llama_2", type=str,
                        choices=["llava_v1", "llava_llama_2"])
    parser.add_argument("--top_k", default=30, type=int,
                        help="每种方法展示多少个 top 词")
    parser.add_argument("--method", default="both", type=str,
                        choices=["lm_head", "linear_probe", "both"],
                        help="lm_head | linear_probe (Ridge回归) | both (全部)")
    parser.add_argument("--layers", default="last", type=str,
                        choices=["last", "all"],
                        help="last: 只取最后一层 | all: 逐层分析")
    return parser.parse_args(args)


# ============================================================
# 图像预处理 (和 chat.py 一致)
# ============================================================
def preprocess(
    x,
    pixel_mean=torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1),
    pixel_std=torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1),
    img_size=1024,
) -> torch.Tensor:
    x = (x - pixel_mean) / pixel_std
    h, w = x.shape[-2:]
    padh = img_size - h
    padw = img_size - w
    x = F.pad(x, (0, padw, 0, padh))
    return x


# ============================================================
# 模型加载
# ============================================================
def download_model_sequential(model_id, cache_dir=None):
    """
    一次只下一个文件，避免 hf-mirror 的 1 小时链接过期。
    先下小文件（config），再下大文件（权重分片）。
    """
    print(f"\n[预下载] 从 {model_id} 逐个下载文件（避免并发超时）...\n")

    # 获取文件列表
    try:
        repo_files = huggingface_hub.list_repo_files(model_id)
    except Exception:
        print("[预下载] 获取文件列表失败，跳过预下载，由 from_pretrained 处理")
        return

    # 小文件优先，大文件排后
    small_files, big_files = [], []
    for f in repo_files:
        if f.endswith(".bin") or f.endswith(".safetensors"):
            big_files.append(f)
        else:
            small_files.append(f)

    for filename in small_files + big_files:
        print(f"  ── 下载: {filename}")
        try:
            huggingface_hub.hf_hub_download(
                repo_id=model_id,
                filename=filename,
                cache_dir=cache_dir,
                resume_download=True,
            )
            print(f"     ✓ 完成")
        except Exception as e:
            print(f"     ✗ 失败: {e}")
            print(f"     (重跑脚本会续传，不用担心)")

    print(f"\n[预下载] 完成\n")


def load_model(args):
    tokenizer = AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

    torch_dtype = torch.float32
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.half

    kwargs = {"torch_dtype": torch_dtype}
    if args.load_in_4bit:
        kwargs.update({
            "torch_dtype": torch.half,
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                llm_int8_skip_modules=["visual_model"],
            ),
        })
    elif args.load_in_8bit:
        kwargs.update({
            "torch_dtype": torch.half,
            "quantization_config": BitsAndBytesConfig(
                llm_int8_skip_modules=["visual_model"],
                load_in_8bit=True,
            ),
        })

    # 预下载：逐个文件下载，避免并发超时
    if args.version.startswith("xinlai/"):
        download_model_sequential(args.version)

    model = LISAForCausalLM.from_pretrained(
        args.version,
        low_cpu_mem_usage=True,
        vision_tower=args.vision_tower,
        seg_token_idx=args.seg_token_idx,
        **kwargs,
    )

    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype)

    if args.load_in_4bit or args.load_in_8bit:
        pass  # 量化模型 by default 已在 GPU 上
    elif args.precision == "bf16":
        model = model.bfloat16().cuda()
    elif args.precision == "fp16":
        model = model.half().cuda()
        vision_tower = model.get_model().get_vision_tower()
        vision_tower.to(dtype=torch.half, device="cuda:0")
    elif args.precision == "fp32":
        model = model.float().cuda()

    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(device="cuda:0")

    clip_image_processor = CLIPImageProcessor.from_pretrained(model.config.vision_tower)
    transform = ResizeLongestSide(args.image_size)

    model.eval()
    return model, tokenizer, clip_image_processor, transform


# ============================================================
# Prompt 构建
# ============================================================
def build_prompt(text_query, args):
    conv = conversation_lib.conv_templates[args.conv_type].copy()
    conv.messages = []
    prompt = DEFAULT_IMAGE_TOKEN + "\n" + text_query
    if args.use_mm_start_end:
        replace_token = (
            DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        )
        prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token)
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], "")
    return conv.get_prompt()


# ============================================================
# 图像加载
# ============================================================
def preprocess_image(image_path, clip_image_processor, transform, args):
    image_np = cv2.imread(image_path)
    image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    original_size = image_np.shape[:2]

    image_clip = (
        clip_image_processor.preprocess(image_np, return_tensors="pt")["pixel_values"][0]
        .unsqueeze(0)
        .cuda()
    )
    if args.precision == "bf16":
        image_clip = image_clip.bfloat16()
    elif args.precision == "fp16":
        image_clip = image_clip.half()

    image = transform.apply_image(image_np)
    resize_size = image.shape[:2]

    image = (
        preprocess(torch.from_numpy(image).permute(2, 0, 1).contiguous())
        .unsqueeze(0)
        .cuda()
    )
    if args.precision == "bf16":
        image = image.bfloat16()
    elif args.precision == "fp16":
        image = image.half()

    return image_clip, image, original_size, resize_size


# ============================================================
# 核心：提取 [SEG] 的隐藏状态
# ============================================================
def get_seg_hidden_states(model, input_ids, image_clip, seg_token_idx,
                           layers="last"):
    """
    跑一遍 generate，返回：
      - text_output: 模型生成的完整文本
      - seg_hidden:  [SEG] token 在 (指定层) 的隐藏状态
      - seg_hidden_all_layers: dict {layer_idx: hidden_tensor} (仅当 layers='all')
      - output_tokens: 模型输出的 token 序列
    """
    with torch.no_grad():
        outputs = model.generate(
            images=image_clip,
            input_ids=input_ids,
            max_new_tokens=512,
            num_beams=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
            use_cache=False,
        )

    output_ids = outputs.sequences[0]
    output_ids_filtered = output_ids[output_ids != IMAGE_TOKEN_INDEX]
    text_output = tokenizer.decode(output_ids_filtered, skip_special_tokens=False)
    text_output = text_output.replace("\n", "").replace("  ", " ")
    if "ASSISTANT:" in text_output:
        text_output = text_output.split("ASSISTANT:")[-1].strip()

    # 找到 [SEG] 在序列中的位置
    seg_mask = output_ids == seg_token_idx
    seg_indices = seg_mask.nonzero(as_tuple=True)[0]

    if len(seg_indices) == 0:
        return text_output, None, None, output_ids

    seg_pos = seg_indices[0].item()
    input_len = input_ids.shape[1]
    gen_step = seg_pos - input_len

    # --- 提取最后一层 ---
    seg_hidden_last = None
    seg_hidden_all = {}
    num_gen_steps = len(outputs.hidden_states)

    def _extract_last_token(hidden_tensor):
        """兼容 2D [B,D] / 3D [B,S,D] / 1D [D] 的 hidden state"""
        if hidden_tensor.dim() == 3:
            return hidden_tensor[0, -1, :].clone()
        elif hidden_tensor.dim() == 2:
            return hidden_tensor[-1, :].clone()
        else:
            return hidden_tensor.clone()

    if gen_step >= 0 and gen_step < num_gen_steps:
        step_hidden_tuple = outputs.hidden_states[gen_step]  # (layer_0, ..., layer_N)
        num_layers = len(step_hidden_tuple)

        # debug
        _sample_shape = tuple(step_hidden_tuple[-1].shape)
        print(f"\n[DEBUG] num_gen_steps={num_gen_steps}, gen_step={gen_step}, "
              f"num_layers={num_layers}, hidden_shape={_sample_shape}")

        seg_hidden_last = _extract_last_token(step_hidden_tuple[-1])

        if layers == "all":
            for l_idx in range(num_layers):
                seg_hidden_all[l_idx] = _extract_last_token(step_hidden_tuple[l_idx])
    elif num_gen_steps > 0:
        last_tuple = outputs.hidden_states[-1]
        _sample_shape = tuple(last_tuple[-1].shape)
        print(f"\n[DEBUG] fallback: num_gen_steps={num_gen_steps}, "
              f"num_layers={len(last_tuple)}, hidden_shape={_sample_shape}")
        seg_hidden_last = _extract_last_token(last_tuple[-1])
        if layers == "all":
            for l_idx in range(len(last_tuple)):
                seg_hidden_all[l_idx] = _extract_last_token(last_tuple[l_idx])

    return text_output, seg_hidden_last, seg_hidden_all, output_ids


# ============================================================
# Method 1: LM-head Probe
#   把 [SEG] 向量 × 输出权重矩阵 → 词表概率分布
#   = "LLM 自己认为这个位置最该出什么词"
# ============================================================
def probe_via_lm_head(model, tokenizer, seg_hidden, top_k, seg_token_idx):
    print("\n" + "=" * 65)
    print("Method 1: LM-Head Probe")
    print("  原理: [SEG] × lm_head_weight^T → vocab_logits")
    print("  含义: LLM 自身的输出层认为这个向量最接近哪些词")
    print("=" * 65)

    lm_head = model.lm_head
    h = seg_hidden.float()
    if h.dim() < 2:
        h = h.reshape(1, -1)
    logits = lm_head(h).squeeze(0)
    probs = torch.softmax(logits, dim=-1)
    topk_p, topk_i = torch.topk(probs, top_k)

    return print_topk(tokenizer, topk_p, topk_i, seg_token_idx, probs)


# ============================================================
# Method 2: Linear Probe (Ridge Regression) — 独立于 lm_head 的反向映射
#   学习一个从隐空间到词表的线性映射 W:
#     E @ W ≈ I  (E=token embedding矩阵, I=vocab×vocab单位矩阵)
#   解: W = (EᵀE + λI)⁻¹ Eᵀ
#   然后对 [SEG]: logits = h @ W
#   = 完全独立于模型 lm_head 的反向映射
# ============================================================
def probe_via_linear_probe(model, tokenizer, seg_hidden, top_k, seg_token_idx, l2_lambda=0.1):
    print("\n" + "=" * 65)
    print("Method 2: Linear Probe (Ridge Regression)")
    print("  原理: 学习 E @ W ≈ I_vocab → W = (EᵀE + λI)⁻¹ Eᵀ")
    print("        再用 h @ W 得到 [SEG] 的词表分布")
    print("  含义: 逆向映射——如果 [SEG] 是一个 token embedding，")
    print("        它最可能是哪个词？(无 lm_head 预测偏见)")
    print(f"  λ = {l2_lambda}")
    print("=" * 65)

    embed_weight = model.model.embed_tokens.weight  # [V, D]
    emb = embed_weight.float()
    V, D = emb.shape

    # W = (EᵀE + λI)⁻¹ @ Eᵀ
    # EᵀE: [D, D], inverse: [D, D], W: [D, V]
    ETE = emb.T @ emb  # [D, D]
    reg = l2_lambda * torch.eye(D, device=emb.device, dtype=torch.float32)
    try:
        inv = torch.linalg.inv(ETE + reg)  # [D, D]
    except torch.linalg.LinAlgError:
        # fallback: pseudo-inverse
        print("  [!] 矩阵奇异，退化为伪逆")
        inv = torch.linalg.pinv(ETE + reg)

    W = inv @ emb.T  # [D, V]

    # 对 [SEG] 施加映射
    h = seg_hidden.float()
    if h.dim() < 2:
        h = h.reshape(1, -1)
    logits = (h @ W).squeeze(0)  # [1, V] → [V]
    probs = torch.softmax(logits, dim=-1)
    topk_p, topk_i = torch.topk(probs, top_k)

    # 打印结果
    print(f"\n{'Token':24s} {'Prob':>10s}  {'Category'}")
    print("-" * 55)
    visual_n, attr_n, other_n = 0, 0, 0
    for prob, idx in zip(topk_p.squeeze(0), topk_i.squeeze(0)):
        word = tokenizer.decode([idx]).strip()
        if word.startswith("<") and word.endswith(">"):
            continue
        cat = categorize_token(word, prob.item())
        if cat == "VISUAL":
            visual_n += 1
        elif cat == "ATTRIBUTE":
            attr_n += 1
        else:
            other_n += 1
        print(f"  {word:<22s} {prob.item():>10.6f}  [{cat}]")

    seg_prob = probs[seg_token_idx].item()
    print(f"\n  [SEG] token 自身概率: {seg_prob:.6f}")
    print(f"  📊 分类统计: 视觉 {visual_n} | 属性推理 {attr_n} | 其他 {other_n}")
    if attr_n > visual_n * 0.5:
        print("  🔬 结论: Linear Probe 发现 [SEG] 包含属性推理信息")
    else:
        print("  👁  结论: Linear Probe 发现 [SEG] 偏向视觉描述")


# ============================================================
# 逐层分析 —— 看从浅层到深层，语义如何变化
# ============================================================
def probe_across_layers(model, tokenizer, seg_hidden_all, top_k, seg_token_idx):
    lm_head = model.lm_head
    num_layers = len(seg_hidden_all)
    print("\n" + "=" * 65)
    print(f"Layer-wise Analysis: [SEG] 语义在 {num_layers} 层中的演化")
    print("  每一层取 top-3 词，观察语义如何逐步构建")
    print("=" * 65)

    # 每隔几层采样
    step = max(1, num_layers // 4)
    layer_indices = sorted(set(
        [0, 1, 2] +
        list(range(step, num_layers, step)) +
        [num_layers - 1]
    ))
    layer_indices = [i for i in layer_indices if 0 <= i < num_layers]

    print(f"\n{'Layer':<8s} {'Top-3 Words'}")
    print("-" * 65)
    for l_idx in layer_indices:
        if l_idx not in seg_hidden_all:
            continue
        h = seg_hidden_all[l_idx].float()
        if h.dim() < 2:
            h = h.reshape(1, -1)
        logits = lm_head(h).squeeze(0)
        probs = torch.softmax(logits, dim=-1)
        topk_p, topk_i = torch.topk(probs, 3)
        words = []
        for p, i in zip(topk_p, topk_i):
            w = tokenizer.decode([i]).strip().replace("\n", "")
            words.append(f"{w}({p.item():.3f})")
        print(f"  L{l_idx:<5d}  {', '.join(words)}")


# ============================================================
# 打印工具 —— 分类展示
# ============================================================
def print_topk(tokenizer, topk_p, topk_i, seg_token_idx, all_probs):
    """打印 LM-head 探测结果，并分类"""
    print(f"\n{'Token':24s} {'Prob':>10s}  {'Category'}")
    print("-" * 55)

    visual_n, attr_n, other_n = 0, 0, 0
    for prob, idx in zip(topk_p, topk_i):
        word = tokenizer.decode([idx]).strip()
        # 去掉特殊 token
        if word.startswith("<") and word.endswith(">"):
            continue
        cat = categorize_token(word, prob.item())
        if cat == "VISUAL":
            visual_n += 1
        elif cat == "ATTRIBUTE":
            attr_n += 1
        else:
            other_n += 1
        print(f"  {word:<22s} {prob.item():>10.6f}  [{cat}]")

    seg_prob = all_probs[seg_token_idx].item()
    print(f"\n  [SEG] token 自身概率: {seg_prob:.6f}")
    print(f"\n  📊 分类统计: 视觉 {visual_n} | 属性推理 {attr_n} | 其他 {other_n}")
    if attr_n > visual_n * 0.5:
        print("  🔬 结论: [SEG] 包含较多属性推理信息，不只是视觉定位")
    else:
        print("  👁  结论: [SEG] 以视觉描述为主，偏向空间定位")

    return visual_n, attr_n



# ============================================================
# 主流程
# ============================================================
def reverse_probe(model, tokenizer, image_path, text_prompt, args,
                  clip_image_processor, transform):
    prompt = build_prompt(text_prompt, args)
    image_clip, image, original_size, resize_size = preprocess_image(
        image_path, clip_image_processor, transform, args)

    input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
    input_ids = input_ids.unsqueeze(0).cuda()

    print("\n" + "█" * 65)
    print(f"  Prompt: {text_prompt}")
    print(f"  Image:  {image_path}")
    print("█" * 65)

    # --- 第一步：跑模型，提取 [SEG] 隐藏状态 ---
    text_output, seg_hidden, seg_hidden_all, output_ids = get_seg_hidden_states(
        model, input_ids, image_clip, args.seg_token_idx, layers=args.layers)

    print(f"\n📝 LISA 生成文本: {text_output}")

    if seg_hidden is None:
        print("\n[!] 模型没有输出 <SEG> token，无法探测。")
        print("    试试换一个明确要求分割的 prompt，比如：")
        print('    "Can you segment the xxx in this image? Please output segmentation mask."')
        return

    # --- 第二步：逐层分析 (可选) ---
    if args.layers == "all" and seg_hidden_all:
        probe_across_layers(model, tokenizer, seg_hidden_all,
                            args.top_k, args.seg_token_idx)

    # --- 第三步：LM-Head Probe ---
    if args.method in ("lm_head", "both"):
        probe_via_lm_head(model, tokenizer, seg_hidden, args.top_k, args.seg_token_idx)

    # --- 第三步：Linear Probe (Ridge Regression) ---
    if args.method in ("linear_probe", "both"):
        probe_via_linear_probe(model, tokenizer, seg_hidden, args.top_k, args.seg_token_idx)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])

    if not os.path.exists(args.image):
        print(f"Error: Image not found: {args.image}")
        sys.exit(1)

    print("Loading LISA model...")
    model, tokenizer, clip_image_processor, transform = load_model(args)
    print("Model loaded.\n")

    reverse_probe(
        model=model,
        tokenizer=tokenizer,
        image_path=args.image,
        text_prompt=args.prompt,
        args=args,
        clip_image_processor=clip_image_processor,
        transform=transform,
    )
