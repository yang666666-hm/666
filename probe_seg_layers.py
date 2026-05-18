"""
probe_seg_layers.py

从 LISA 模型各层提取 [SEG] token 隐藏状态，注入 SAM decoder 解码分割掩码。
用于探究 SEG token 在 LLM 不同层的表示演变 —— 何时具备文本推理能力，何时具备视觉分割能力。

用法:
    # Forward 模式 (推荐): 将 [SEG] 放在 assistant 回答中，一次前向传播获取所有层
    python probe_seg_layers.py \
        --image path/to/image.jpg \
        --prompt "Please segment the person in this image." \
        --output ./probe_output \
        --step 4

    # Generate 模式: 自回归生成，在生成 [SEG] 的时刻捕获各层隐藏状态
    python probe_seg_layers.py \
        --image path/to/image.jpg \
        --prompt "Please segment the person in this image." \
        --mode generate \
        --output ./probe_output \
        --step 4

输出:
    - layer_{XX}_mask.png: 每层 SEG 嵌入解码的分割掩码
    - layer_{XX}_overlay.png: 每层掩码叠加在原图上的效果
    - all_layers_grid.png: 所有层掩码的网格对比图
    - iou_by_layer.png: 各层 IoU 预测值折线图
    - results.npz: 所有掩码和 IoU 数值数据
"""

import argparse
import os
import sys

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


def preprocess(
    x,
    pixel_mean=torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1),
    pixel_std=torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1),
    img_size=1024,
) -> torch.Tensor:
    """Normalize pixel values and pad to a square input."""
    x = (x - pixel_mean) / pixel_std
    h, w = x.shape[-2:]
    padh = img_size - h
    padw = img_size - w
    x = F.pad(x, (0, padw, 0, padh))
    return x


def parse_args():
    parser = argparse.ArgumentParser(description="Probe SEG token representations across LLM layers")
    parser.add_argument("--version", default="xinlai/LISA-13B-llama2-v1", type=str)
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Please segment the person in this image.",
        help="Text prompt asking for segmentation",
    )
    parser.add_argument("--answer", type=str, default="Sure, [SEG].",
                        help="Expected assistant answer containing [SEG] (forward mode)")
    parser.add_argument("--mode", type=str, default="forward", choices=["forward", "generate"],
                        help="forward: SEG in input, one-pass; generate: autoregressive decode")
    parser.add_argument("--output", type=str, default="./probe_output", help="Output directory")
    parser.add_argument("--step", type=int, default=4,
                        help="Sample every N layers (default 4, set 1 for all)")
    parser.add_argument("--precision", default="bf16", type=str,
                        choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument("--conv_type", default="llava_v1", type=str,
                        choices=["llava_v1", "llava_llama_2"])
    parser.add_argument("--load_in_8bit", action="store_true", default=False)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument("--vision-tower", default="openai/clip-vit-large-patch14", type=str)
    parser.add_argument("--max_new_tokens", default=128, type=int,
                        help="Max tokens for generate mode")
    parser.add_argument("--no_grid", action="store_true", default=False,
                        help="Skip grid image generation")
    parser.add_argument("--save_npz", action="store_true", default=True,
                        help="Save results as npz for further analysis")
    return parser.parse_args()


def build_conversation_prompt(args):
    """Build the conversation prompt with [SEG] in the assistant's response."""
    conv = conversation_lib.conv_templates[args.conv_type].copy()
    conv.messages = []

    prompt = DEFAULT_IMAGE_TOKEN + "\n" + args.prompt
    if args.use_mm_start_end:
        replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token)

    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], args.answer)
    return conv.get_prompt()


def load_model(args):
    """Load LISA model and tokenizer, following chat.py convention."""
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
            "load_in_4bit": True,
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

    if args.precision == "bf16":
        model = model.bfloat16().cuda()
    elif args.precision == "fp16":
        model = model.half().cuda()
    elif args.precision == "fp32":
        model = model.float().cuda()

    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(device="cuda" if torch.cuda.is_available() else "cpu")

    clip_image_processor = CLIPImageProcessor.from_pretrained(model.config.vision_tower)
    transform = ResizeLongestSide(args.image_size)

    model.eval()
    return model, tokenizer, clip_image_processor, transform


def load_and_preprocess_image(args, image_path, clip_image_processor, transform):
    """Load image and produce both CLIP and SAM versions."""
    image_np = cv2.imread(image_path)
    image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    original_size = image_np.shape[:2]

    # CLIP image
    image_clip = clip_image_processor.preprocess(image_np, return_tensors="pt")["pixel_values"][0]
    image_clip = image_clip.unsqueeze(0).cuda()
    if args.precision == "bf16":
        image_clip = image_clip.bfloat16()
    elif args.precision == "fp16":
        image_clip = image_clip.half()
    else:
        image_clip = image_clip.float()

    # SAM image
    image_sam = transform.apply_image(image_np)
    resize_size = image_sam.shape[:2]
    image_sam = preprocess(
        torch.from_numpy(image_sam).permute(2, 0, 1).contiguous(),
        img_size=args.image_size,
    ).unsqueeze(0).cuda()
    if args.precision == "bf16":
        image_sam = image_sam.bfloat16()
    elif args.precision == "fp16":
        image_sam = image_sam.half()
    else:
        image_sam = image_sam.float()

    return image_np, original_size, resize_size, image_clip, image_sam


def decode_mask_from_seg_embedding(model, seg_embedding, image_embeddings, resize_size, original_size):
    """Decode a single SEG embedding through SAM prompt encoder + mask decoder."""
    sparse_embeddings, dense_embeddings = model.model.visual_model.prompt_encoder(
        points=None,
        boxes=None,
        masks=None,
        text_embeds=seg_embedding.unsqueeze(0).unsqueeze(1),
    )
    sparse_embeddings = sparse_embeddings.to(seg_embedding.dtype)
    low_res_masks, iou_predictions = model.model.visual_model.mask_decoder(
        image_embeddings=image_embeddings,
        image_pe=model.model.visual_model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )
    pred_mask = model.model.visual_model.postprocess_masks(
        low_res_masks,
        input_size=resize_size,
        original_size=original_size,
    )
    return pred_mask[:, 0], iou_predictions


def probe_forward_mode(model, input_ids, attention_mask, image_clip, image_sam,
                       resize_size, original_size, seg_token_idx, step):
    """
    Forward mode: SEG token is in the input text.
    Do one forward pass, extract SEG hidden states from ALL layers, decode masks.

    NOTE: We bypass LlavaLlamaForCausalLM.forward() because in eval mode it
    replaces the full hidden_states tuple with only the last layer (see
    llava_llama.py lines 124-127). Instead, we call prepare_inputs_labels_for_multimodal
    ourselves and then call model.model() (=LlamaModel) directly.
    """
    with torch.no_grad():
        # Get SAM image embeddings
        image_embeddings = model.get_visual_embs(image_sam)

        # Prepare multimodal inputs (replaces <image> tokens with projected CLIP features)
        (_, attn_mask_multimodal, _, inputs_embeds, _) = \
            model.prepare_inputs_labels_for_multimodal(
                input_ids, attention_mask, None, None, image_clip
            )

        # Directly call LlamaModel to get ALL hidden states (bypasses the buggy forward())
        outputs = model.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask_multimodal,
            output_hidden_states=True,
        )

    all_hidden_states = outputs.hidden_states  # tuple: (embedding, layer_0, layer_1, ..., layer_N)
    num_layers = len(all_hidden_states)

    # Build seg_token_mask with the same 255-offset hack as model_forward
    seg_token_mask = input_ids[:, 1:] == seg_token_idx
    seg_token_mask = torch.cat([
        seg_token_mask,
        torch.zeros((seg_token_mask.shape[0], 1)).bool().cuda(),
    ], dim=1)
    seg_token_mask = torch.cat([
        torch.zeros((seg_token_mask.shape[0], 255)).bool().cuda(),
        seg_token_mask,
    ], dim=1)

    if seg_token_mask.sum() == 0:
        print("[WARNING] No [SEG] token found in input. Is your answer template correct?")
        print(f"  seg_token_idx={seg_token_idx}, input_ids sample: {input_ids[0, :20].tolist()}")
        return None, num_layers

    results = {}
    sampled_layers = list(range(0, num_layers, step))
    if (num_layers - 1) not in sampled_layers:
        sampled_layers.append(num_layers - 1)  # always include last layer
    sampled_layers = sorted(set(sampled_layers))

    print(f"Total layers in hidden_states: {num_layers} (embedding + {num_layers - 1} transformer layers)")
    print(f"Sampling layers: {sampled_layers}")

    for layer_idx in sampled_layers:
        layer_hidden = all_hidden_states[layer_idx]  # [batch, seq_len, hidden_size]

        # Project through the trained text_hidden_fcs
        projected = model.model.text_hidden_fcs[0](layer_hidden)  # [batch, seq_len, 256]
        seg_emb = projected[seg_token_mask]  # [num_seg, 256]

        if seg_emb.shape[0] == 0:
            continue

        # Take the first SEG token if multiple
        seg_emb = seg_emb[0]

        pred_mask, iou_pred = decode_mask_from_seg_embedding(
            model, seg_emb, image_embeddings[0].unsqueeze(0),
            resize_size, original_size,
        )

        results[layer_idx] = {
            "mask": pred_mask.detach().cpu().numpy()[0],
            "iou": iou_pred.detach().cpu().numpy()[0, 0],
            "seg_emb_norm": seg_emb.norm().item(),
        }

    return results, num_layers


def probe_generate_mode(model, tokenizer, input_ids, image_clip, image_sam,
                        resize_size, original_size, seg_token_idx, step, max_new_tokens):
    """
    Generate mode: autoregressively generate text.
    When [SEG] is generated, capture hidden states from all layers at that step.
    Then decode masks from each layer.

    NOTE: We temporarily set model.training=True to work around the bug in
    LlavaLlamaForCausalLM.forward() which in eval mode replaces the full
    hidden_states tuple with only the last layer (llava_llama.py lines 124-127).
    All LISA dropout rates are 0, so train() has no side effects.
    """
    was_training = model.training
    model.train()  # workaround: force full hidden_states output

    with torch.no_grad():
        image_embeddings = model.get_visual_embs(image_sam)

        outputs = model.generate(
            images=image_clip,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )

    if not was_training:
        model.eval()  # restore eval mode

    output_ids = outputs.sequences
    generated_ids = output_ids[0][input_ids.shape[1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False)

    print(f"Generated text: {generated_text}")

    # Find which generation step produced [SEG]
    seg_step = None
    for step_idx, token_id in enumerate(generated_ids):
        if token_id.item() == seg_token_idx:
            seg_step = step_idx
            break

    if seg_step is None:
        print("[WARNING] [SEG] token was not generated. Try a different prompt.")
        return None, 0

    print(f"[SEG] generated at step {seg_step}")

    # hidden_states is a tuple of length num_generated_tokens
    # Each element is a tuple of (layer_0, layer_1, ..., layer_N) hidden states at that step
    seg_hidden_states = outputs.hidden_states[seg_step]  # tuple of layers at SEG step
    num_layers = len(seg_hidden_states)

    results = {}
    sampled_layers = list(range(0, num_layers, step))
    if (num_layers - 1) not in sampled_layers:
        sampled_layers.append(num_layers - 1)
    sampled_layers = sorted(set(sampled_layers))

    print(f"Total layers: {num_layers}, sampling: {sampled_layers}")

    for layer_idx in sampled_layers:
        layer_hidden = seg_hidden_states[layer_idx]  # [batch=1, 1, hidden_size]
        projected = model.model.text_hidden_fcs[0](layer_hidden)  # [1, 1, 256]
        seg_emb = projected[0, 0]  # [256]

        pred_mask, iou_pred = decode_mask_from_seg_embedding(
            model, seg_emb, image_embeddings[0].unsqueeze(0),
            resize_size, original_size,
        )

        results[layer_idx] = {
            "mask": pred_mask.detach().cpu().numpy()[0],
            "iou": iou_pred.detach().cpu().numpy()[0, 0],
            "seg_emb_norm": seg_emb.norm().item(),
        }

    return results, num_layers


def save_visualizations(results, image_np, output_dir, step):
    """Save per-layer mask images, overlay images, and comparison grids."""
    os.makedirs(output_dir, exist_ok=True)

    layers = sorted(results.keys())
    if not layers:
        return

    for layer_idx in layers:
        mask = results[layer_idx]["mask"]
        iou = results[layer_idx]["iou"]
        mask_binary = (mask > 0).astype(np.uint8)

        # Save binary mask
        mask_path = os.path.join(output_dir, f"layer_{layer_idx:02d}_mask.png")
        cv2.imwrite(mask_path, mask_binary * 255)

        # Save overlay
        overlay = image_np.copy()
        overlay[mask_binary > 0] = (
            image_np * 0.5
            + mask_binary[:, :, None].astype(np.uint8) * np.array([255, 0, 0]) * 0.5
        )[mask_binary > 0]
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        overlay_path = os.path.join(output_dir, f"layer_{layer_idx:02d}_overlay.png")
        cv2.imwrite(overlay_path, overlay_bgr)

    # Create comparison grid
    n_cols = min(8, len(layers))
    n_rows = (len(layers) + n_cols - 1) // n_cols

    h, w = image_np.shape[:2]
    thumb_h, thumb_w = 200, int(200 * w / h)

    grid = np.zeros((n_rows * (thumb_h + 30), n_cols * (thumb_w + 10), 3), dtype=np.uint8)

    for i, layer_idx in enumerate(layers):
        r, c = i // n_cols, i % n_cols
        y0 = r * (thumb_h + 30)
        x0 = c * (thumb_w + 10)

        mask = results[layer_idx]["mask"]
        mask_binary = (mask > 0).astype(np.uint8)

        thumb = cv2.resize(image_np, (thumb_w, thumb_h))
        thumb[mask_binary > 0] = (
            thumb * 0.5
            + mask_binary[:, :, None].astype(np.uint8) * np.array([255, 0, 0]) * 0.5
        )[mask_binary > 0]

        grid[y0:y0 + thumb_h, x0:x0 + thumb_w] = thumb

        # Layer label
        iou = results[layer_idx]["iou"]
        label = f"L{layer_idx} IoU:{iou:.3f}"
        cv2.putText(grid, label, (x0, y0 + thumb_h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    grid_path = os.path.join(output_dir, "all_layers_grid.png")
    cv2.imwrite(grid_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"Grid saved to {grid_path}")

    # Save IoU plot data as CSV for easy plotting
    csv_path = os.path.join(output_dir, "iou_by_layer.csv")
    with open(csv_path, "w") as f:
        f.write("layer,iou,seg_emb_norm\n")
        for layer_idx in layers:
            f.write(f"{layer_idx},{results[layer_idx]['iou']:.6f},{results[layer_idx]['seg_emb_norm']:.6f}\n")
    print(f"IoU data saved to {csv_path}")

    # Print summary
    print("\n" + "=" * 60)
    print(f"{'Layer':<8} {'IoU':<10} {'|SEG|_2':<12}")
    print("-" * 60)
    for layer_idx in layers:
        d = results[layer_idx]
        print(f"{layer_idx:<8} {d['iou']:<10.4f} {d['seg_emb_norm']:<12.4f}")
    print("=" * 60)


def save_npz(results, output_dir, num_layers, step):
    """Save all results as a compressed numpy file for further analysis."""
    layers = sorted(results.keys())
    all_masks = np.stack([results[l]["mask"] for l in layers])  # [n_layers, H, W]
    all_ious = np.array([results[l]["iou"] for l in layers])
    all_norms = np.array([results[l]["seg_emb_norm"] for l in layers])

    npz_path = os.path.join(output_dir, "results.npz")
    np.savez_compressed(npz_path,
                        masks=all_masks,
                        ious=all_ious,
                        seg_emb_norms=all_norms,
                        layers=np.array(layers),
                        num_total_layers=num_layers,
                        step=step)
    print(f"NPZ data saved to {npz_path}")


def main():
    args = parse_args()

    if not os.path.exists(args.image):
        print(f"Error: image not found: {args.image}")
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)

    # 1. Load model
    print("Loading model...")
    model, tokenizer, clip_image_processor, transform = load_model(args)
    print("Model loaded.")

    # 2. Load and preprocess image
    print(f"Loading image: {args.image}")
    image_np, original_size, resize_size, image_clip, image_sam = \
        load_and_preprocess_image(args, image, clip_image_processor, transform)
    print(f"Image shape: {image_np.shape}, resize: {resize_size}, original: {original_size}")

    # 3. Build conversation and tokenize
    full_prompt = build_conversation_prompt(args)
    print(f"\nConversation prompt:\n{full_prompt}\n")

    input_ids = tokenizer_image_token(full_prompt, tokenizer, return_tensors="pt")
    input_ids = input_ids.unsqueeze(0).cuda()
    attention_mask = torch.ones_like(input_ids).cuda()

    # 4. Probe layers
    if args.mode == "forward":
        print("\n=== Forward Mode: probing SEG hidden states from all layers ===")
        results, num_layers = probe_forward_mode(
            model, input_ids, attention_mask, image_clip, image_sam,
            resize_size, original_size, args.seg_token_idx, args.step,
        )
    else:
        print("\n=== Generate Mode: autoregressive decode, probing at [SEG] step ===")
        # For generate mode, use only the USER part as input (assistant part is generated)
        conv = conversation_lib.conv_templates[args.conv_type].copy()
        conv.messages = []
        prompt = DEFAULT_IMAGE_TOKEN + "\n" + args.prompt
        if args.use_mm_start_end:
            replace_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
            prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token)
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], "")
        gen_prompt = conv.get_prompt()

        gen_input_ids = tokenizer_image_token(gen_prompt, tokenizer, return_tensors="pt")
        gen_input_ids = gen_input_ids.unsqueeze(0).cuda()

        results, num_layers = probe_generate_mode(
            model, tokenizer, gen_input_ids, image_clip, image_sam,
            resize_size, original_size, args.seg_token_idx, args.step, args.max_new_tokens,
        )

    if results is None or len(results) == 0:
        print("No results produced. Check input and try again.")
        sys.exit(1)

    # 5. Save visualizations
    print("\nSaving visualizations...")
    save_visualizations(results, image_np, args.output, args.step)

    if args.save_npz:
        save_npz(results, args.output, num_layers, args.step)

    print(f"\nAll outputs saved to: {args.output}")


if __name__ == "__main__":
    main()
