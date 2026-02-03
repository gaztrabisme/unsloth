# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Idefics3 Support for Unsloth

This module provides optimized fine-tuning support for Idefics3-based vision-language models,
including IBM Granite Docling VLM.

Supported Models:
    - ibm-granite/granite-docling-258M (Document understanding)
    - HuggingFaceM4/Idefics3-8B-Llama3 (General VLM)

Architecture:
    Idefics3ForConditionalGeneration consists of:
    - Vision encoder: SigLIP2 or similar vision transformer
    - Connector: Pixel shuffle projection layer
    - Language model: Llama-based decoder (reuses Llama optimizations)

Usage:
    from unsloth import FastVisionModel

    model, tokenizer = FastVisionModel.from_pretrained(
        "ibm-granite/granite-docling-258M",
        load_in_4bit=True,
    )

    model = FastVisionModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        finetune_vision_layers=False,  # Keep vision frozen
        finetune_language_layers=True,
    )

Note:
    Idefics3 models are automatically detected and loaded through the generic
    FastVisionModel path. The language model (text_model) uses Llama-compatible
    attention, so all Llama optimizations are automatically applied.
"""

from .vision import FastBaseModel
from typing import Optional, Tuple, List, Union
import torch

__all__ = [
    "FastIdefics3Model",
]

# Minimum transformers version for Idefics3 support
MIN_TRANSFORMERS_VERSION = "4.46.0"

# Supported Idefics3 model architectures
IDEFICS3_ARCHITECTURES = [
    "Idefics3ForConditionalGeneration",
]

# Default LoRA target modules for Idefics3 language model
# These are the standard Llama-style attention and MLP modules
IDEFICS3_LANGUAGE_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# Vision encoder target modules (optional fine-tuning)
IDEFICS3_VISION_TARGET_MODULES = [
    "vision_model.encoder.layers.*.self_attn.q_proj",
    "vision_model.encoder.layers.*.self_attn.k_proj",
    "vision_model.encoder.layers.*.self_attn.v_proj",
    "vision_model.encoder.layers.*.self_attn.out_proj",
    "vision_model.encoder.layers.*.mlp.fc1",
    "vision_model.encoder.layers.*.mlp.fc2",
]


class FastIdefics3Model(FastBaseModel):
    """
    Fast Idefics3 model wrapper for optimized fine-tuning.

    This class provides the same interface as FastVisionModel but is specialized
    for Idefics3-based models. Since Idefics3's language model uses Llama-compatible
    attention, the Llama optimizations are automatically applied.

    Attributes:
        from_pretrained: Load a pretrained Idefics3 model
        get_peft_model: Apply LoRA adapters for fine-tuning

    Example:
        >>> model, tokenizer = FastIdefics3Model.from_pretrained(
        ...     "ibm-granite/granite-docling-258M",
        ...     load_in_4bit=True,
        ... )
        >>> model = FastIdefics3Model.get_peft_model(model, r=16)
    """

    @staticmethod
    def from_pretrained(
        model_name: str = "ibm-granite/granite-docling-258M",
        max_seq_length: int = 2048,
        dtype: Optional[torch.dtype] = None,
        load_in_4bit: bool = True,
        load_in_8bit: bool = False,
        load_in_16bit: bool = False,
        full_finetuning: bool = False,
        token: Optional[str] = None,
        device_map: str = "sequential",
        trust_remote_code: bool = False,
        use_gradient_checkpointing: Union[bool, str] = "unsloth",
        fast_inference: bool = False,
        gpu_memory_utilization: float = 0.5,
        **kwargs,
    ):
        """
        Load a pretrained Idefics3 model with Unsloth optimizations.

        Args:
            model_name: HuggingFace model ID or local path
            max_seq_length: Maximum sequence length for training
            dtype: Model dtype (auto-detected if None)
            load_in_4bit: Enable 4-bit quantization (QLoRA)
            load_in_8bit: Enable 8-bit quantization
            load_in_16bit: Disable quantization (16-bit LoRA)
            full_finetuning: Full fine-tuning without LoRA
            token: HuggingFace authentication token
            device_map: Device placement strategy
            trust_remote_code: Allow custom code execution
            use_gradient_checkpointing: Gradient checkpointing mode
            fast_inference: Enable vLLM for fast inference
            gpu_memory_utilization: vLLM memory fraction
            **kwargs: Additional arguments passed to model loading

        Returns:
            Tuple[model, tokenizer]: The loaded model and processor/tokenizer

        Raises:
            RuntimeError: If model architecture is not supported
            ImportError: If transformers version doesn't support Idefics3
        """
        # Delegate to FastBaseModel which handles all VLM loading
        # The model will be automatically detected as Idefics3 from config
        from .loader import FastVisionModel
        return FastVisionModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            dtype=dtype,
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
            load_in_16bit=load_in_16bit,
            full_finetuning=full_finetuning,
            token=token,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            use_gradient_checkpointing=use_gradient_checkpointing,
            fast_inference=fast_inference,
            gpu_memory_utilization=gpu_memory_utilization,
            **kwargs,
        )

    @staticmethod
    def get_peft_model(
        model,
        r: int = 16,
        target_modules: Optional[Union[str, List[str]]] = None,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        bias: str = "none",
        finetune_vision_layers: bool = False,
        finetune_language_layers: bool = True,
        finetune_attention_modules: bool = True,
        finetune_mlp_modules: bool = True,
        use_gradient_checkpointing: Union[bool, str] = "unsloth",
        random_state: int = 3407,
        use_rslora: bool = False,
        modules_to_save: Optional[List[str]] = None,
        **kwargs,
    ):
        """
        Apply LoRA adapters to an Idefics3 model.

        Args:
            model: The model from from_pretrained
            r: LoRA rank (higher = more capacity, more memory)
            target_modules: Modules to apply LoRA to (default: all linear)
            lora_alpha: LoRA alpha scaling factor
            lora_dropout: Dropout probability for LoRA
            bias: Bias training mode ("none", "all", "lora_only")
            finetune_vision_layers: Whether to fine-tune vision encoder
            finetune_language_layers: Whether to fine-tune language model
            finetune_attention_modules: Whether to fine-tune attention
            finetune_mlp_modules: Whether to fine-tune MLPs
            use_gradient_checkpointing: Gradient checkpointing mode
            random_state: Random seed for reproducibility
            use_rslora: Use rank-stabilized LoRA
            modules_to_save: Additional modules to train fully
            **kwargs: Additional arguments for LoraConfig

        Returns:
            PeftModel: Model with LoRA adapters applied

        Note:
            For document understanding tasks with Granite Docling, keeping
            finetune_vision_layers=False is recommended as the vision encoder
            is already well-trained for document images.
        """
        return FastBaseModel.get_peft_model(
            model,
            r=r,
            target_modules=target_modules,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias=bias,
            finetune_vision_layers=finetune_vision_layers,
            finetune_language_layers=finetune_language_layers,
            finetune_attention_modules=finetune_attention_modules,
            finetune_mlp_modules=finetune_mlp_modules,
            use_gradient_checkpointing=use_gradient_checkpointing,
            random_state=random_state,
            use_rslora=use_rslora,
            modules_to_save=modules_to_save,
            **kwargs,
        )


def is_idefics3_model(model_config) -> bool:
    """
    Check if a model configuration is for an Idefics3 model.

    Args:
        model_config: HuggingFace model configuration

    Returns:
        bool: True if the model is Idefics3-based
    """
    model_type = getattr(model_config, "model_type", "")
    architectures = getattr(model_config, "architectures", [])

    if model_type == "idefics3":
        return True

    for arch in architectures:
        if arch in IDEFICS3_ARCHITECTURES:
            return True

    return False


def get_idefics3_target_modules(
    finetune_vision: bool = False,
    finetune_language: bool = True,
) -> List[str]:
    """
    Get the recommended LoRA target modules for Idefics3.

    Args:
        finetune_vision: Include vision encoder modules
        finetune_language: Include language model modules

    Returns:
        List of module name patterns for LoRA
    """
    modules = []

    if finetune_language:
        modules.extend(IDEFICS3_LANGUAGE_TARGET_MODULES)

    if finetune_vision:
        modules.extend(IDEFICS3_VISION_TARGET_MODULES)

    return modules


# =============================================================================
# Phase 2: Vision Encoder Optimization (Future Work)
# =============================================================================
#
# The current implementation uses the generic VLM path which applies
# torch.compile optimizations through unsloth_compile_transformers.
# The language model (text_model) benefits from Llama attention optimizations.
#
# For additional performance, custom vision encoder patches could be added:
#
# 1. Idefics3VisionAttention fast forward:
#    - Similar to GraniteAttention_fast_forward in granite.py
#    - Uses standard multi-head attention (not GQA)
#    - Could use xformers memory-efficient attention
#
# 2. Optimized position embedding:
#    - Idefics3 vision uses learned position embeddings (not RoPE)
#    - Could be precomputed and cached
#
# 3. Connector optimization:
#    - Pixel shuffle projection is compute-bound
#    - Could benefit from custom CUDA kernels
#
# To implement these optimizations:
#
# ```python
# def Idefics3VisionAttention_fast_forward(
#     self,
#     hidden_states: torch.Tensor,
#     attention_mask: Optional[torch.Tensor] = None,
#     **kwargs,
# ):
#     # Multi-head attention without GQA
#     bsz, seq_len, _ = hidden_states.size()
#     n_heads = self.num_heads
#     head_dim = self.head_dim
#
#     Q = self.q_proj(hidden_states).view(bsz, seq_len, n_heads, head_dim)
#     K = self.k_proj(hidden_states).view(bsz, seq_len, n_heads, head_dim)
#     V = self.v_proj(hidden_states).view(bsz, seq_len, n_heads, head_dim)
#
#     # Use xformers or flash attention
#     attn_output = xformers_attention(Q, K, V, attn_mask=attention_mask)
#
#     return self.out_proj(attn_output.reshape(bsz, seq_len, -1))
# ```
#
# These optimizations would require:
# - Integration with unsloth_zoo compiler
# - Benchmarking to verify actual speedup
# - Testing across different Idefics3 variants
# =============================================================================


def get_model_info(model) -> dict:
    """
    Get detailed information about an Idefics3 model.

    Args:
        model: The loaded Idefics3 model

    Returns:
        dict: Model information including architecture details
    """
    config = model.config
    info = {
        "model_type": getattr(config, "model_type", "unknown"),
        "architectures": getattr(config, "architectures", []),
    }

    # Vision config
    if hasattr(config, "vision_config"):
        vc = config.vision_config
        info["vision"] = {
            "hidden_size": getattr(vc, "hidden_size", None),
            "num_attention_heads": getattr(vc, "num_attention_heads", None),
            "num_hidden_layers": getattr(vc, "num_hidden_layers", None),
            "patch_size": getattr(vc, "patch_size", None),
            "image_size": getattr(vc, "image_size", None),
        }

    # Text config
    if hasattr(config, "text_config"):
        tc = config.text_config
        info["text"] = {
            "hidden_size": getattr(tc, "hidden_size", None),
            "num_attention_heads": getattr(tc, "num_attention_heads", None),
            "num_key_value_heads": getattr(tc, "num_key_value_heads", None),
            "num_hidden_layers": getattr(tc, "num_hidden_layers", None),
            "vocab_size": getattr(tc, "vocab_size", None),
        }

    # Parameter counts
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info["parameters"] = {
        "total": total_params,
        "trainable": trainable_params,
        "frozen": total_params - trainable_params,
    }

    return info


def print_model_info(model):
    """
    Print formatted information about an Idefics3 model.

    Args:
        model: The loaded Idefics3 model
    """
    info = get_model_info(model)

    print("=" * 60)
    print("IDEFICS3 MODEL INFORMATION")
    print("=" * 60)
    print(f"Model type: {info['model_type']}")
    print(f"Architecture: {', '.join(info['architectures'])}")

    if "vision" in info:
        print("\nVision Encoder:")
        for k, v in info["vision"].items():
            if v is not None:
                print(f"  {k}: {v}")

    if "text" in info:
        print("\nLanguage Model:")
        for k, v in info["text"].items():
            if v is not None:
                print(f"  {k}: {v}")

    print("\nParameters:")
    print(f"  Total: {info['parameters']['total']:,}")
    print(f"  Trainable: {info['parameters']['trainable']:,}")
    print(f"  Frozen: {info['parameters']['frozen']:,}")
    print("=" * 60)
