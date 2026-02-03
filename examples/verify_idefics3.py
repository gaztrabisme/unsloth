#!/usr/bin/env python3
"""
Idefics3 Unsloth Support Verification Script

This script verifies all MVP success criteria for Idefics3 support.

Usage:
    python verify_idefics3.py [--model MODEL_NAME] [--skip-training]

Requirements:
    - CUDA GPU with at least 8GB VRAM
    - unsloth, unsloth_zoo, transformers>=4.46.0, trl, peft, bitsandbytes
"""

import argparse
import sys
import torch


def check_cuda():
    """Check CUDA availability."""
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. This script requires a GPU.")
        sys.exit(1)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()


def test_sc_1_1_model_loading(model_name: str):
    """SC-1.1: Model Loading"""
    print("=" * 60)
    print("SC-1.1: Model Loading")
    print("=" * 60)

    from unsloth import FastVisionModel

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name,
        load_in_4bit=True,
    )

    assert model is not None, "Model should not be None"
    assert tokenizer is not None, "Tokenizer should not be None"

    print(f"Model type: {model.config.model_type}")
    print("SC-1.1 PASSED: Model loaded successfully")
    print()
    return model, tokenizer


def test_sc_1_2_lora_application(model, tokenizer):
    """SC-1.2: LoRA Application"""
    print("=" * 60)
    print("SC-1.2: LoRA Application")
    print("=" * 60)

    from unsloth import FastVisionModel

    model = FastVisionModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        finetune_vision_layers=False,
        finetune_language_layers=True,
    )

    trainable, total = model.get_nb_trainable_parameters()
    assert trainable > 0, "Should have trainable parameters"
    assert trainable < total, "Trainable should be less than total"

    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    print("SC-1.2 PASSED: LoRA adapters applied")
    print()
    return model


def test_sc_1_3_forward_pass(model, tokenizer):
    """SC-1.3: Forward Pass"""
    print("=" * 60)
    print("SC-1.3: Forward Pass")
    print("=" * 60)

    from PIL import Image

    # Create dummy image
    image = Image.new("RGB", (512, 512), color="white")

    # Prepare inputs
    inputs = tokenizer(
        images=[image],
        text="Convert this page to docling.",
        return_tensors="pt",
    ).to(model.device)

    # Forward pass
    with torch.no_grad():
        outputs = model(**inputs)

    assert outputs.logits is not None, "Outputs should have logits"
    assert outputs.logits.shape[0] == 1, "Batch size should be 1"

    print(f"Output shape: {outputs.logits.shape}")
    print("SC-1.3 PASSED: Forward pass successful")
    print()
    return inputs


def test_sc_1_5_generation(model, tokenizer, inputs):
    """SC-1.5: Generation"""
    print("=" * 60)
    print("SC-1.5: Inference/Generation")
    print("=" * 60)

    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
    )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(f"Generated {len(generated_text)} characters")
    print(f"Output: {generated_text[:100]}..." if len(generated_text) > 100 else f"Output: {generated_text}")
    print("SC-1.5 PASSED: Generation successful")
    print()


def test_sc_2_2_quantization(model):
    """SC-2.2: 4-bit Quantization"""
    print("=" * 60)
    print("SC-2.2: 4-bit Quantization")
    print("=" * 60)

    from bitsandbytes.nn import Linear4bit

    has_4bit = any(isinstance(m, Linear4bit) for m in model.modules())
    assert has_4bit, "4-bit quantization not applied"

    num_4bit = sum(1 for m in model.modules() if isinstance(m, Linear4bit))

    print(f"4-bit layers: {num_4bit}")
    print("SC-2.2 PASSED: 4-bit quantization verified")
    print()


def test_sc_1_4_training_step(model, tokenizer):
    """SC-1.4: Training Step"""
    print("=" * 60)
    print("SC-1.4: Training Step")
    print("=" * 60)

    from trl import SFTConfig, SFTTrainer
    from datasets import Dataset
    from PIL import Image

    # Create dummy image
    image = Image.new("RGB", (512, 512), color="white")

    # Create minimal dataset
    def create_example(_):
        return {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Convert to docling."},
                    ]
                },
                {
                    "role": "assistant",
                    "content": "<section_header>Test</section_header>"
                }
            ],
            "images": [image],
        }

    dataset = Dataset.from_dict({"id": list(range(4))}).map(create_example)

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir="./test-output",
            max_steps=1,
            per_device_train_batch_size=1,
            logging_steps=1,
            gradient_accumulation_steps=1,
            warmup_steps=0,
            learning_rate=2e-4,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            report_to="none",
        ),
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    result = trainer.train()

    assert result.training_loss is not None, "Training loss should not be None"
    assert not torch.isnan(torch.tensor(result.training_loss)), "Loss should not be NaN"

    print(f"Training loss: {result.training_loss:.4f}")
    print("SC-1.4 PASSED: Training step successful")
    print()


def main():
    parser = argparse.ArgumentParser(description="Verify Idefics3 Unsloth support")
    parser.add_argument("--model", default="ibm-granite/granite-docling-258M",
                       help="Model name or path")
    parser.add_argument("--skip-training", action="store_true",
                       help="Skip training test (faster)")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("IDEFICS3 UNSLOTH SUPPORT VERIFICATION")
    print("=" * 60 + "\n")

    check_cuda()

    # Run tests
    model, tokenizer = test_sc_1_1_model_loading(args.model)
    model = test_sc_1_2_lora_application(model, tokenizer)
    inputs = test_sc_1_3_forward_pass(model, tokenizer)
    test_sc_1_5_generation(model, tokenizer, inputs)
    test_sc_2_2_quantization(model)

    if not args.skip_training:
        test_sc_1_4_training_step(model, tokenizer)
    else:
        print("Skipping SC-1.4 (training test)")
        print()

    # Summary
    print("=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)
    print(f"Model: {args.model}")
    print("-" * 60)
    print("SC-1.1 Model Loading:     PASSED")
    print("SC-1.2 LoRA Application:  PASSED")
    print("SC-1.3 Forward Pass:      PASSED")
    print("SC-1.5 Generation:        PASSED")
    print("SC-2.2 4-bit Quant:       PASSED")
    if not args.skip_training:
        print("SC-1.4 Training Step:     PASSED")
    else:
        print("SC-1.4 Training Step:     SKIPPED")
    print("-" * 60)
    print("MVP VERIFICATION: SUCCESS")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
