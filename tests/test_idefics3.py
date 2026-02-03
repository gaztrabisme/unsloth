"""
Test suite for Idefics3 support in Unsloth.

These tests verify the success criteria defined in:
    docs/contracts/success-criteria.md

Success Criteria Covered:
    SC-1.1: Model Loading
    SC-1.2: LoRA Application
    SC-1.3: Forward Pass
    SC-1.4: Training Step
    SC-1.5: Inference/Generation
    SC-2.2: 4-bit Quantization

Requirements:
    - transformers >= 4.46.0
    - GPU with at least 8GB VRAM (for 4-bit)
    - Test image or synthetic image

Usage:
    pytest tests/test_idefics3.py -v
    pytest tests/test_idefics3.py -v -k "test_sc_1_1"  # Run specific test
"""

import pytest
import torch
import os
import sys

# Skip all tests if CUDA is not available
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)


# Test fixtures
@pytest.fixture(scope="module")
def model_name():
    """Default Idefics3 model for testing."""
    return "ibm-granite/granite-docling-258M"


@pytest.fixture(scope="module")
def dummy_image():
    """Create a dummy image for testing."""
    from PIL import Image
    return Image.new("RGB", (512, 512), color="white")


@pytest.fixture(scope="module")
def loaded_model(model_name):
    """Load model once for all tests in module."""
    from unsloth import FastVisionModel

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name,
        max_seq_length=2048,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    return model, tokenizer


class TestSC1_ModelLoading:
    """SC-1.1: Model Loading Tests"""

    def test_sc_1_1_basic_loading(self, model_name):
        """SC-1.1: FastVisionModel can load Granite Docling VLM without errors."""
        from unsloth import FastVisionModel

        model, tokenizer = FastVisionModel.from_pretrained(
            model_name,
            load_in_4bit=True,
        )

        assert model is not None, "Model should not be None"
        assert tokenizer is not None, "Tokenizer should not be None"
        print("SC-1.1 PASSED: Model loaded successfully")

    def test_sc_1_1_model_architecture(self, loaded_model):
        """Verify model has correct Idefics3 architecture."""
        model, _ = loaded_model

        # Check model type
        config = model.config
        assert hasattr(config, "model_type"), "Config should have model_type"
        assert config.model_type == "idefics3", f"Expected idefics3, got {config.model_type}"

        # Check for vision config
        assert hasattr(config, "vision_config"), "Config should have vision_config"
        assert hasattr(config, "text_config"), "Config should have text_config"

    def test_sc_1_1_fast_idefics3_model(self, model_name):
        """Test loading via FastIdefics3Model directly."""
        from unsloth.models.idefics import FastIdefics3Model

        model, tokenizer = FastIdefics3Model.from_pretrained(
            model_name,
            load_in_4bit=True,
        )

        assert model is not None
        assert tokenizer is not None


class TestSC1_2_LoRAApplication:
    """SC-1.2: LoRA Application Tests"""

    def test_sc_1_2_lora_application(self, model_name):
        """SC-1.2: LoRA adapters can be applied to language model layers."""
        from unsloth import FastVisionModel

        model, tokenizer = FastVisionModel.from_pretrained(
            model_name,
            load_in_4bit=True,
        )

        model = FastVisionModel.get_peft_model(
            model,
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
        )

        # Check trainable parameters
        trainable, total = model.get_nb_trainable_parameters()
        assert trainable > 0, "Should have trainable parameters"
        assert trainable < total, "Trainable should be less than total"
        print(f"SC-1.2 PASSED: {trainable:,} trainable / {total:,} total parameters")

    def test_sc_1_2_vision_layer_lora(self, model_name):
        """Test LoRA on vision layers (optional)."""
        from unsloth import FastVisionModel

        model, tokenizer = FastVisionModel.from_pretrained(
            model_name,
            load_in_4bit=True,
        )

        model = FastVisionModel.get_peft_model(
            model,
            r=16,
            finetune_vision_layers=True,
            finetune_language_layers=True,
        )

        # Check vision layers have LoRA
        vision_lora = any("vision" in n for n, p in model.named_parameters() if p.requires_grad)
        assert vision_lora, "Vision LoRA should be applied"
        print("SC-2.3 PASSED: Vision layer fine-tuning enabled")


class TestSC1_3_ForwardPass:
    """SC-1.3: Forward Pass Tests"""

    def test_sc_1_3_forward_pass(self, loaded_model, dummy_image):
        """SC-1.3: Model can perform forward pass with image + text inputs."""
        model, tokenizer = loaded_model

        # Apply LoRA for training
        from unsloth import FastVisionModel
        model = FastVisionModel.get_peft_model(
            model,
            r=16,
            finetune_vision_layers=False,
            finetune_language_layers=True,
        )

        # Prepare inputs
        inputs = tokenizer(
            images=[dummy_image],
            text="Convert this page to docling.",
            return_tensors="pt",
        ).to(model.device)

        # Forward pass
        with torch.no_grad():
            outputs = model(**inputs)

        assert outputs.logits is not None, "Outputs should have logits"
        assert outputs.logits.shape[0] == 1, "Batch size should be 1"
        print(f"SC-1.3 PASSED: Output shape {outputs.logits.shape}")

    def test_sc_1_3_batch_forward(self, model_name, dummy_image):
        """Test forward pass with batch size > 1."""
        from unsloth import FastVisionModel

        model, tokenizer = FastVisionModel.from_pretrained(
            model_name,
            load_in_4bit=True,
        )

        model = FastVisionModel.get_peft_model(model, r=8)

        # Batch of 2 images
        inputs = tokenizer(
            images=[dummy_image, dummy_image],
            text=["Query 1", "Query 2"],
            return_tensors="pt",
            padding=True,
        ).to(model.device)

        with torch.no_grad():
            outputs = model(**inputs)

        assert outputs.logits.shape[0] == 2, "Batch size should be 2"


class TestSC1_4_TrainingStep:
    """SC-1.4: Training Step Tests"""

    @pytest.mark.slow
    def test_sc_1_4_training_step(self, model_name, dummy_image):
        """SC-1.4: Model can complete one training step without errors."""
        from unsloth import FastVisionModel
        from trl import SFTConfig, SFTTrainer
        from datasets import Dataset

        # Load and prepare model
        model, tokenizer = FastVisionModel.from_pretrained(
            model_name,
            load_in_4bit=True,
        )

        model = FastVisionModel.get_peft_model(
            model,
            r=8,
            finetune_vision_layers=False,
        )

        # Create minimal dataset
        def format_example(example):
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
                "images": [dummy_image],
            }

        dataset = Dataset.from_dict({"id": [0]}).map(format_example)

        # Configure trainer
        trainer = SFTTrainer(
            model=model,
            args=SFTConfig(
                output_dir="./test-output",
                max_steps=1,
                per_device_train_batch_size=1,
                logging_steps=1,
                gradient_accumulation_steps=1,
                warmup_steps=0,
                report_to="none",
            ),
            train_dataset=dataset,
            processing_class=tokenizer,
        )

        # Train one step
        result = trainer.train()

        assert result.training_loss is not None, "Training loss should not be None"
        assert not torch.isnan(torch.tensor(result.training_loss)), "Loss should not be NaN"
        print(f"SC-1.4 PASSED: Training loss = {result.training_loss:.4f}")


class TestSC1_5_Generation:
    """SC-1.5: Inference/Generation Tests"""

    def test_sc_1_5_generation(self, model_name, dummy_image):
        """SC-1.5: Model can generate text output given image input."""
        from unsloth import FastVisionModel

        model, tokenizer = FastVisionModel.from_pretrained(
            model_name,
            load_in_4bit=True,
        )

        # Prepare inputs
        inputs = tokenizer(
            images=[dummy_image],
            text="Convert this page to docling.",
            return_tensors="pt",
        ).to(model.device)

        # Generate
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
        )

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        assert len(generated_text) > len("Convert this page to docling."), \
            "Generated text should be longer than input"
        print(f"SC-1.5 PASSED: Generated {len(generated_text)} characters")


class TestSC2_2_Quantization:
    """SC-2.2: 4-bit Quantization Tests"""

    def test_sc_2_2_4bit_quantization(self, model_name):
        """SC-2.2: 4-bit quantization works correctly."""
        from unsloth import FastVisionModel

        model, tokenizer = FastVisionModel.from_pretrained(
            model_name,
            load_in_4bit=True,
        )

        # Check quantization applied
        from bitsandbytes.nn import Linear4bit
        has_4bit = any(isinstance(m, Linear4bit) for m in model.modules())
        assert has_4bit, "4-bit quantization not applied"
        print("SC-2.2 PASSED: 4-bit quantization verified")

    def test_quantization_config(self, loaded_model):
        """Verify quantization config is correct."""
        model, _ = loaded_model

        config = model.config
        assert hasattr(config, "quantization_config") or \
               hasattr(model, "is_loaded_in_4bit") or \
               hasattr(model, "is_loaded_in_8bit"), \
               "Model should have quantization info"


class TestIdefics3Utilities:
    """Test utility functions from idefics module."""

    def test_is_idefics3_model(self, loaded_model):
        """Test is_idefics3_model utility."""
        from unsloth.models.idefics import is_idefics3_model

        model, _ = loaded_model
        assert is_idefics3_model(model.config), "Should detect Idefics3 model"

    def test_get_target_modules(self):
        """Test get_idefics3_target_modules utility."""
        from unsloth.models.idefics import get_idefics3_target_modules

        # Language only
        lang_modules = get_idefics3_target_modules(
            finetune_vision=False,
            finetune_language=True,
        )
        assert "q_proj" in lang_modules
        assert not any("vision" in m for m in lang_modules)

        # Vision + Language
        all_modules = get_idefics3_target_modules(
            finetune_vision=True,
            finetune_language=True,
        )
        assert "q_proj" in all_modules
        assert any("vision" in m for m in all_modules)


class TestIntegration:
    """Integration tests for complete workflows."""

    @pytest.mark.slow
    def test_full_training_workflow(self, model_name, dummy_image):
        """Test complete training workflow."""
        from unsloth import FastVisionModel

        # 1. Load model
        model, tokenizer = FastVisionModel.from_pretrained(
            model_name,
            load_in_4bit=True,
            max_seq_length=2048,
        )

        # 2. Apply LoRA
        model = FastVisionModel.get_peft_model(
            model,
            r=16,
            lora_alpha=32,
            finetune_vision_layers=False,
            finetune_language_layers=True,
        )

        # 3. Forward pass
        inputs = tokenizer(
            images=[dummy_image],
            text="Test input",
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            outputs = model(**inputs)

        assert outputs.logits is not None

        # 4. Generation
        gen_outputs = model.generate(**inputs, max_new_tokens=10)
        assert gen_outputs is not None

        print("Full workflow test PASSED")


# Run tests if executed directly
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
