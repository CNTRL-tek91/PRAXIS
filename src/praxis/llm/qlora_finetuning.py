"""
PRAXIS — QLoRA Fine-Tuning for Clinical Summarization
=======================================================
Fine-tunes BioMistral-7B (or any Mistral-based model) using QLoRA
for clinical note summarization on the RTX 3070 (8GB VRAM).

Requires: transformers, peft, bitsandbytes, trl
"""

import logging
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)


class QLoRAConfig:
    """Configuration for QLoRA fine-tuning."""

    def __init__(
        self,
        model_name: str = "BioMistral/BioMistral-7B",
        output_dir: str = "checkpoints/biomistral-clinical",
        # LoRA parameters
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: Optional[list[str]] = None,
        # Quantization
        load_in_4bit: bool = True,
        bnb_4bit_quant_type: str = "nf4",
        bnb_4bit_compute_dtype: str = "bfloat16",
        # Training
        num_epochs: int = 3,
        batch_size: int = 2,
        gradient_accumulation_steps: int = 8,
        learning_rate: float = 2e-4,
        max_seq_length: int = 1024,
        warmup_ratio: float = 0.03,
        weight_decay: float = 0.01,
        # Hardware
        max_memory_mb: int = 7500,  # RTX 3070 safe limit
    ):
        self.model_name = model_name
        self.output_dir = output_dir
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules or [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
        self.load_in_4bit = load_in_4bit
        self.bnb_4bit_quant_type = bnb_4bit_quant_type
        self.bnb_4bit_compute_dtype = bnb_4bit_compute_dtype
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.learning_rate = learning_rate
        self.max_seq_length = max_seq_length
        self.warmup_ratio = warmup_ratio
        self.weight_decay = weight_decay
        self.max_memory_mb = max_memory_mb


# ── Prompt Templates ────────────────────────────────────────────────

SUMMARIZATION_TEMPLATE = """<s>[INST] You are a clinical AI assistant. Summarize the following clinical note into a concise discharge summary with key findings, diagnoses, treatments, and follow-up plan.

### Clinical Note:
{note_text}

### Summary: [/INST]
{summary}</s>"""

INFERENCE_TEMPLATE = """<s>[INST] You are a clinical AI assistant. Summarize the following clinical note into a concise discharge summary with key findings, diagnoses, treatments, and follow-up plan.

### Clinical Note:
{note_text}

### Summary: [/INST]"""


# ── Dataset Builder ─────────────────────────────────────────────────

def build_training_data(
    notes_df,
    text_col: str = "note_text",
    max_samples: int = 5000,
) -> list[dict]:
    """
    Build instruction-tuning pairs from clinical notes.
    Uses admission/progress notes as input and discharge notes as target summaries.
    """
    import pandas as pd

    # Group by admission
    grouped = notes_df.groupby("admission_id")
    samples = []

    for adm_id, grp in grouped:
        # Find discharge note (target summary)
        discharge = grp[grp["note_type"] == "discharge"]
        if discharge.empty:
            continue

        # Combine admission + progress notes as input
        input_notes = grp[grp["note_type"].isin(["admission", "progress"])]
        if input_notes.empty:
            continue

        note_text = "\n\n---\n\n".join(input_notes[text_col].tolist())
        summary = discharge[text_col].iloc[0]

        # Truncate if needed
        if len(note_text) > 3000:
            note_text = note_text[:3000] + "..."

        samples.append({
            "admission_id": adm_id,
            "text": SUMMARIZATION_TEMPLATE.format(
                note_text=note_text, summary=summary
            ),
            "note_text": note_text,
            "summary": summary,
        })

        if len(samples) >= max_samples:
            break

    logger.info("Built %d training samples from clinical notes", len(samples))
    return samples


# ── Fine-Tuning Pipeline ───────────────────────────────────────────

class QLoRATrainer:
    """QLoRA fine-tuning pipeline for clinical LLMs."""

    def __init__(self, config: Optional[QLoRAConfig] = None):
        self.config = config or QLoRAConfig()
        self.model = None
        self.tokenizer = None
        self.peft_model = None

    def setup(self):
        """Load model with 4-bit quantization and attach LoRA adapters."""
        try:
            from transformers import (
                AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
            )
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        except ImportError as e:
            logger.error("Missing dependency: %s", e)
            logger.error("Install: pip install transformers peft bitsandbytes")
            raise

        cfg = self.config

        # Quantization config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=cfg.load_in_4bit,
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
            bnb_4bit_use_double_quant=True,
        )

        # Load base model
        logger.info("Loading %s with 4-bit quantization...", cfg.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            max_memory={0: f"{cfg.max_memory_mb}MB"},
        )
        self.model = prepare_model_for_kbit_training(self.model)

        # LoRA config
        lora_config = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            target_modules=cfg.target_modules,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )

        self.peft_model = get_peft_model(self.model, lora_config)
        trainable = sum(p.numel() for p in self.peft_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.peft_model.parameters())
        logger.info(
            "LoRA: %d trainable / %d total (%.2f%%)",
            trainable, total, 100 * trainable / total,
        )

    def train(self, train_data: list[dict], eval_data: Optional[list[dict]] = None):
        """Fine-tune using TRL's SFTTrainer."""
        try:
            from transformers import TrainingArguments
            from trl import SFTTrainer
            from datasets import Dataset
        except ImportError as e:
            logger.error("Missing dependency: %s", e)
            raise

        cfg = self.config

        # Convert to HuggingFace Dataset
        train_dataset = Dataset.from_list([{"text": s["text"]} for s in train_data])
        eval_dataset = None
        if eval_data:
            eval_dataset = Dataset.from_list([{"text": s["text"]} for s in eval_data])

        # Training arguments (optimized for 8GB VRAM)
        training_args = TrainingArguments(
            output_dir=cfg.output_dir,
            num_train_epochs=cfg.num_epochs,
            per_device_train_batch_size=cfg.batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            learning_rate=cfg.learning_rate,
            warmup_ratio=cfg.warmup_ratio,
            weight_decay=cfg.weight_decay,
            fp16=True,
            logging_steps=10,
            save_strategy="epoch",
            eval_strategy="epoch" if eval_dataset else "no",
            save_total_limit=2,
            report_to="wandb" if _wandb_available() else "none",
            gradient_checkpointing=True,
            optim="paged_adamw_8bit",
        )

        trainer = SFTTrainer(
            model=self.peft_model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            max_seq_length=cfg.max_seq_length,
            dataset_text_field="text",
        )

        logger.info("Starting QLoRA fine-tuning...")
        trainer.train()

        # Save LoRA adapter
        adapter_path = Path(cfg.output_dir) / "final_adapter"
        self.peft_model.save_pretrained(str(adapter_path))
        self.tokenizer.save_pretrained(str(adapter_path))
        logger.info("Saved adapter → %s", adapter_path)

        return trainer

    def generate(self, note_text: str, max_new_tokens: int = 256) -> str:
        """Generate a summary for a clinical note."""
        if self.peft_model is None:
            raise RuntimeError("Call setup() and train() first")

        prompt = INFERENCE_TEMPLATE.format(note_text=note_text)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.peft_model.device)

        with torch.no_grad():
            outputs = self.peft_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
                repetition_penalty=1.1,
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract text after the prompt
        if "### Summary:" in response:
            response = response.split("### Summary:")[-1].strip()
        return response


def _wandb_available() -> bool:
    try:
        import wandb
        return True
    except ImportError:
        return False
