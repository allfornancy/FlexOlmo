"""
OLMo Core checkpoint to HuggingFace format converter (compatible with older olmo_core)
"""

import json
import logging
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Optional

import torch
import torch.distributed.checkpoint.state_dict as dist_cp_sd
from cached_path import cached_path
from transformers import AutoTokenizer

from olmo_core.config import DType
from olmo_core.data.tokenizer import TokenizerConfig
from olmo_core.distributed.checkpoint import load_model_and_optim_state
from olmo_core.io import file_exists, join_path
from olmo_core.nn.hf.checkpoint import save_hf_model
from olmo_core.nn.transformer.config import TransformerConfig
from olmo_core.utils import prepare_cli_environment

log = logging.getLogger(__name__)


def convert_checkpoint_to_hf(
    original_checkpoint_path: str | Path,
    output_path: str | Path,
    transformer_config_dict: Dict[str, Any],
    tokenizer_config_dict: Dict[str, Any],
    *,
    dtype: Optional[DType] = None,
    tokenizer_id: str | None = None,
    max_sequence_length: int | None = None,
    device: torch.device | None = None,
) -> None:
    """
    Convert OLMo Core checkpoint to HuggingFace format.
    """
    if max_sequence_length is not None and max_sequence_length <= 0:
        raise ValueError(f"Invalid sequence length: {max_sequence_length}")

    # Remove deprecated config options
    for key in ["compile", "dp_config", "tp_config", "float8_config"]:
        if key in transformer_config_dict:
            del transformer_config_dict[key]

    model_config = TransformerConfig.from_dict(transformer_config_dict)
    
    # Build model
    model = model_config.build(init_device="meta")
    
    # Convert model to specified dtype if needed
    if dtype:
        log.info(f"Converting model to {dtype}")
        model = model.to(dtype.as_pt())
    
    model.to_empty(device=device or torch.device("cpu"))

    tokenizer_config = TokenizerConfig.from_dict(tokenizer_config_dict)
    vocab_size = tokenizer_config.vocab_size

    with TemporaryDirectory() as work_dir:
        # Load checkpoint
        model_and_optim_dir = join_path(original_checkpoint_path, "model_and_optim")
        log.info(f"Loading checkpoint from '{model_and_optim_dir}'")
        load_model_and_optim_state(
            model_and_optim_dir,
            model,
            work_dir=work_dir,
        )
        
        # Extract model state dict
        log.info(f"Extracting model state dict...")
        state_dict_options = dist_cp_sd.StateDictOptions(
            flatten_optimizer_state_dict=True, 
            cpu_offload=True
        )
        model_state_dict = dist_cp_sd.get_model_state_dict(model, options=state_dict_options)

        # Convert state dict to specified dtype if needed
        if dtype:
            log.info(f"Converting state dict to {dtype}")
            for key in model_state_dict:
                if isinstance(model_state_dict[key], torch.Tensor) and model_state_dict[key].dtype in [torch.float32, torch.float16, torch.bfloat16]:
                    model_state_dict[key] = model_state_dict[key].to(dtype.as_pt())

        # Save HF model (without dtype parameter)
        log.info(f"Saving HuggingFace model to '{output_path}'")
        save_hf_model(
            output_path,
            model_state_dict,
            model,
            vocab_size=vocab_size,
            work_dir=work_dir,
            save_overwrite=True,
        )
        log.info(f"✅ Successfully saved converted model to '{output_path}'")

    # Save tokenizer
    tokenizer_id = tokenizer_id or tokenizer_config.identifier
    if tokenizer_id is not None:
        log.info(f"Downloading and saving HuggingFace tokenizer: {tokenizer_id}")
        huggingface_tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
        
        # Update tokenizer config
        max_sequence_length = max_sequence_length or getattr(
            huggingface_tokenizer, "model_max_length", 2048
        )
        huggingface_tokenizer.model_max_length = max_sequence_length
        huggingface_tokenizer.pad_token_id = tokenizer_config.pad_token_id
        huggingface_tokenizer.bos_token_id = tokenizer_config.bos_token_id
        huggingface_tokenizer.eos_token_id = tokenizer_config.eos_token_id
        
        huggingface_tokenizer.save_pretrained(output_path)
        log.info(f"✅ Successfully saved tokenizer")
    else:
        log.warning("No tokenizer specified, skipping tokenizer save")

    log.info("✅ Conversion completed successfully!")


def load_config(checkpoint_input_dir: str) -> Optional[dict]:
    config_path = f"{checkpoint_input_dir}/config.json"
    if not file_exists(config_path):
        raise RuntimeError(f"Config file not found at {config_path}")

    with cached_path(config_path).open("r", encoding="utf-8") as f:
        config_dict = json.load(f)

    if "model" not in config_dict:
        raise RuntimeError(
            f"Config file at {checkpoint_input_dir} is not an OLMo core experiment config"
        )

    return config_dict


def parse_args():
    parser = ArgumentParser(description="Convert OLMo Core checkpoint to HuggingFace format")
    parser.add_argument(
        "-i",
        "--checkpoint-input-path",
        type=str,
        required=True,
        help="Directory containing the OLMo Core checkpoint",
    )
    parser.add_argument(
        "-o",
        "--huggingface-output-dir",
        type=Path,
        required=True,
        help="Output directory for HuggingFace model",
    )
    parser.add_argument(
        "-s",
        "--max-sequence-length",
        type=int,
        default=2048,
        help="Max sequence length (default: 2048)",
    )
    parser.add_argument(
        "-t",
        "--tokenizer",
        help="HuggingFace tokenizer identifier (e.g., allenai/OLMo-1B-hf)",
    )
    parser.add_argument(
        "--device",
        type=torch.device,
        default=torch.device("cpu"),
        help="Device for conversion (default: cpu)",
    )
    parser.add_argument(
        "--dtype",
        type=DType,
        default=DType.bfloat16,
        help="Output dtype (default: bfloat16)",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip validation (for compatibility)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    log.info(f"Loading config from {args.checkpoint_input_path}")
    experiment_config = load_config(args.checkpoint_input_path)
    
    if experiment_config is None:
        raise RuntimeError("Failed to load experiment config")

    transformer_config_dict = experiment_config["model"]
    tokenizer_config_dict = experiment_config.get("dataset", {}).get("tokenizer")

    if transformer_config_dict is None:
        raise RuntimeError("Model config not found in experiment config")
    if tokenizer_config_dict is None:
        raise RuntimeError("Tokenizer config not found in experiment config")

    convert_checkpoint_to_hf(
        original_checkpoint_path=args.checkpoint_input_path,
        output_path=args.huggingface_output_dir,
        transformer_config_dict=transformer_config_dict,
        tokenizer_config_dict=tokenizer_config_dict,
        dtype=args.dtype,
        max_sequence_length=args.max_sequence_length,
        tokenizer_id=args.tokenizer,
        device=args.device,
    )


if __name__ == "__main__":
    prepare_cli_environment()
    main()
