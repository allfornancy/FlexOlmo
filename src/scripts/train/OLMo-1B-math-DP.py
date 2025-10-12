import logging
import os
import sys
import json
import torch
from pathlib import Path

from olmo_core.data import NumpyDatasetConfig
from olmo_core.nn.transformer import TransformerConfig
from olmo_core.optim import AdamWConfig, CosWithWarmup
from olmo_core.train import (
    TrainerConfig,
    prepare_training_environment,
    teardown_training_environment,
)
from olmo_core.train.train_module import TransformerTrainModuleConfig
from olmo_core.distributed.utils import get_rank
from olmo_core.distributed.checkpoint import load_model_and_optim_state

from opacus import PrivacyEngine
from opacus.validators import ModuleValidator

from flexolmo.internal.common import (
    CommonComponents,
    build_experiment_config,
    get_root_dir,
    is_dry_run,
    print_model_params,
)

log = logging.getLogger(__name__)

SEQUENCE_LENGTH = 512
PRETRAINED_PATH = "/gscratch/zlab/swj0419/MinhengWang/olmo-1b-core"
CHECKPOINT_PATH = "/gscratch/zlab/swj0419/MinhengWang/olmo-1b-core/model_and_optim"

NOISE_MULTIPLIER = 1.0
MAX_GRAD_NORM = 1.0
TARGET_EPSILON = 10.0
TARGET_DELTA = 1e-5

def build_model_config(common: CommonComponents):
    config_path = Path(PRETRAINED_PATH) / "config.json"
    
    with open(config_path, 'r') as f:
        full_config = json.load(f)
    
    model_dict = full_config['model']
    model_dict.pop('_CLASS_', None)
    model_config = TransformerConfig.from_dict(model_dict)
    
    return model_config

def build_dataset_config(common: CommonComponents) -> NumpyDatasetConfig:
    from flexolmo.data.mixes import CustomDataMix
    dataset_config = common.dataset
    dataset_config.mix = CustomDataMix.mj_finemath4plus
    return dataset_config

def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    return common.trainer

def build_train_module_config(common: CommonComponents) -> TransformerTrainModuleConfig:
    train_module_config = common.train_module
    train_module_config.rank_microbatch_size = 4 * SEQUENCE_LENGTH
    train_module_config.scheduler = CosWithWarmup(warmup_steps=2000)
    
    assert isinstance(train_module_config.optim, AdamWConfig)
    train_module_config.optim.lr = 1e-4
    train_module_config.optim.weight_decay = 0.1
    train_module_config.optim.betas = (0.9, 0.95)
    
    return train_module_config

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(1)

    dry_run = is_dry_run(sys.argv)
    if dry_run:
        _, run_name, *overrides = sys.argv[1:]
    else:
        run_name, *overrides = sys.argv[1:]
        prepare_training_environment()

    try:
        config = build_experiment_config(
            run_name, overrides,
            root_dir=get_root_dir(),
            sequence_length=SEQUENCE_LENGTH,
            global_batch_size=256 * SEQUENCE_LENGTH,
            include_default_evals=False,
            freeze_embeddings=False,
            model_config_builder=build_model_config,
            dataset_config_builder=build_dataset_config,
            trainer_config_builder=build_trainer_config,
            train_module_config_builder=build_train_module_config,
        )
        
        if dry_run:
            sys.exit(0)
        
        from olmo_core.train.trainer import Trainer
        
        model = config.model.build(init_device="meta")
        model.to(torch.device("cuda"))
        
        try:
            load_model_and_optim_state(
                CHECKPOINT_PATH,
                model,
            )
        except Exception as e:
            pass
        
        model = ModuleValidator.fix(model)
        ModuleValidator.validate(model, strict=False)
        
        train_module = config.train_module.build(model, device=torch.device("cuda"))
        dataset = config.dataset.build()
        data_loader = config.data_loader.build(dataset, dp_process_group=train_module.dp_process_group)
        
        privacy_engine = PrivacyEngine()
        
        train_module.model, train_module.optim, data_loader = privacy_engine.make_private_with_epsilon(
            module=train_module.model,
            optimizer=train_module.optim,
            data_loader=data_loader,
            epochs=1,
            target_epsilon=TARGET_EPSILON,
            target_delta=TARGET_DELTA,
            max_grad_norm=MAX_GRAD_NORM,
        )
        
        trainer = config.trainer.build(train_module, data_loader)
        trainer.fit()
        
    finally:
        teardown_training_environment()