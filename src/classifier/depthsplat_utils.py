import os
import sys
from pathlib import Path
import warnings
import copy
from typing import Optional

# ── Path setup ─────────────────────────────────────────────────────────────────
# This file lives at  code/src/classifier/depthsplat_utils.py
# DepthSplat repo  is at  code/thirdparty/depthsplat/
# Adding it to sys.path makes `from src.xxx import yyy` resolve against
# thirdparty/depthsplat/src/, exactly as in the original main.py.
_DEPTHSPLAT_ROOT = Path(__file__).resolve().parent.parent.parent / "thirdparty" / "depthsplat"
sys.path.insert(0, str(_DEPTHSPLAT_ROOT))
# ───────────────────────────────────────────────────────────────────────────────

import hydra
import torch
import wandb
from colorama import Fore
from jaxtyping import install_import_hook
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers.wandb import WandbLogger
from pytorch_lightning.plugins.environments import LightningEnvironment


# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.LocalLogger import LocalLogger
    from src.misc.step_tracker import StepTracker
    from src.misc.wandb_tools import update_checkpoint_path
    from src.misc.resume_ckpt import find_latest_ckpt
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


# config_path is resolved at decoration time so an absolute Path string works.
@hydra.main(
    version_base=None,
    config_path=str(_DEPTHSPLAT_ROOT / "config"),
    config_name="main",
)
def train(cfg_dict: DictConfig):
    if cfg_dict["mode"] == "train" and cfg_dict["train"]["eval_model_every_n_val"] > 0:
        eval_cfg_dict = copy.deepcopy(cfg_dict)
        dataset_dir = str(cfg_dict["dataset"]["roots"]).lower()
        if "re10k" in dataset_dir:
            eval_path = "assets/evaluation_index_re10k.json"
        elif "dl3dv" in dataset_dir:
            if cfg_dict["dataset"]["view_sampler"]["num_context_views"] == 6:
                eval_path = "assets/dl3dv_start_0_distance_50_ctx_6v_tgt_8v.json"
            else:
                raise ValueError("unsupported number of views for dl3dv")
        else:
            raise Exception("Fail to load eval index path")
        eval_cfg_dict["dataset"]["view_sampler"] = {
            "name": "evaluation",
            "index_path": eval_path,
            "num_context_views": cfg_dict["dataset"]["view_sampler"]["num_context_views"],
        }
        eval_cfg = load_typed_root_config(eval_cfg_dict)
    else:
        eval_cfg = None

    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    # Set up the output directory.
    if cfg_dict.output_dir is None:
        output_dir = Path(
            hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"]
        )
    else:  # for resuming
        output_dir = Path(cfg_dict.output_dir)
        os.makedirs(output_dir, exist_ok=True)
    print(cyan(f"Saving outputs to {output_dir}."))

    # Set up logging with wandb.
    callbacks = []
    if cfg_dict.wandb.mode != "disabled" and cfg.mode == "train":
        wandb_extra_kwargs = {}
        if cfg_dict.wandb.id is not None:
            wandb_extra_kwargs.update({'id': cfg_dict.wandb.id,
                                       'resume': "must"})
        logger = WandbLogger(
            entity=cfg_dict.wandb.entity,
            project=cfg_dict.wandb.project,
            mode=cfg_dict.wandb.mode,
            name=os.path.basename(cfg_dict.output_dir),
            tags=cfg_dict.wandb.get("tags", None),
            log_model=False,
            save_dir=output_dir,
            config=OmegaConf.to_container(cfg_dict),
            **wandb_extra_kwargs,
        )
        callbacks.append(LearningRateMonitor("step", True))

        if wandb.run is not None:
            wandb.run.log_code("src")
    else:
        logger = LocalLogger()

    # Set up checkpointing.
    callbacks.append(
        ModelCheckpoint(
            output_dir / "checkpoints",
            every_n_train_steps=cfg.checkpointing.every_n_train_steps,
            save_top_k=cfg.checkpointing.save_top_k,
            monitor="info/global_step",
            mode="max",
        )
    )
    for cb in callbacks:
        cb.CHECKPOINT_EQUALS_CHAR = '_'

    # Prepare the checkpoint for loading.
    if cfg.checkpointing.resume:
        if not os.path.exists(output_dir / 'checkpoints'):
            checkpoint_path = None
        else:
            checkpoint_path = find_latest_ckpt(output_dir / 'checkpoints')
            print(f'resume from {checkpoint_path}')
    else:
        checkpoint_path = update_checkpoint_path(cfg.checkpointing.load, cfg.wandb)

    # This allows the current step to be shared with the data loader processes.
    step_tracker = StepTracker()

    trainer = Trainer(
        max_epochs=-1,
        accelerator="gpu",
        logger=logger,
        devices=torch.cuda.device_count(),
        strategy='ddp' if torch.cuda.device_count() > 1 else "auto",
        callbacks=callbacks,
        val_check_interval=cfg.trainer.val_check_interval,
        enable_progress_bar=cfg.mode == "test",
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        max_steps=cfg.trainer.max_steps,
        num_sanity_val_steps=cfg.trainer.num_sanity_val_steps,
        num_nodes=cfg.trainer.num_nodes,
        plugins=LightningEnvironment() if cfg.use_plugins else None,
    )
    torch.manual_seed(cfg_dict.seed + trainer.global_rank)

    encoder, encoder_visualizer = get_encoder(cfg.model.encoder)

    model_wrapper = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        encoder_visualizer,
        get_decoder(cfg.model.decoder, cfg.dataset),
        get_losses(cfg.loss),
        step_tracker,
        eval_data_cfg=(
            None if eval_cfg is None else eval_cfg.dataset
        ),
    )
    data_module = DataModule(
        cfg.dataset,
        cfg.data_loader,
        step_tracker,
        global_rank=trainer.global_rank,
    )

    if cfg.mode == "train":
        print("train:", len(data_module.train_dataloader()))
        print("val:", len(data_module.val_dataloader()))
        print("test:", len(data_module.test_dataloader()))

    strict_load = not cfg.checkpointing.no_strict_load

    if cfg.mode == "train":
        # only load monodepth
        if cfg.checkpointing.pretrained_monodepth is not None:
            strict_load = False
            pretrained_model = torch.load(cfg.checkpointing.pretrained_monodepth, map_location='cpu')
            if 'state_dict' in pretrained_model:
                pretrained_model = pretrained_model['state_dict']

            model_wrapper.encoder.depth_predictor.load_state_dict(pretrained_model, strict=strict_load)
            print(
                cyan(
                    f"Loaded pretrained monodepth: {cfg.checkpointing.pretrained_monodepth}"
                )
            )

        # load pretrained mvdepth
        if cfg.checkpointing.pretrained_mvdepth is not None:
            pretrained_model = torch.load(cfg.checkpointing.pretrained_mvdepth, map_location='cpu')['model']

            model_wrapper.encoder.depth_predictor.load_state_dict(pretrained_model, strict=False)
            print(
                cyan(
                    f"Loaded pretrained mvdepth: {cfg.checkpointing.pretrained_mvdepth}"
                )
            )

        # load full model
        if cfg.checkpointing.pretrained_model is not None:
            pretrained_model = torch.load(cfg.checkpointing.pretrained_model, map_location='cpu')
            if 'state_dict' in pretrained_model:
                pretrained_model = pretrained_model['state_dict']

            model_wrapper.load_state_dict(pretrained_model, strict=strict_load)
            print(
                cyan(
                    f"Loaded pretrained weights: {cfg.checkpointing.pretrained_model}"
                )
            )

        # load pretrained depth
        if cfg.checkpointing.pretrained_depth is not None:
            pretrained_model = torch.load(cfg.checkpointing.pretrained_depth, map_location='cpu')['model']

            strict_load = True
            model_wrapper.encoder.depth_predictor.load_state_dict(pretrained_model, strict=strict_load)
            print(
                cyan(
                    f"Loaded pretrained depth: {cfg.checkpointing.pretrained_depth}"
                )
            )

        trainer.fit(model_wrapper, datamodule=data_module, ckpt_path=checkpoint_path)
    else:
        # load full model
        if cfg.checkpointing.pretrained_model is not None:
            pretrained_model = torch.load(cfg.checkpointing.pretrained_model, map_location='cpu')
            if 'state_dict' in pretrained_model:
                pretrained_model = pretrained_model['state_dict']

            model_wrapper.load_state_dict(pretrained_model, strict=strict_load)
            print(
                cyan(
                    f"Loaded pretrained weights: {cfg.checkpointing.pretrained_model}"
                )
            )

        # load pretrained depth model only
        if cfg.checkpointing.pretrained_depth is not None:
            pretrained_model = torch.load(cfg.checkpointing.pretrained_depth, map_location='cpu')['model']

            strict_load = True
            model_wrapper.encoder.depth_predictor.load_state_dict(pretrained_model, strict=strict_load)
            print(
                cyan(
                    f"Loaded pretrained depth: {cfg.checkpointing.pretrained_depth}"
                )
            )

        trainer.test(
            model_wrapper,
            datamodule=data_module,
            ckpt_path=checkpoint_path,
        )


# ── Inference helpers (used by optimization.py via classifier.py) ──────────────

def load_depthsplat_cfg(
    experiment: str,
    ckpt_path: Optional[str],
    image_shape: list,
    org_image_shape: list,
):
    """Build the DepthSplat typed config via Hydra compose (no CLI needed).

    All depthsplat internals (src.config, src.global_cfg) are imported here,
    inside depthsplat_utils, where thirdparty/depthsplat/ is already in sys.path[0].
    This avoids the src namespace ambiguity when called from optimization.py.

    Args:
        experiment:      Hydra experiment name (e.g. "dl3dv").
        ckpt_path:       Path to DepthSplat checkpoint (.pth). None = random init.
        image_shape:     [H, W] for dataset.image_shape override.
        org_image_shape: [oriH, oriW] for dataset.ori_image_shape override.

    Returns:
        cfg: DepthSplat typed root config.
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg

    GlobalHydra.instance().clear()
    overrides = [
        f"+experiment={experiment}",
        f"dataset.image_shape={image_shape}",
        f"dataset.ori_image_shape={org_image_shape}",
        "model.encoder.num_scales=2",
        "model.encoder.upsample_factor=4",
        "model.encoder.lowest_feature_resolution=8",
        "model.encoder.monodepth_vit_type=vitb",
        "mode=test",
    ]
    if ckpt_path is not None:
        overrides.append(f"checkpointing.pretrained_model={ckpt_path}")

    with initialize_config_dir(
        config_dir=str(_DEPTHSPLAT_ROOT / "config"), version_base=None
    ):
        cfg_dict = compose(config_name="main", overrides=overrides)

    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    return cfg


def load_encoder(
    ckpt_path: Optional[str] = None,
    cfg_overrides: Optional[list] = None,
    device: str = "cuda",
):
    """
    Load the DepthSplat encoder for inference (no Trainer / Lightning needed).

    Args:
        ckpt_path:     path to a full model-wrapper checkpoint (.ckpt / .pth).
                       If None, weights are randomly initialised.
        cfg_overrides: Hydra override strings passed to `compose()`.
        device:        torch device string.

    Returns:
        encoder (EncoderDepthSplat) in eval mode on *device*.
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(_DEPTHSPLAT_ROOT / "config"), version_base=None
    ):
        cfg_dict = compose(config_name="main", overrides=cfg_overrides or [])

    cfg = load_typed_root_config(cfg_dict)
    encoder, _ = get_encoder(cfg.model.encoder)

    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)

        # Try to strip the "encoder." prefix from a full ModelWrapper checkpoint.
        encoder_state = {
            k[len("encoder."):]: v
            for k, v in state_dict.items()
            if k.startswith("encoder.")
        }
        encoder.load_state_dict(encoder_state if encoder_state else state_dict,
                                strict=False)
        print(cyan(f"[depthsplat_utils] Loaded encoder from {ckpt_path}"))

    return encoder.to(device).eval()


@torch.no_grad()
def run_depthsplat(
    encoder,
    images: torch.Tensor,
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    near: torch.Tensor,
    far: torch.Tensor,
):
    """
    Run DepthSplat and return the full Gaussian set + per-view depth maps.

    DepthSplat creates **one Gaussian per pixel per view**, so the total number
    of Gaussians is  G = V × H × W  and they are ordered  (v=0 … V-1, h, w).

    Args:
        encoder:    EncoderDepthSplat from :func:`load_encoder`
        images:     [B, V, 3, H, W]  float32 in [0, 1]
        intrinsics: [B, V, 3, 3]
        extrinsics: [B, V, 4, 4]
        near:       [B, V]
        far:        [B, V]

    Returns:
        gaussians : Gaussians dataclass
            .means       [B, G, 3]
            .covariances [B, G, 3, 3]
            .harmonics   [B, G, 3, d_sh]
            .opacities   [B, G]
            .scales      [B, G, 3]
            .rotations   [B, G, 4]
        depth     : torch.Tensor  [B, V, H, W]
    """
    B, V, _, H, W = images.shape

    context = {
        "image":      images,
        "intrinsics": intrinsics,
        "extrinsics": extrinsics,
        "near":       near,
        "far":        far,
    }

    # Full encoder forward → Gaussians + depth (captured via visualization_dump)
    visualization_dump = {}
    result = encoder(context, global_step=0, deterministic=True,
                     visualization_dump=visualization_dump)

    # encoder returns a dict when cfg.return_depth=True, else the Gaussians dataclass directly
    if isinstance(result, dict):
        gaussians = result["gaussians"]
    else:
        gaussians = result

    # depth is already stored in visualization_dump["depth"] [B, V, H, W, srf, s]
    depth = visualization_dump["depth"][:, :, :, :, 0, 0]  # [B, V, H, W]

    return gaussians, depth, visualization_dump


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    train()
