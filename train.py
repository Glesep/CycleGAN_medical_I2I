# basic
import os
import sys
import itertools
import time
import datetime
import numpy as np
from pathlib import Path

# hydra
import hydra
from omegaconf import DictConfig, OmegaConf

# torch
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image, make_grid
from accelerate import Accelerator

# custom
from modeling_cyclegan import GeneratorResNet, Discriminator
from utils import ReplayBuffer, LambdaLR
from npy_dataset import NpyDataset, UnpairedWrapperDataset 

def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
        if hasattr(m, "bias") and m.bias is not None:
            torch.nn.init.constant_(m.bias.data, 0.0)
    elif classname.find("BatchNorm2d") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)

# train
def training_function(cfg: DictConfig):

    # Accelerator 설정
    accelerator = Accelerator(cpu=cfg.system.cpu, mixed_precision=cfg.system.mixed_precision)
    
    # image(patch)와 model을 저장할 경로 설정
    os.makedirs(f"images/{cfg.data.dataset_name}", exist_ok=True)
    os.makedirs(f"saved_models/{cfg.data.dataset_name}", exist_ok=True)

    # Losses
    criterion_GAN = torch.nn.MSELoss()
    criterion_cycle = torch.nn.L1Loss()
    criterion_identity = torch.nn.L1Loss()
    
    
    input_shape = (cfg.data.channels, cfg.data.image_size, cfg.data.image_size)
    
    # PatchGAN 출력 크기 계산
    output_shape = (1, cfg.data.image_size // 2 ** 4, cfg.data.image_size // 2 ** 4)

    # 모델 초기화
    G_AB = GeneratorResNet(input_shape, cfg.model.n_residual_blocks)
    G_BA = GeneratorResNet(input_shape, cfg.model.n_residual_blocks)
    D_A = Discriminator(cfg.data.channels)
    D_B = Discriminator(cfg.data.channels)

    # 가중치 초기화 또는 로드
    if cfg.train.epoch != 0:
        
        # 가중치 load
        G_AB.load_state_dict(torch.load(f"saved_models/{cfg.data.dataset_name}/G_AB_{cfg.train.epoch}.pth"))
        G_BA.load_state_dict(torch.load("saved_models/%s/G_BA_%d.pth" % (cfg.data.dataset_name, cfg.train.epoch)))
        D_A.load_state_dict(torch.load("saved_models/%s/D_A_%d.pth" % (cfg.data.dataset_name, cfg.train.epoch)))
        D_B.load_state_dict(torch.load("saved_models/%s/D_B_%d.pth" % (cfg.data.dataset_name, cfg.train.epoch)))
    else:
        G_AB.apply(weights_init_normal)
        G_BA.apply(weights_init_normal)
        D_A.apply(weights_init_normal)
        D_B.apply(weights_init_normal)

    # Optimizers
    optimizer_G = torch.optim.Adam(
        itertools.chain(G_AB.parameters(), G_BA.parameters()), 
        lr=cfg.model.lr, 
        betas=(cfg.model.beta1, cfg.model.beta2)
    )
    optimizer_D_A = torch.optim.Adam(D_A.parameters(), lr=cfg.model.lr, betas=(cfg.model.beta1, cfg.model.beta2))
    optimizer_D_B = torch.optim.Adam(D_B.parameters(), lr=cfg.model.lr, betas=(cfg.model.beta1, cfg.model.beta2))

    # Schedulers
    lr_scheduler_G = torch.optim.lr_scheduler.LambdaLR(
        optimizer_G, lr_lambda=LambdaLR(cfg.train.num_epochs, cfg.train.epoch, cfg.model.decay_epoch).step
    )
    lr_scheduler_D_A = torch.optim.lr_scheduler.LambdaLR(
        optimizer_D_A, lr_lambda=LambdaLR(cfg.train.num_epochs, cfg.train.epoch, cfg.model.decay_epoch).step
    )
    lr_scheduler_D_B = torch.optim.lr_scheduler.LambdaLR(
        optimizer_D_B, lr_lambda=LambdaLR(cfg.train.num_epochs, cfg.train.epoch, cfg.model.decay_epoch).step
    )

    # Buffers
    fake_A_buffer = ReplayBuffer()
    fake_B_buffer = ReplayBuffer()

    # 데이터셋 준비
    from torchvision.transforms import Compose, RandomCrop
    
    # sliding window inference를 수행하기 위해 cfg.data.image_size 크기의 patch로 자름
    transform = Compose([
        RandomCrop((cfg.data.image_size, cfg.data.image_size)),
    ])
    
    path_A = os.path.join(cfg.data.train_path, "train_A")       # domain A
    path_B = os.path.join(cfg.data.train_path, "train_B")       # domain B

    train_ds_A = NpyDataset(root_dir=path_A, transform=transform, val_split_ratio=cfg.data.val_split_ratio, split='train')
    train_ds_B = NpyDataset(root_dir=path_B, transform=transform, val_split_ratio=cfg.data.val_split_ratio, split='train')
    val_ds_A = NpyDataset(root_dir=path_A, transform=transform, val_split_ratio=cfg.data.val_split_ratio, split='val')
    val_ds_B = NpyDataset(root_dir=path_B, transform=transform, val_split_ratio=cfg.data.val_split_ratio, split='val')

    # 두 도메인 데이터셋을 하나로 묶기
    train_ds = UnpairedWrapperDataset(train_ds_A, train_ds_B)
    val_ds = UnpairedWrapperDataset(val_ds_A, val_ds_B)

    # DataLoader 준비
    dataloader = DataLoader(train_ds, shuffle=True, batch_size=cfg.train.batch_size, num_workers=cfg.data.num_workers)
    val_dataloader = DataLoader(val_ds, batch_size=5, shuffle=True, num_workers=1)

    
    G_AB, G_BA, D_A, D_B, optimizer_G, optimizer_D_A, optimizer_D_B, dataloader, val_dataloader = accelerator.prepare(
        G_AB, G_BA, D_A, D_B, optimizer_G, optimizer_D_A, optimizer_D_B, dataloader, val_dataloader
    )

    # patch 단위 추론 결과 보기
    def sample_images(batches_done):
        batch = next(iter(val_dataloader))
        G_AB.eval()
        G_BA.eval()
        real_A = batch["A"]
        fake_B = G_AB(real_A)
        real_B = batch["B"]
        fake_A = G_BA(real_B)
        
        real_A = make_grid(real_A, nrow=5, normalize=True)
        real_B = make_grid(real_B, nrow=5, normalize=True)
        fake_A = make_grid(fake_A, nrow=5, normalize=True)
        fake_B = make_grid(fake_B, nrow=5, normalize=True)
        
        image_grid = torch.cat((real_A, fake_B, real_B, fake_A), 1)
        save_image(image_grid, f"images/{cfg.data.dataset_name}/{batches_done}.png", normalize=False)

    # Train
    prev_time = time.time()
    for epoch in range(cfg.train.epoch, cfg.train.num_epochs):
        for i, batch in enumerate(dataloader):
            
            real_A = batch["A"]
            real_B = batch["B"]
            valid = torch.ones((real_A.size(0), *output_shape), device=accelerator.device)
            fake = torch.zeros((real_A.size(0), *output_shape), device=accelerator.device)

            # Train Generators
            G_AB.train(); G_BA.train()
            optimizer_G.zero_grad()
            
            loss_id_A = criterion_identity(G_BA(real_A), real_A)
            loss_id_B = criterion_identity(G_AB(real_B), real_B)
            # identity loss
            loss_identity = (loss_id_A + loss_id_B) / 2

            fake_B = G_AB(real_A)
            loss_GAN_AB = criterion_GAN(D_B(fake_B), valid)
            fake_A = G_BA(real_B)
            loss_GAN_BA = criterion_GAN(D_A(fake_A), valid)
            # Advarsarial loss
            loss_GAN = (loss_GAN_AB + loss_GAN_BA) / 2

            recov_A = G_BA(fake_B)
            loss_cycle_A = criterion_cycle(recov_A, real_A)
            recov_B = G_AB(fake_A)
            loss_cycle_B = criterion_cycle(recov_B, real_B)
            # cycle loss
            loss_cycle = (loss_cycle_A + loss_cycle_B) / 2

            # Generator loss
            loss_G = loss_GAN + cfg.loss.lambda_cyc * loss_cycle + cfg.loss.lambda_id * loss_identity

            accelerator.backward(loss_G)
            optimizer_G.step()

            # Train Discriminator A
            optimizer_D_A.zero_grad()
            loss_real = criterion_GAN(D_A(real_A), valid)
            fake_A_ = fake_A_buffer.push_and_pop(fake_A)
            loss_fake = criterion_GAN(D_A(fake_A_.detach()), fake)
            
            # Discriminator A loss
            loss_D_A = (loss_real + loss_fake) / 2
            accelerator.backward(loss_D_A)
            optimizer_D_A.step()

            # Train Discriminator B
            optimizer_D_B.zero_grad()
            loss_real = criterion_GAN(D_B(real_B), valid)
            fake_B_ = fake_B_buffer.push_and_pop(fake_B)
            loss_fake = criterion_GAN(D_B(fake_B_.detach()), fake)
            
            # Discriminator B loss
            loss_D_B = (loss_real + loss_fake) / 2
            accelerator.backward(loss_D_B)
            optimizer_D_B.step()
            
            loss_D = (loss_D_A + loss_D_B) / 2

            # Logging
            batches_done = epoch * len(dataloader) + i
            batches_left = cfg.train.num_epochs * len(dataloader) - batches_done
            time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
            prev_time = time.time()

            sys.stdout.write(
                "\r[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f, adv: %f, cycle: %f, identity: %f] ETA: %s"
                % (epoch, cfg.train.num_epochs, i, len(dataloader), loss_D.item(), loss_G.item(), loss_GAN.item(), loss_cycle.item(), loss_identity.item(), time_left)
            )

            if batches_done % cfg.train.sample_interval == 0:
                sample_images(batches_done)

        lr_scheduler_G.step()
        lr_scheduler_D_A.step()
        lr_scheduler_D_B.step()

        if cfg.train.checkpoint_interval != -1 and epoch % cfg.train.checkpoint_interval == 0:
            torch.save(G_AB.state_dict(), f"saved_models/{cfg.data.dataset_name}/G_AB_{epoch}.pth")
            torch.save(G_BA.state_dict(), f"saved_models/{cfg.data.dataset_name}/G_BA_{epoch}.pth")
            torch.save(D_A.state_dict(), f"saved_models/{cfg.data.dataset_name}/D_A_{epoch}.pth")
            torch.save(D_B.state_dict(), f"saved_models/{cfg.data.dataset_name}/D_B_{epoch}.pth")


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))   # 현재 설정 출력
    training_function(cfg)

if __name__ == "__main__":
    main()