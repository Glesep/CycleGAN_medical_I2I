import torch
import numpy as np
import SimpleITK as sitk
import os
from pathlib import Path
from tqdm import tqdm
import glob

from modeling_cyclegan import GeneratorResNet   # Generator

# hydra
import hydra
from omegaconf import DictConfig, OmegaConf

def denormalize_3D(normalized_img3D, isCT=True, mean=None, std=None):
    """
    정규화된 [-1, 1] 값을 원래의 HU 범위로 되돌림
    (최종 결과 이미지를 저장할 때 사용)
    """
    
    # clipping 범위
    MIN_HU = -1024
    MAX_HU = 3071
    
    # cbct
    if isCT == True:
        MIN_HU = -1024.0
        MAX_HU = 3071.0
        
        img_unnorm_3d = ((normalized_img3D + 1.0) / 2.0) * (MAX_HU - MIN_HU) + MIN_HU
        
    # mri
    else:       
        # 0(배경)이 아닌 부분만 체크, 평균, 표준편차 구하기
        img_unnorm_3d = ((normalized_img3D + 1.0) / 2.0) * (3.0 - (-3.0)) + (-3.0)
        img_unnorm_3d = img_unnorm_3d * (std + 1e-8) + mean
        
        
    return img_unnorm_3d


def unpadding_3D(img_3d_padded, original_h, original_w):
    """
    패딩된 3D 이미지에서 패딩을 제거하고 원본 크기(original_h, original_w)로 복원
    """
    # 패딩된 이미지의 현재 크기 (z, y, x)
    d, current_h, current_w = img_3d_padded.shape
    
    # 전체 패딩되었던 양 계산 (현재 크기 - 원본 크기)
    pad_total_h = current_h - original_h
    pad_total_w = current_w - original_w
    
    # 앞쪽(Top/Left)에 붙었던 패딩 양 계산 (padding_3D 함수와 동일한 로직 // 2)
    pad_top = pad_total_h // 2
    pad_left = pad_total_w // 2
    
    # 슬라이싱 (Crop)
    # Z축: 전체 (:)
    # Y축: 위쪽 패딩 끝나는 지점 ~ (위쪽 패딩 + 원본 높이)
    # X축: 왼쪽 패딩 끝나는 지점 ~ (왼쪽 패딩 + 원본 너비)
    img_3d_unpadded = img_3d_padded[
        :, 
        pad_top : pad_top + original_h, 
        pad_left : pad_left + original_w
    ]
    
    return img_3d_unpadded


# sliding window inference
def sliding_window_inference(
    generator, 
    input_image_2_5d,      # 추론 대상 2.5D 파일 리스트
    patch_size=256,             # 모델 훈련 시 사용한 패치 크기
    stride=128,                 # 겹치는 정도를 조절 (작을수록 부드럽지만 느림)
    num_channels=3,
    device='cuda'
):
    generator.eval()
    generator.to(device)

    
    tmp = np.load(input_image_2_5d[0])
    
    # metadata 저장
    depth = len(input_image_2_5d)
    ## 3d image metadata 추출
    _, full_h_padded, full_w_padded = tmp.shape
    
    
    # 최종 결과물을 저장할 텐서
    output_volume = np.zeros((depth, full_h_padded, full_w_padded), dtype=np.float32)
    
    # 각 픽셀이 몇 번 계산되었는지 카운트할 텐서 (평균화를 위함)
    count_volume = np.zeros((depth, full_h_padded, full_w_padded), dtype=np.float32) + 1e-6     # 0으로 나누는 것 방지
    
    
    # Z축(깊이)을 따라 각 슬라이스에 대해 만들어진 2.5D 스택을 들고와서 추론
    print(f"Performing sliding window inference for {len(input_image_2_5d)} slices...")
    for z, npy_file in enumerate(tqdm(input_image_2_5d, desc="Slices")):
        
        # 이미지 불러오기
        img_array_3d = np.load(npy_file)
        
        # 슬라이딩 윈도우를 적용할 임시 캔버스 초기화
        output_h_padded, output_w_padded = full_h_padded, full_w_padded
        
        # 각 픽셀에 대한 결과값 합계
        accumulated_output_slice = np.zeros((output_h_padded, output_w_padded), dtype=np.float32)
        # 각 픽셀이 계산된 횟수
        accumulated_count_slice = np.zeros((output_h_padded, output_w_padded), dtype=np.float32) + 1e-6

        # H, W 축 슬라이딩 윈도우
        for h in range(0, output_h_padded - patch_size + stride, stride):
            for w in range(0, output_w_padded - patch_size + stride, stride):
                # 윈도우 경계 보정 (이미지 바깥으로 넘어가지 않도록)
                h_start = min(h, output_h_padded - patch_size)
                w_start = min(w, output_w_padded - patch_size)
                
                # 2.5D 스택에서 현재 패치 추출
                input_patch = img_array_3d[:, h_start : h_start + patch_size, w_start : w_start + patch_size]
                
                # PyTorch 텐서로 변환 및 배치 차원 추가
                input_tensor = torch.from_numpy(input_patch).unsqueeze(0).to(device) # (1, 3, 256, 256)
                
                with torch.no_grad():
                    # 모델 추론
                    output_patch_tensor = generator(input_tensor)
                
                # 결과 텐서를 NumPy로 변환하고 채널 제거
                output_patch = output_patch_tensor.squeeze(0).cpu().numpy()[num_channels//2] # (256, 256), 가운데 채널만 사용

                # 결과 패치를 전체 캔버스에 누적
                accumulated_output_slice[h_start : h_start + patch_size, w_start : w_start + patch_size] += output_patch
                accumulated_count_slice[h_start : h_start + patch_size, w_start : w_start + patch_size] += 1.0

        # Z축 현재 슬라이스에 대한 최종 결과 (평균화)
        output_volume[z, :, :] = accumulated_output_slice / accumulated_count_slice
        
    return output_volume

def main_inference(cfg: DictConfig):
    print(f"Loading model from: {cfg.paths.model_gen}")
    generator = GeneratorResNet((cfg.model.input_channels, cfg.model.patch_size, cfg.model.patch_size), 
                                cfg.model.n_residual_blocks)
    generator.load_state_dict(torch.load(cfg.paths.model_gen, map_location='cpu')) # 모델을 일단 CPU에 로드
    
    # device 선택
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    
    generator.to(device)
    generator.eval()

    print(f"Reading input .mha file: {cfg.paths.input_mha}")
    
    sitk_image = sitk.ReadImage(cfg.paths.input_mha)
    # sitk 이미지에서 NumPy 배열 가져오기 (Z, H, W)
    input_volume_np = sitk.GetArrayFromImage(sitk_image).astype(np.float32)

    # 원본 이미지 크기 저장 (나중에 패딩 제거 시 사용)
    original_depth, original_h, original_w = input_volume_np.shape
    
    patient_code = cfg.paths.input_2_5d_dir.split(sep='/')[-1]
    search_pattern_toInfer = os.path.join(cfg.paths.input_2_5d_dir, f"**{patient_code}**.npy")      # 환자에 해당하는 모든 npy 파일 불러오기
    all_files_toInfer = sorted(glob.glob(search_pattern_toInfer))
    
    # sliding window inference
    print("Starting sliding window inference...")
    output_volume_padded_norm = sliding_window_inference(
        generator, 
        input_image_2_5d=all_files_toInfer,
        patch_size=cfg.model.patch_size,
        stride=cfg.inference.stride,
        num_channels=cfg.model.input_channels,
        device=device
    )

    # 추론된 볼륨에서 패딩 제거
    print("Removing padding from output volume...")

    final_output_volume = unpadding_3D(
        output_volume_padded_norm, 
        original_h,
        original_w
    )

    # 정규화된 값을 원래 HU 값 범위로 되돌림
    final_output_volume_denorm = denormalize_3D(final_output_volume, isCT=True)
    
    # SimpleITK 이미지로 변환 후 저장
    print(f"Saving final output to: {cfg.paths.output_mha}")
    output_sitk_image = sitk.GetImageFromArray(final_output_volume_denorm)
    output_sitk_image.CopyInformation(sitk_image) # 원본 이미지의 메타데이터 (spacing, origin 등) 복사
    sitk.WriteImage(output_sitk_image, cfg.paths.output_mha)
    print("Inference complete!")

@hydra.main(version_base=None, config_path="conf", config_name="inference")
def run(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))   # 현재 설정 출력
    main_inference(cfg)

if __name__ == "__main__":
    
    run()
   