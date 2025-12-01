import torch
import SimpleITK as sitk
import numpy as np
import os
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

# hydra
import hydra
from omegaconf import DictConfig, OmegaConf


def get_oneStep_leafFolder_pathlib(root_dir):
    root_path = Path(root_dir)
    folder_list = [item for item in root_path.iterdir() if item.is_dir() and (item.name != 'overviews')]
    
    print(f"The number of folder(patient) : {len(folder_list)}")
    return folder_list

def get_all_files_pathlib(root_dir):
    root_path = Path(root_dir)
    # rglob 결과에서 is_file()인 항목만 필터링
    
    # return [p for p in root_path.rglob('*') if p.is_file() 
    #         and (p.name == f'{type}.mha')]
    
    return [p for p in root_path.rglob('*') if p.is_file()]

def masking_normalize3D(img_3d, mask_3d, isCT=True):
    """
    1. 3D 이미지를 마스킹
    2. 마스킹 된 3D 이미지를 [-1.0, 1.0] float로 정규화
    
    NumPy 벡터 연산으로 3D 배열 전체가 한 번에 계산
    """
    # clipping 범위 설정
    MIN_HU = -1024
    MAX_HU = 3071
    
    # 3D 이미지 마스킹
    mask_3d = np.where(mask_3d > 0, 1, 0)   # 마스크가 1이 아닌 다른 값으로 되어 있을 때를 방지
    
    if isCT == True:    # cbct, ct
        masked_image_3d = np.where(mask_3d == 1, 
                                   img_3d,
                                   MIN_HU)
        masked_image_3d = np.clip(masked_image_3d, MIN_HU, MAX_HU)
        
        # min-max 정규화 ([-1.0, 1.0]) - CycleGAN의 tanh 고려
        final_output = ((masked_image_3d - MIN_HU) / (MAX_HU - MIN_HU))* 2.0 - 1.0
        
    else:   # mri
        # 0(배경)이 아닌 부분만 체크, 평균, 표준편차 구하기
        
        ## 다른 논문에서는 z-score normalization --> clipping 없이 min-max normalization만 수행한 것을 확인
        roi_voxels = img_3d[mask_3d == 1]
        mean = np.mean(roi_voxels)
        std = np.std(roi_voxels)

        # z-score
        img_3d_z = (img_3d - mean) / (std + 1e-8)

        # Clipping
        # 99.7%는 -3과 +3 사이에 존재함
        img_3d_z = np.clip(img_3d_z, -3.0, 3.0)

        # min-max 정규화 ([0.0, 1.0])
        img_3d_normalized = (img_3d_z - (-3.0)) / (3.0 - (-3.0))

        # masking후 [-1.0, 1.0] 범위로 조정 - CycleGAN의 tanh 고려
        final_output = (img_3d_normalized * mask_3d) * 2.0 - 1.0 

    return final_output.astype(np.float32)

def padding_3D(img_3d, TARGET_SIZE):
    d, h, w = img_3d.shape
    pad_h = TARGET_SIZE - h
    pad_w = TARGET_SIZE - w
    
    padding = (
        (0, 0), # Z축은 건드리지 않음
        (pad_h // 2, pad_h - pad_h // 2), # Y축 중앙 정렬
        (pad_w // 2, pad_w - pad_w // 2)  # X축 중앙 정렬
    )
    
    img_3d_padded = np.pad(img_3d,
                           padding,
                           mode='constant', constant_values=-1.0)
    
    return img_3d_padded

def preprocessing(patient_folder, pad_size, isCT=True):
    for file_path in patient_folder:
        # Path(file_path).stem : 확장자명 때고 파일명만 들고오기
        # ct가 무조건 B로
        if (file_path.stem == 'cbct') or (file_path.stem == 'mr'):
            train_A = sitk.GetArrayFromImage(sitk.ReadImage(str(file_path)))
        elif file_path.stem == 'ct':
            train_B = sitk.GetArrayFromImage(sitk.ReadImage(str(file_path)))
        else:
            mask = sitk.GetArrayFromImage(sitk.ReadImage(str(file_path)))
    
    # masking & normalization
    train_A_normalized = masking_normalize3D(train_A, mask, isCT)
    train_B_normalized = masking_normalize3D(train_B, mask, isCT)
    
    # padding
    train_A_final = padding_3D(train_A_normalized, pad_size)
    train_B_final = padding_3D(train_B_normalized, pad_size)
    
    return train_A_final, train_B_final

def save_2_5d(stack_2_5d, Parent_folder, domain, patient_code, z_):
    """
    output_path에 스택 저장
    """
    os.makedirs(os.path.join(Parent_folder, f'train_{domain}'), exist_ok=True)
                
    save_path = os.path.join(Parent_folder, 
                             f'train_{domain}',
                             f"{patient_code}_{domain}_slice_{z_:04d}.npy")
    np.save(save_path, stack_2_5d)

def transform_3d_to_2_5d(folder_per_patient, Parent_folder, pad_size):
    """
    MHA 볼륨 1개를 2.5D (3-channel) .npy 파일들로 변환하여 저장
    """
    patient_code = folder_per_patient.name      # 환자 코드 저장
    
    file_paths = get_all_files_pathlib(str(folder_per_patient))
    # task1:608 task2:560
    train_A_final, train_B_final = preprocessing(file_paths, pad_size)  # 전처리 수행
    
    z, y, x = train_A_final.shape
    
    for z_ in range(z):
        # 인덱스 경계 처리 (Clamping)
        idx_prev = max(0, z_ - 1)
        idx_curr = z_
        idx_next = min(z - 1, z_ + 1)
        # (3, 560, 560) 스택 생성
        # 팬시 인덱싱(Fancy Indexing)으로 슬라이스 3장 추출
        train_A_stack = train_A_final[[idx_prev, idx_curr, idx_next], :, :] 
        train_B_stack = train_B_final[[idx_prev, idx_curr, idx_next], :, :]

        # .npy 파일 저장
        save_2_5d(train_A_stack, Parent_folder, 'A', patient_code, z_)
        save_2_5d(train_B_stack, Parent_folder, 'B', patient_code, z_)
    
    
# config_path는 설정 폴더 위치, config_name은 메인 yaml 파일 이름(확장자 제외)
# Hydra는 실행할 때마다 outputs/날짜/시간/ 폴더를 만들고, 스크립트의 실행 위치를 그 폴더 안으로 강제로 옮겨버림
@hydra.main(version_base=None, config_path="conf", config_name="config")
def run(config: DictConfig):
    folder_list = get_oneStep_leafFolder_pathlib(config.dataset.path_3d)
    
    for folder_per_patient in tqdm(folder_list, desc=f"Transforming 3D to 2.5D"):
         transform_3d_to_2_5d(folder_per_patient, config.dataset.path_2_5d, config.dataset.pad_size)


if __name__ == "__main__":
    run()