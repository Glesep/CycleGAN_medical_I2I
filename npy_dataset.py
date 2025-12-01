import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from pathlib import Path

class NpyDataset(Dataset):
    """
    미리 전처리된 .npy 파일(2.5D Stack)을 로드
    CPU 병목을 제거하기 위해 사용
    """
    def __init__(self, 
                 root_dir, 
                 transform=None, 
                 val_split_ratio=0.1, 
                 split='train', 
                 random_state=42):
        
        self.root_dir = root_dir
        self.transform = transform
        self.split = split
        
        # 모든 .npy 파일 검색
        search_pattern = os.path.join(self.root_dir, "*.npy")
        all_files = sorted(glob.glob(search_pattern))
        
        if len(all_files) == 0:
            raise FileNotFoundError(f"No .npy files found in {self.root_dir}")

        # 환자 단위로 데이터 나누기
        # 파일명 형식: {PatientID}_slice_{Index}.npy
        # e.g. patientCode1_A_slice_0000.npy -> PatientID: patientCode1_A
        
        patient_file_map = {}
        for f in all_files:
            # 파일명에서 '_slice_' 앞부분을 환자 ID로 간주
            filename = os.path.basename(f)
            if "_slice_" in filename:
                patient_id = filename.split("_slice_")[0]
            else:
                # 형식이 다를 경우 파일명 자체를 ID로 설정
                patient_id = filename 
            
            if patient_id not in patient_file_map:
                patient_file_map[patient_id] = []
            patient_file_map[patient_id].append(f)
            
        unique_patients = list(patient_file_map.keys())
        
        # 환자 ID 리스트를 나눔
        train_patients, val_patients = train_test_split(
            unique_patients, 
            test_size=val_split_ratio, 
            random_state=random_state
        )
        
        # 선택된 환자들의 파일만 리스트에 등록
        target_patients = train_patients if split == 'train' else val_patients
        
        self.file_list = []
        for pid in target_patients:
            self.file_list.extend(patient_file_map[pid])
            
        print(f"[{split.upper()}] Loaded {len(self.file_list)} slices from {len(target_patients)} patients.")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        npy_path = self.file_list[idx]
        
        # .npy 로드
        img_array = np.load(npy_path) 
        
        # Tensor 변환
        image_tensor = torch.from_numpy(img_array)
        
        # Transform 적용
        if self.transform:
            image_tensor = self.transform(image_tensor)
            
        return image_tensor


class UnpairedWrapperDataset(Dataset):
    def __init__(self, dataset_A, dataset_B):
        self.dataset_A = dataset_A
        self.dataset_B = dataset_B
        self.len_A = len(self.dataset_A)
        self.len_B = len(self.dataset_B)
        
    def __getitem__(self, index):
        img_A = self.dataset_A[index % self.len_A]
        rand_index_B = np.random.randint(0, self.len_B)
        img_B = self.dataset_B[rand_index_B]
        return {"A": img_A, "B": img_B}

    def __len__(self):
        return max(self.len_A, self.len_B)