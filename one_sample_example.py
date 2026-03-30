from leap2_code import HandPoseDataset
import torch
dataset = HandPoseDataset(
    dataset_path="Multiview_Leap2_Hand_Pose_Dataset",
    preprocessed_landmarks_path="_preprocessed_landmarks",
    images_needed="left",
    img_size=224
)
sample = dataset[0]
for key, value in sample.items():
    if isinstance(value, torch.Tensor):
        print(f"{key}: Tensor, shape = {value.shape}")
    else:
        print(f"{key}: {value}")
print(len(dataset))
"""
OUTPUT:
subject_id: 015  
hand: Right_Hand  
pose: Dislike
label: 0
landmarks_horizontal: Tensor, shape = torch.Size([242])
image_horizontal_left: Tensor, shape = torch.Size([1, 224, 224])
image_horizontal_right: Tensor, shape = torch.Size([1, 224, 224])
landmarks_vertical: Tensor, shape = torch.Size([242])
image_vertical_left: Tensor, shape = torch.Size([1, 224, 224])
image_vertical_right: Tensor, shape = torch.Size([1, 224, 224])
"""

"""
— That is, there were 1,496,000 files (candidates for the sample) in total.
— After parsing 1 427 988 ( 1 496 000 - 1 427 988 =  68012 samples  cancelled due to damage)
— 

After testing check split we noticed that I have valid samples 
Found 21 subjects with data.
1427988  / 21 subject ≈ 68000
Subject 001: 68000 samples
Subject 002: 68000 samples
Subject 003: 68000 samples
Subject 004: 67998 samples
Subject 005: 68000 samples
Subject 006: 67998 samples
Subject 007: 68000 samples
Subject 008: 68000 samples
Subject 009: 67998 samples
Subject 010: 68000 samples
Subject 011: 68000 samples
Subject 012: 68000 samples
Subject 013: 68000 samples
Subject 014: 67998 samples
Subject 015: 68000 samples
Subject 016: 67998 samples
Subject 017: 67998 samples
Subject 018: 68000 samples
Subject 019: 68000 samples
Subject 020: 68000 samples
Subject 021: 68000 samples
"""
