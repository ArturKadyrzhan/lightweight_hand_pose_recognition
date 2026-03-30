from copy import deepcopy                  # to copy objects without original
import itertools
import os                                  # for working with file system
from os import makedirs, listdir
from os.path import join, isdir, exists
import pandas as pd                         # to work with CSV files
import polars as pl                         # to work with CSV files
from PIL import Image                       # to upload images
import torch                                # main library for tensors
import numpy as np                          # main library for tensors
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from torchvision import transforms as T      # image transformation
from tqdm import tqdm


class HandPoseDataset(Dataset):
    def __init__(
        self,
        dataset_path,                                           # path for folder initial dataset
        preprocessed_landmarks_path="_preprocessed_landmarks",  # path for folder to save preprocessed coordinates
        images_needed="left",                                   # which images to upload (left,right,both?)
        img_size=224,                                           # default size
    ):
        assert isdir(dataset_path)                    #   check if dataset folder exists, if dataset doesn't exist error
        self.dataset_path = dataset_path
        assert images_needed in ["left", "right", "both"]
        self.images_needed = images_needed

        # create Dictionary where each gesture corresponds to class(number), important for classification
        self.poses_dict = {
            "Dislike": 0,
            "Three": 1,
            "Spiderman": 2,
            "Spok": 3,
            "OK": 4,
            "ClosedFist": 5,
            "Call": 6,
            "L": 7,
            "One": 8,
            "Rock": 9,
            "Four": 10,
            "Stop": 11,
            "Tiger": 12,
            "OpenPalm": 13,
            "Like": 14,
            "C": 15,
            "Two": 16,
        }

        # Check folder for preprocessed.landmarks,if folder doesn't exist create
        self.preprocessed_landmarks_path = preprocessed_landmarks_path
        if not exists(self.preprocessed_landmarks_path):
            makedirs(self.preprocessed_landmarks_path)
            df_landmarks_raw = self.load_raw_landmarks(
                #Upload two CSV-files horizontal,vertical which has key coordinates of key hand points:
                csv_horizontal_path=join(
                    "./", "./Multiview_Leap2_Hand_Pose_Dataset/main/hand_properties_horizontal_cleaned.csv"
                ),
                csv_vertical_path=join(
                    "./", "./Multiview_Leap2_Hand_Pose_Dataset/main/hand_properties_vertical_cleaned.csv"
                ),
            )
            # determines the column numbers that contain the coordinates of key points (landmarks)
            # in order to use them further for processing.
            # Allows you to work only with coordinates in the future, without unnecessary information.
            self.landmarks_columns_indices = list(
                range(5, df_landmarks_raw.shape[-1] - 2) # Excludes the first 5 columns service data) and the
                # last 2 (unnecessary meta data).
            )
            # 2)if we have missing values in csv, we сall fill_nans which fills the missing values NaN in the landmarks
            df_landmarks_raw = self.fill_nans(
                df=df_landmarks_raw,
                landmarks_columns_indices=self.landmarks_columns_indices,
            )
            # 3)Call Preprocessing - standardize and normalize the landmarks
            self.df_landmarks_prep = self.preprocess_landmarks(
                df=df_landmarks_raw,
                landmarks_columns_indices=self.landmarks_columns_indices,
            )
            # 4)Call Save the preprocessed landmarks on disk
            self.save_landmarks_data_on_disk(
                self.df_landmarks_prep, self.preprocessed_landmarks_path
            )
           # 5)Call parse samples,load the info for each sample
        self.samples = self.parse_samples(
            dataset_path=self.dataset_path,
            preprocessed_landmarks_path=self.preprocessed_landmarks_path,
            poses_dict=self.poses_dict,

        )
        #6)In order to know how many subjects,labels(pose),landmarks we have:
        self.subject_ids = {sample["subject_id"] for sample in self.samples}
        self.num_labels = len(self.poses_dict)
        self.num_landmarks = np.load(self.samples[0]["landmarks_horizontal"]).size + np.load(self.samples[0]["landmarks_vertical"]).size

        # 7)preprocessing for the images, Transformation- to make images same size,with 1 channel block and tensor
        assert isinstance(
            img_size, int
        ), f"img_size must be an int, got {img_size} ({type(img_size)})"
        assert img_size >= 1, f"img_size must be >= 1, got {img_size}"
        self.img_channels = 1
        self.img_size = img_size
        self.img_shape = (1, self.img_size, self.img_size)
        self.images_transforms = T.Compose(
            [
                T.Resize(size=self.img_size),
                T.Grayscale(num_output_channels=1),
                T.ToTensor(),
            ]
        )

    #returns number of samples
    def __len__(self):
        return len(self.samples)

    #1!! loading two csv with raw files,read them, delete useless columns, merge it to one dataframe
    @staticmethod
    def load_raw_landmarks(csv_horizontal_path, csv_vertical_path):
        columns_to_drop = ["image_path"]
        # loads the viewpoints using polars, which is way faster than pandas
        df_landmarks_horizontal = pl.read_csv(csv_horizontal_path).drop(columns_to_drop)
        df_landmarks_vertical = pl.read_csv(csv_vertical_path).drop(columns_to_drop)
        assert (
            df_landmarks_horizontal.shape == df_landmarks_vertical.shape
        ), f"df_landmarks_horizontal.shape != df_landmarks_vertical.shape"
        # concatenate the two dataframes. the 'device' column keeps track of which landmarks come from which device
        df_landmarks = pl.concat(
            [df_landmarks_horizontal, df_landmarks_vertical], how="vertical"
        )
        assert tuple(df_landmarks.shape) == (
            df_landmarks_horizontal.shape[0] + df_landmarks_vertical.shape[0],
            df_landmarks_horizontal.shape[1],
        ), f"{df_landmarks.shape} != [{df_landmarks_horizontal.shape[0] + df_landmarks_vertical.shape[0]}, {df_landmarks_horizontal.shape[1]}]"
        # and back to pandas
        df_landmarks = df_landmarks.to_pandas(use_pyarrow_extension_array=False)
        return df_landmarks

    @staticmethod
    def load_preprocessed_landmarks(csv_path):
        # loads the viewpoints using polars, which is way faster than pandas
        df = pl.read_csv(csv_path).to_pandas(use_pyarrow_extension_array=False)
        # builds the dictionary
        samples = []
        for row in tqdm(
            pl.from_pandas(df).iter_rows(named=True),
            desc="Building the json",
            total=len(df),
        ):
            samples.append(
                {
                    "frame_id": row["frame_id"],
                    "subject_id": row["subject_id"],
                    "which_hand": row["which_hand"],
                    "pose": row["pose"],
                    "landmarks_horizontal": [
                        row[col] for col in df.columns if col.endswith("_horizontal")
                    ],
                    "landmarks_vertical": [
                        row[col] for col in df.columns if col.endswith("_vertical")
                    ],
                }
            )
        return df

    @staticmethod
    # 2 fill_nans() is needed to remove missing values NaN in CSV files,and fill it with mean
    # mean chosen because it's fast, simple and saves the trend of the data.
    def fill_nans(df, landmarks_columns_indices):
        cols_with_nans = df[df.columns[df.isna().any()]].columns #find columns with Nan missing values
        for col in cols_with_nans:
            mean = df.loc[:, col].mean()        # Calculate the mean for the column
            assert not np.isnan(mean), f"mean is nan for {col}"
            df.loc[:, col] = df.loc[:, col].fillna(mean)        # Fill missing values Nan to  mean
            assert not df.loc[:, col].isnull().values.any(), f"there are nans in {col}"
        assert not df.isnull().values.any(), f"there are nans"
        return df


    @staticmethod
    # 3 Preprocessing is applied to the raw hand landmark coordinates to prepare them for model training.
    # This includes:
    # 1. Standardization: Each feature is transformed to have zero mean and unit variance.
    #    This eliminates scale differences between different coordinate dimensions.
    # 2. Normalization: The standardized values are then scaled to the [-1, 1] range.
    #    This helps stabilize and speed up neural network training, preventing gradient issues.
    # 3. Horizontal and vertical views (from both Leap devices) are merged into a single row
    #    using matching metadata (frame_id, subject_id, pose, hand). This gives a complete
    #    multi-view representation of each sample.
    # These steps ensure consistent, compact, and model-friendly input data.
    def preprocess_landmarks(df, landmarks_columns_indices):
        #df - Dataframe with raw coordinates
        # We collect lists of all unique values by 4 columns:
        subject_ids, hands, poses, devices = [
            df[col].unique().tolist()
            for col in ["subject_id", "which_hand", "pose", "device"]
        ]
        df_values = df.values # Convert our dataframe to numpy array in order to work faster

        # We generate all possible combinations from four lists and iterate over them.
        for subject_id, hand, pose, device in tqdm(
            list(itertools.product(subject_ids, hands, poses, devices)),
            desc="Preprocessing data",
        ):
            # builds a mask of the rows that match the current subject, hand, pose, and device
            mask = (
                (df["subject_id"].values == subject_id)
                & (df["which_hand"].values == hand)
                & (df["pose"].values == pose)
                & (df["device"].values == device)
            )
            mask_indices = np.where(mask)[0]
            # mask_indices = mask[mask].index

            #We select from df_values rows by mask_indices and only the required columns .
            # Then convert to float32 type.
            data = df_values[np.ix_(mask_indices, landmarks_columns_indices)].astype(
                np.float32
            )
            # data = df.iloc[mask_indices, landmarks_columns_indices]

            # standardize to zero mean and unit variance
            means, stds = data.mean(axis=0), data.std(axis=0)
            standardized_data = (data - means) / (stds + 1e-7)

            # normalize values between -1 and 1
            mins, maxs = standardized_data.min(axis=0), standardized_data.max(axis=0)
            normalized_data = (
                2 * (standardized_data - mins) / ((maxs - mins) - 1 + 1e-7)
            )
            assert not np.isnan(normalized_data).any(), f"there are nans in {subject_id}, {hand}, {pose}, {device}"

            # assign the new data
            # df.iloc[mask_indices, landmarks_columns_indices] = normalized_data
            df_values[np.ix_(mask_indices, landmarks_columns_indices)] = normalized_data

        df_prep = pd.DataFrame(df_values, columns=df.columns)

        # splits the df into horizontal and vertical ones, based on the device used
        df_horizontal = df_prep[df_prep["device"] == "Horizontal"]
        df_vertical = df_prep[df_prep["device"] == "Vertical"]
        assert (
            df_horizontal.shape == df_vertical.shape
        ), f"{df_horizontal.shape} != {df_vertical.shape}"

        # merge the two dataframes in a single one
        id_cols = ["frame_id", "subject_id", "which_hand", "pose"]
        df = pd.merge(
            left=df_horizontal,
            right=df_vertical,
            how="inner",
            on=id_cols,
            suffixes=("_horizontal", "_vertical"),
        )
        assert (
            df.shape[0] == df_horizontal.shape[0]
        ), f"{df.shape} != {df_horizontal.shape}"
        assert all(
            [col in df.columns for col in id_cols]
        ), f"{id_cols} not in {df.columns}"
        df = df.reset_index().drop(
            columns=[
                col
                for col in df.columns
                if col.startswith("device") or col.startswith("pose_index")
            ]
        )

        return df

    #4 In result example:
    #_preprocessed_landmarks/
    #001/
    # Right_Hand/
    # OpenPalm/
    #Horizontal/
    #landmarks/
    # 001.npy
    @staticmethod
    def save_landmarks_data_on_disk(df, path):
        #now df - preprocessed landmarks with columns horizontal and vertical,path for npy,
        # each row - 1 example(frame_id,subject_id,pose,coordinates)

        for row in tqdm(
            pl.from_pandas(df).iter_rows(named=True),
            desc=f"Saving preprocessed landmarks to {path}",
            total=len(df),
        ):
            # parses all the metas
            frame_id, subject_id, hand, pose = [
                str(row[col])
                for col in ["frame_id", "subject_id", "which_hand", "pose"]
            ]
            landmarks_path = join(path, subject_id.zfill(3), hand, pose)
            # eventually creates the folder
            for device in ["Horizontal", "Vertical"]:
                # retrieves the landmarks from the big dataframe
                arr_landmarks = np.asarray(
                    [
                        float(row[col])
                        for col in df.columns
                        if col.endswith(f"_{device.lower()}")
                    ]
                ).astype(np.float32)
                # saves the landmarks to disk
                landmarks_per_device_path = join(landmarks_path, device, "landmarks")
                if not isdir(landmarks_per_device_path):
                    os.makedirs(landmarks_per_device_path)
                np.save(
                    join(landmarks_per_device_path, f"{frame_id.zfill(3)}.npy"),
                    arr_landmarks,
                )

# 5!!This method builds the full list of valid samples in the dataset.
# It links the corresponding preprocessed landmark file .npy and matching jpg img from both Horizontal and Vertical .
# Each sample is stored as a dictionary and added to self.samples for later loading.
    @staticmethod
    def parse_samples(dataset_path, preprocessed_landmarks_path, poses_dict=None):
        #list where everything will be saved
        samples = []
        #get root folder 001 or 002
        subject_ids = [f for f in listdir(dataset_path) if isdir(join(dataset_path, f))]
        #get left/right hand
        hands = ["Left_Hand"]
        #get exact pose
        poses = listdir(join(dataset_path, subject_ids[0], hands[0]))
        #extract exact frame id like if from 001.jpg make it 001
        frame_ids = [
            filename.split("_")[0].zfill(3)
            for filename in listdir(
                join(
                    dataset_path,
                    subject_ids[0],
                    hands[0],
                    poses[0],
                    "Horizontal",
                    "images",
                )
            )
        ]
        #Generate all possible combinations subject,hand,pose
        for subject_id, hand, pose, frame_id in tqdm(
            list(itertools.product(subject_ids, hands, poses, frame_ids)),
            desc=f"Parsing samples",
        ):
            # parses the sample,thereby creating dictionary and it will be one element called SAMPLE
            sample = {
                "subject_id": subject_id,
                "hand": hand,
                "pose": pose,
            }
            #add label rock->9, if pose none found =>error
            if poses_dict is not None:
                if pose not in poses_dict:
                    raise BaseException(
                        f"Unrecognized pose '{pose}'. Poses are: {list(poses_dict.keys())}"
                    )
                sample["label"] = poses_dict[pose]
            # !!!! for checking existing files
            missing_files = False

            #Upload Landmarks
            for device in ["Horizontal", "Vertical"]:
                # parses the landmarks
                # sample[f"landmarks_{device.lower()}"] = join(
                #     preprocessed_landmarks_path,
                #     subject_id,
                #     hand,
                #     pose,
                #     device,
                #     "landmarks",
                #     f"{frame_id}.npy",

                #!!!!!parse landmark 2
                landmark_path = join(
                    preprocessed_landmarks_path,
                    subject_id,
                    hand,
                    pose,
                    device,
                    "landmarks",
                    f"{frame_id}.npy",
                )
                if not exists(landmark_path):
                    print(f"[SKIP] Missing landmark file: {landmark_path}")
                    missing_files = True
                    break  # if landmark  doesn't exist, go through from this sample
                sample[f"landmarks_{device.lower()}"] = landmark_path

                # assert exists(
                #     sample[f"landmarks_{device.lower()}"]
                # ), f"{sample[f'landmarks_{device.lower()}']} does not exist"

                # parses the images
                for direction in ["left", "right"]:
                    # sample[f"image_{device.lower()}_{direction}"] = join(
                    #     dataset_path,
                    #     subject_id,
                    #     hand,
                    #     pose,
                    #     device,
                    #     "images",
                    #     f"{frame_id}_{direction}.jpg",)
                    #!!!!!!!!!
                    image_path = join(
                        dataset_path,
                        subject_id,
                        hand,
                        pose,
                        device,
                        "images",
                        f"{frame_id}_{direction}.jpg",
                    )
                    #!!! if image doesn't exist we skip this sample
                    if not exists(image_path):
                        missing_files = True
                        break
                    sample[f"image_{device.lower()}_{direction}"] = image_path

            #         assert exists(
            #             sample[f"image_{device.lower()}_{direction}"]
            #         ), f"{sample[f'image_{device.lower()}_{direction}']} does not exist"
            if missing_files:
                continue
            #saving everything, in result Each sample is a dictionary with full information about the example
            samples.append(sample)
        return samples

# 7 Returns a dictionary mapping each subject ID to a list of sample indices.
    # This allows grouping dataset entries by subject, which is useful for:
    # - subject-based train/test splits
    # - analyzing amount of data per subject
    # - extracting or visualizing subject-specific data

    def get_indices_per_subject(self):
        indices_per_subject = {}
        for i_sample, sample in enumerate(self.samples):
            subject_id = sample["subject_id"]
            if subject_id not in indices_per_subject:
                indices_per_subject[subject_id] = []
            indices_per_subject[subject_id].append(i_sample)
        return indices_per_subject

    # 6 Now when we have full list of samples, we need format that are valid for model -> Tensor.
    # But The model works only with Tensor, which means both that we have in our arsenal i.e images and coordinates
    #  need to be converted to Tensor
    def __getitem__(self, idx):
        sample = deepcopy(self.samples[idx])
        for key in sample:
            if key.startswith("image"):
                if key.endswith("left") and self.images_needed == "right":
                    continue
                elif key.endswith("right") and self.images_needed == "left":
                    continue
                sample[key] = self.images_transforms(Image.open(sample[key]))
            elif key.startswith("landmarks"):
                sample[key] = torch.from_numpy(np.load(sample[key], allow_pickle=True)).float()
        return sample



if __name__ == "__main__":
    dataset = HandPoseDataset(dataset_path="Multiview_Leap2_Hand_Pose_Dataset")
    # dataset = Subset(dataset, indices=list(range(10000)))
    for k, v in dataset[0].items():
        if isinstance(v, torch.Tensor):
            print(
                f"key {k} with shape {tuple(v.shape)} has: min {v.min()}, max {v.max()}, mean {v.mean()}, std {v.std()}"
            )
    print(len(dataset))