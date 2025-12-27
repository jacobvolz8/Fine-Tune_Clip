import json
import os
import random
from matplotlib import pyplot as plt
import numpy as np
import open_clip
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms

class RSICDDataset(Dataset):
    def __init__(self, json_path, img_dir, split, transform=None, category_dir=None, augment_transforms=None):
        self.json_data = json.load(open(json_path))
        self.img_dir = img_dir
        self.transform = transform
        self.augment_transforms = augment_transforms

        if not self.json_data:
            print("Failed to load json file: " + json_path)

        samples = [e for e in self.json_data['images'] if e['split'] == split]
        self.entries = []

        categories = {}
        self.category_list = []

        if category_dir is not None:

            for file in os.listdir(category_dir):

                if file.endswith('.txt'):
                    category = file.rsplit('.', maxsplit=1)[0].lower()

                    if category not in self.category_list:
                        self.category_list.append(category)

                    file_path = os.path.join(category_dir, file)
                    with open(file_path, 'r') as f:
                        for line in f:
                            image_name = line.strip()
                            
                            if image_name:
                                categories[image_name] = category

        for e in samples:
            filename = e['filename']
            sentences = [o['raw'] for o in e['sentences']]

            category = ""

            if category_dir is not None:
                category = categories[filename]

            self.entries.append((filename, sentences, category))


    def __len__(self):
        return len(self.entries)
    

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_path = os.path.join(self.img_dir, self.entries[idx][0])
        image = Image.open(img_path)

        if self.transform:
            image = self.transform(image)

        sentence_idx = random.randint(0, len(self.entries[idx][1]) - 1)

        sentence = self.entries[idx][1][sentence_idx]
        category = self.entries[idx][2]

        augmentations = torch.tensor([])

        if self.augment_transforms:
            augmentations = []

            original_size = image.size()[1:]

            # print(f"original siez: {original_size}")

            transforms_to_apply = self.augment_transforms.copy()
            random.shuffle(transforms_to_apply)

            num_transforms = min(len(self.augment_transforms), 2)
            #num_transforms = len(self.augment_transforms)
            transforms_to_apply = transforms_to_apply[:num_transforms]

            for aug in transforms_to_apply:
                aug_img = aug(image)
                aug_img = transforms.Resize(original_size)(aug_img)
                augmentations.append(aug_img)

            augmentations = torch.stack(augmentations)
            
        return {'image': image, 'sentence': sentence, 'category': category, "augmentations": augmentations}


if __name__ == "__main__":
    # model_name = 'ViT-B-32'
    # _, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained='laion2b_s34b_b79k')

    trans = [
            transforms.Lambda(lambda x: x),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.RandomVerticalFlip(p=1.0),
            transforms.RandomRotation(degrees=30),
            transforms.ColorJitter(brightness=0.9),
            transforms.ColorJitter(contrast=0.9),
            transforms.ColorJitter(saturation=0.9),
            transforms.ColorJitter(hue=0.3),
            transforms.GaussianBlur(kernel_size=(9, 9)),
            transforms.RandomGrayscale(p=1.0),
            transforms.RandomCrop(100),
            transforms.RandomCrop(150),
            transforms.RandomCrop(200),
            transforms.Compose([transforms.RandomRotation(degrees=90), transforms.CenterCrop(150)]),
            transforms.Compose([transforms.RandomRotation(degrees=180), transforms.CenterCrop(150)]),
            transforms.Compose([transforms.RandomRotation(degrees=360), transforms.CenterCrop(150)]),
            ]

    dataset = RSICDDataset(json_path="data/dataset_rsicd.json",
                           img_dir="data/rsicd_images",
                           split="train",
                           transform=transforms.ToTensor(),
                           augment_transforms = trans)
    
    print(len(dataset.entries))
    print(dataset.entries[0])

    # for entry in dataset.entries:
    #     print(entry[0])

    #     for s in entry[1]:
    #         print(s)
    
    dataloader = DataLoader(dataset, 
                            batch_size=4,
                            shuffle=True)
    
    sample = dataset.__getitem__(1)
    img = sample['image']
    augmentations = sample["augmentations"]
    to_pil = transforms.ToPILImage()

    if augmentations is None:
        print("No augmentations available.")
    else:
        plt.figure(figsize=(15, 5))
        for idx, aug_img in enumerate(augmentations):
            # If the augmented image is a tensor, convert it to PIL
            if isinstance(aug_img, torch.Tensor):
                #aug_img = to_pil(aug_img)
                # Convert to NumPy array
                np_img = aug_img.permute(1, 2, 0).numpy()
                np.moveaxis(np_img, [0, 1, 2], [1, 2, 0])

                plt.subplot(3, 6, idx + 1)
                plt.imshow(np_img)
                plt.title(f"Augmentation {idx}")
                plt.axis('off')

        #aug_img = to_pil(img)
        np_img = img.permute(1, 2, 0).numpy() 
        np.moveaxis(np_img, [0, 1, 2], [1, 2, 0])
        plt.subplot(3, 6, len(augmentations)+1)
        plt.imshow(np_img)
        plt.title(f"OG")
        plt.axis('off')
        plt.tight_layout()
        plt.show()

    
    # sample = dataset.__getitem__(0)
    # augmentations = sample["augmentations"]

    # plt.figure(figsize=(15, 5))

    # for idx, aug_img in enumerate(augmentations):
    #     np_img = np.array(aug_img)
    #     plt.subplot(2, 5, idx + 1)  # Adjust rows and columns as needed
    #     plt.imshow(np_img)
    #     plt.title(f"Augmentation {idx}")
    #     plt.axis('off')
    #     plt.tight_layout()
    #     plt.show()