import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class LeaderboardDataset(Dataset):
    def __init__(self, img_dir, label_file, transform=None):
        self.img_dir = img_dir
        self.transform = transform

        self.entries = []

        for file in os.listdir(img_dir):
            if file.endswith('.jpg'):
                self.entries.append(file)

        labels_file = open(label_file)

        if not labels_file:
            print("Failed to open labels file!")
            return
        
        self.category_list = []

        for line in labels_file:
            self.category_list += [s.strip() for s in line.split(",")]


    def __len__(self):
        return len(self.entries)
    

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_path = os.path.join(self.img_dir, self.entries[idx])
        image = Image.open(img_path)

        if self.transform:
            image = self.transform(image)

        return {'image': image, "image_name": self.entries[idx]}


if __name__ == "__main__":
    dataset = LeaderboardDataset("data/data4leaderboard", 
                                 label_file="data/leaderboard_labels.txt")
    
    for c in dataset.category_list:
        print(c)

    print(dataset.entries[10])

    dataloader = DataLoader(dataset, 
                            batch_size=4,
                            shuffle=True)
    
    for d in dataloader:
        print(d)
    
