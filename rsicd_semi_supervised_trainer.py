import numpy as np
import open_clip
import torch

from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from rsicd_dataset import RSICDDataset
from rsicd_tester import compute_f1_score

F = torch.nn.functional

class RSICDSemiSupervisedTrainer:
    def __init__(self, model_name, optimizer, model=None, batch_size=64, learning_rate=1e-4, train_split=0.8, temperature=1.0, sup_mix=0.25, alpha=1.0, beta=1.0, weight_decay=1e-5, alpha_boost=(0.4, 0.6)):
        
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.temperature = temperature
        self.supervised_batch_size = max(1, int(batch_size * sup_mix))
        self.unsupervised_batch_size = max(1, batch_size - self.supervised_batch_size)
        self.alpha = alpha
        self.beta = beta
        self.current_epoch = 0
        self.alpha_boost = alpha_boost
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        clip, self.train_preprocess, self.val_preprocess = open_clip.create_model_and_transforms(model_name, pretrained='laion2b_s34b_b79k')
        
        if model:
            self.model = model
        else:
            self.model = clip

        self.model.to(self.device)

        self.optimizer = optimizer(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        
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

        self.tokenizer = open_clip.get_tokenizer(model_name)

        # Unsupervised dataset (train)
        dataset_unsup = RSICDDataset(json_path="data/dataset_rsicd.json",
                                img_dir="data/rsicd_images",
                                split='train',
                                transform=self.val_preprocess,
                                augment_transforms=trans)

        train_unsup_dataset, test_unsup_dataset = torch.utils.data.random_split(dataset_unsup, [train_split, 1. - train_split])

        self.train_unsup_loader = DataLoader(train_unsup_dataset,
                                             batch_size=self.unsupervised_batch_size,
                                             shuffle=True)
        
        self.test_unsup_loader = DataLoader(test_unsup_dataset,
                                            batch_size=self.unsupervised_batch_size,
                                            shuffle=True)
        
        # Supervised (val)
        dataset_sup = RSICDDataset(json_path="data/dataset_rsicd.json",
                                   img_dir="data/rsicd_images",
                                   split='val',
                                   transform=self.train_preprocess)
        
        train_sup_dataset, test_sup_dataset = torch.utils.data.random_split(dataset_sup, [train_split, 1. - train_split])

        self.train_sup_loader = DataLoader(train_sup_dataset,
                                           batch_size=self.supervised_batch_size,
                                           shuffle=True)
        
        self.test_sup_loader = DataLoader(test_sup_dataset,
                                          batch_size=self.supervised_batch_size,
                                          shuffle=True)

        self.acc_ma_list = []
        self.acc_ma_max = 0.
        self.f1_ma_list = []
        self.f1_ma_max = 0.


    def contrastive_loss(self, xi, xj, temperature=1.0):
        x = torch.concat((xi, xj)).to(self.device)
        N = xi.shape[0]

        similarity_matrix = torch.exp(F.cosine_similarity(x.unsqueeze(0), x.unsqueeze(1), dim=-1) / temperature).to(self.device)

        diag_mask = ~torch.eye(similarity_matrix.size(0), dtype=bool, device=similarity_matrix.device).to(self.device)
        similarity_matrix = similarity_matrix * diag_mask

        loss = torch.tensor([0]).to(self.device)

        for row in range(N):
            nominator = similarity_matrix[row, row+N]
            denominator = sum(similarity_matrix[row,:])
            loss = loss - torch.log(nominator / denominator)

        return loss / (2*N)


    def train(self, epochs=10, epoch_validation=False, ma_num=5, model_save_path='models/open_clip_model_weights.pth'):
        self.model.train()
        
        alpha_boost = np.linspace(self.alpha_boost[0], self.alpha_boost[1], epochs) #unsupervised early, then supervised
        for epoch in range(epochs):

            epoch_loss = []

            for batch_i, (sup_batch, unsup_batch) in enumerate(zip(self.train_sup_loader, self.train_unsup_loader)):
                unsupervised_loss = self.unsupervised_loss(unsup_batch)
                supervised_loss = self.supervised_loss(sup_batch)

                alpha, beta = self.alpha_beta_scaling(supervised_loss, unsupervised_loss, alpha_boost[epoch])

                batch_loss = alpha * supervised_loss + beta * unsupervised_loss
                
                self.optimizer.zero_grad()
                batch_loss.backward()
                self.optimizer.step()
                epoch_loss.append(batch_loss)

                if batch_i % 4 == 1:
                    print(".", end='', flush=True)	

            avg_loss = sum(epoch_loss) / len(epoch_loss)

            print(f" Epoch: {self.current_epoch} - Train Loss: {avg_loss.item():.2f}", end='')

            if epoch_validation:
                print(" - ", end='')
                _, _, _, f1 = self.validate()

                if len(self.f1_ma_list) >= ma_num:
                    self.f1_ma_list.pop(0)

                self.f1_ma_list.append(f1)
                f1_ma = sum(self.f1_ma_list) / len(self.f1_ma_list)

                if (len(self.f1_ma_list) == ma_num and f1_ma > self.f1_ma_max):
                    self.f1_ma_max = f1_ma
                    #print(f" - Saved (MA: {self.f1_ma_max:.4f})", end="")
                    #torch.save(self.model.state_dict(), model_save_path)

                self.model.train()

            print("")
            self.current_epoch += 1

        return self.model


    @torch.inference_mode()
    def validate(self):
        self.model.eval()

        all_preds_sup = []
        all_targets_sup = []
        all_preds_unsup = []
        all_targets_unsup = []

        unsup_losses = []
        sup_losses = []
        total = 0
        correct = 0

        for (sup_batch, unsup_batch) in zip(self.test_sup_loader, self.test_unsup_loader):
            # Unsupervised loss + preds
            unsup_loss, preds_unsup, targets_unsup = self.unsupervised_loss(unsup_batch, return_preds=True)
            unsup_losses.append(unsup_loss)
            all_preds_unsup.extend(preds_unsup)
            all_targets_unsup.extend(targets_unsup)

            # Supervised loss + preds
            sup_loss, correct_batch, total_batch, preds_sup, targets_sup = self.supervised_loss(sup_batch, acc=True, return_preds=True)
            sup_losses.append(sup_loss)
            all_preds_sup.extend(preds_sup)
            all_targets_sup.extend(targets_sup)

            correct += correct_batch
            total += total_batch

        avg_unsup_loss = sum(unsup_losses) / len(unsup_losses)
        avg_sup_loss = sum(sup_losses) / len(sup_losses)
        accuracy = correct / total

        # Combine
        all_preds_combined = all_preds_sup + all_preds_unsup
        all_targets_combined = all_targets_sup + all_targets_unsup

        # F1 scores
        f1_sup = compute_f1_score(all_targets_sup, all_preds_sup, average='weighted')
        f1_unsup = compute_f1_score(all_targets_unsup, all_preds_unsup, average='weighted')
        f1_combined = compute_f1_score(all_targets_combined, all_preds_combined, average='weighted')

        print(f"Eval Loss: Un-Super: {avg_unsup_loss.item():.2f}, Super: {avg_sup_loss.item():.2f} - ", end="")
        print(f"F1: Un-Super: {f1_unsup:.4f}, Super: {f1_sup:.4f}, Combined: {f1_combined:.4f}, Acc: {accuracy * 100:.2f} %", end="")

        return avg_sup_loss, avg_unsup_loss, accuracy, f1_combined


    def unsupervised_loss(self, batch_samples, return_preds=False):
        aug_images = batch_samples["augmentations"].to(self.device)

        xi = aug_images[:, 0]
        xj = aug_images[:, 1]

        xi = self.model.encode_image(xi).to(self.device)
        xj = self.model.encode_image(xj).to(self.device)

        xi = xi / xi.norm(dim=-1, keepdim=True)
        xj = xj / xj.norm(dim=-1, keepdim=True)

        loss = self.contrastive_loss(xi, xj, self.temperature)

        if return_preds:
            # Pseudo-labeling based on similarity (argmax over cosine similarities)
            sim_matrix = xi @ xj.T
            preds = sim_matrix.argmax(dim=1).tolist()
            targets = list(range(len(preds)))  # ground truth assumes xi[i] matches xj[i]
            return loss, preds, targets

        return loss
    

    def supervised_loss(self, batch_samples, acc=False, return_preds=False):
        images = batch_samples['image'].to(self.device)
        text = batch_samples['sentence']

        processed_text = self.tokenizer(text).to(self.device)

        image_features = self.model.encode_image(images).to(self.device)
        text_features = self.model.encode_text(processed_text).to(self.device)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logit_scale = self.model.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.T

        labels = torch.arange(images.shape[0], device=self.device)
        loss = (F.cross_entropy(logits_per_image, labels) + F.cross_entropy(logits_per_image.T, labels)) / 2

        pred_labels = logits_per_image.argmax(dim=1)

        correct = (pred_labels == labels).sum().item()
        total = images.shape[0]

        if return_preds:
            return loss, correct, total, pred_labels.tolist(), labels.tolist()
        elif acc:
            return loss, correct, total
        else:
            return loss


    def alpha_beta_scaling(self, supervised_loss, unsupervised_loss, boost):
        # If no supervised loss, use no scaling
        scale = unsupervised_loss.item() / supervised_loss.item() if supervised_loss.item() != 0 else 1
        scaled_alpha = self.alpha * scale
        scaled_alpha = scaled_alpha * boost
        scaled_beta = self.beta * (1 - boost)

        weight_sum = scaled_alpha + scaled_beta

        scaled_alpha = scaled_alpha / weight_sum
        scaled_beta = scaled_beta / weight_sum

        return scaled_alpha, scaled_beta
