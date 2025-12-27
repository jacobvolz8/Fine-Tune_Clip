import open_clip
import torch

from torch.utils.data import DataLoader

from rsicd_dataset import RSICDDataset

F = torch.nn.functional


class RSICDTrainer:
	def __init__(self, model_name, optimizer, batch_size=64, learning_rate=1e-4, train_split=0.8):
		self.learning_rate = learning_rate
		self.batch_size = batch_size
		
		self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

		self.model, self.preprocess, self.val_preprocess = open_clip.create_model_and_transforms(model_name, pretrained='laion2b_s34b_b79k')
		self.model.to(self.device)

		self.optimizer = optimizer(self.model.parameters(), 
								   lr=learning_rate)

		dataset = RSICDDataset(json_path="data/dataset_rsicd.json",
							   img_dir="data/rsicd_images",
							   split='val',
							   transform=self.preprocess)

		self.tokenizer = open_clip.get_tokenizer(model_name)

		train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_split, 1. - train_split])

		self.train_loader = DataLoader(train_dataset,
								  	   batch_size=batch_size,
								  	   shuffle=True)
		
		self.test_loader = DataLoader(test_dataset,
						 			  batch_size=batch_size,
						 			  shuffle=True)


	def train(self, epochs=10, epoch_validation=False):
		print("Beginning training...")

		self.model.train()

		for epoch in range(epochs):

			epoch_loss = []
			total = 0
			correct = 0

			for batch_i, batch_samples in enumerate(self.train_loader):

				images = batch_samples['image'].to(self.device)
				text = batch_samples['sentence']

				processed_image = images.to(self.device)
				processed_text = self.tokenizer(text).to(self.device)

				image_features = self.model.encode_image(processed_image)
				text_features = self.model.encode_text(processed_text)

				image_features = image_features / image_features.norm(dim=-1, keepdim=True)
				text_features = text_features / text_features.norm(dim=-1, keepdim=True)

				logit_scale = self.model.logit_scale.exp()
				logits_per_image = logit_scale * image_features @ text_features.T

				labels = torch.arange(images.shape[0], device=self.device)

				self.optimizer.zero_grad()

				loss = (F.cross_entropy(logits_per_image, labels) + F.cross_entropy(logits_per_image.T, labels)) / 2

				loss.backward()
				self.optimizer.step()

				epoch_loss.append(loss)
				
				pred_labels = logits_per_image.argmax(dim=1)
				correct += (pred_labels == labels).sum().item()  # Count correct predictions in this batch
				total += images.shape[0]

				print(".", end='', flush=True)

			avg_loss = sum(epoch_loss) / len(epoch_loss) # very nice
			accuracy = correct / total

			print(f" Epoch: {epoch} - Loss: {avg_loss:.2f} - Training Accuracy: {accuracy * 100:.2f} %", end='')

			if epoch_validation:
				print(" - ", end='')
				self.test()
				self.model.train()
			else:
				print("")

		return self.model


	@torch.inference_mode()
	def test(self):

		self.model.eval()

		with torch.inference_mode():
			losses = []
			total = 0
			correct = 0

			for batch_samples in self.test_loader:

				images = batch_samples['image'].to(self.device)
				text = batch_samples['sentence']

				processed_image = images.to(self.device)
				processed_text = self.tokenizer(text).to(self.device)

				image_features = self.model.encode_image(processed_image)
				text_features = self.model.encode_text(processed_text)

				image_features = image_features / image_features.norm(dim=-1, keepdim=True)
				text_features = text_features / text_features.norm(dim=-1, keepdim=True)

				logit_scale = self.model.logit_scale.exp()
				logits_per_image = logit_scale * image_features @ text_features.T

				labels = torch.arange(images.shape[0], device=self.device)

				loss = (F.cross_entropy(logits_per_image, labels) + F.cross_entropy(logits_per_image.T, labels)) / 2
				
				losses.append(loss)

				pred_labels = logits_per_image.argmax(dim=1)
				correct += (pred_labels == labels).sum().item()  # Count correct predictions in this batch
				total += images.shape[0]

			avg_loss = sum(losses) / len(losses) # very nice
			accuracy = correct / total

			print(f"Evaluation loss: {avg_loss:.2f} - Evaluation Accuracy: {accuracy * 100:.2f} %")