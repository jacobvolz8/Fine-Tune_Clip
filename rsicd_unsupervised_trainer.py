import open_clip
import torch

from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from rsicd_dataset import RSICDDataset

F = torch.nn.functional

class RSICDUnsupervisedTrainer:
	def __init__(self, model_name, optimizer, model=None, batch_size=64, learning_rate=1e-4, train_split=0.8, temperature=1.0):
		
		self.learning_rate = learning_rate
		self.batch_size = batch_size
		self.temperature = temperature
		
		self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

		#TODO: change train/val preprocess?!?!
		clip, self.preprocess, self.val_preprocess = open_clip.create_model_and_transforms(model_name, pretrained='laion2b_s34b_b79k')
		
		if model:
			self.model = model
		else:
			self.model = clip

		self.model.to(self.device)

		self.optimizer = optimizer(self.model.parameters(), 
								   lr=learning_rate)
		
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
							   split='train',
							   transform=self.preprocess,
							   augment_transforms=trans)

		self.tokenizer = open_clip.get_tokenizer(model_name)

		train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_split, 1. - train_split])

		self.train_loader = DataLoader(train_dataset,
								  	   batch_size=batch_size,
								  	   shuffle=True)
		
		self.test_loader = DataLoader(test_dataset,
						 			  batch_size=batch_size,
						 			  shuffle=True)


	def similarity(self, u, v):
		# return torch.dot(u, v) / (torch.linalg.vector_norm(u) * torch.linalg.vector_norm(v))
		return F.cosine_similarity(u, v, dim=0)

	def contrastive_loss(self, xi, xj, temperature=1.0):
		# Compute the similarity matrix for the entire batch
		x = torch.concat((xi, xj))
		N = xi.shape[0]

		similarity_matrix = torch.exp(F.cosine_similarity(x.unsqueeze(0), x.unsqueeze(1), dim=-1) / temperature)

		diag_mask = ~torch.eye(similarity_matrix.size(0), dtype=bool, device=similarity_matrix.device)
		similarity_matrix = similarity_matrix * diag_mask

		loss = torch.tensor([0]).to(self.device)
		for row in range(N):
			nominator = similarity_matrix[row, row+N]
			denominator = sum(similarity_matrix[row,:])
			loss = loss - torch.log(nominator / denominator)

		return loss / (2*N)

	def train(self, epochs=10, epoch_validation=False):
		print("Beginning unsupervised training...")

		self.model.train()
		
		for epoch in range(epochs):

			epoch_loss = []

			for batch_i, batch_samples in enumerate(self.train_loader):

				aug_images = batch_samples["augmentations"].to(self.device)

				xi = aug_images[:,0]
				xj = aug_images[:,1]

				xi = self.model.encode_image(xi)
				xj = self.model.encode_image(xj)

				batch_loss = self.contrastive_loss(xi, xj, self.temperature)

				self.optimizer.zero_grad()
				batch_loss.backward()
				self.optimizer.step()
				epoch_loss.append(batch_loss)

				if batch_i % 4 == 1:
					print(".", end='', flush=True)	

			avg_loss = sum(epoch_loss) / len(epoch_loss)

			print(f" Epoch: {epoch} - Loss: {avg_loss.item():.2f}", end='')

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

			for batch_i, batch_samples in enumerate(self.test_loader):

				aug_images = batch_samples["augmentations"].to(self.device)

				xi = aug_images[:,0]
				xj = aug_images[:,1]

				xi = self.model.encode_image(xi)
				xj = self.model.encode_image(xj)

				batch_loss = self.contrastive_loss(xi, xj, self.temperature)
				losses.append(batch_loss)

			avg_loss = sum(losses) / len(losses) # very nice

			print(f"Evaluation loss: {avg_loss.item():.2f}")