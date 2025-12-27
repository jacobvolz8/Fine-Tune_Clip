import os
import torch
import open_clip

from leaderboard_dataset import LeaderboardDataset
from torch.utils.data import DataLoader
F = torch.nn.functional

class LeaderboardTester:
	def __init__(self, model, preprocess, output_path="data/predictions.txt", templates=None):
		if templates is None:
			templates = [ "A satellite image of {}" ]

		self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

		self.model = model
		self.model.to(self.device)
		self.templates = templates
		self.preprocess = preprocess
		self.output_path = output_path

		self.tokenizer = open_clip.get_tokenizer('ViT-B-32')

		dataset = LeaderboardDataset(img_dir="data/data4leaderboard",
		   						     label_file="data/leaderboard_labels.txt",
									 transform=self.preprocess)

		self.categories = dataset.category_list
		self.loader = DataLoader(dataset,
						   		 batch_size=2)


	@torch.inference_mode()
	def test(self):

		print("Beginning testing...")

		self.model.eval()

		with torch.inference_mode():
			total = 0

			labelspace = []
			label = {}

			for template in self.templates:
				for c in self.categories:
					sentence = template.format(c)
					labelspace.append(sentence)
					label[sentence] = c

			processed_text = self.tokenizer(labelspace).to(self.device)

			os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
			file_out = open(self.output_path, "w")

			for batch_samples in self.loader:

				images = batch_samples['image'].to(self.device)
				
				processed_image = images.to(self.device)

				image_features = self.model.encode_image(processed_image)
				text_features = self.model.encode_text(processed_text)

				image_features = image_features / image_features.norm(dim=-1, keepdim=True)
				text_features = text_features / text_features.norm(dim=-1, keepdim=True)

				logit_scale = self.model.logit_scale.exp()
				logits_per_image = logit_scale * image_features @ text_features.T

				if total % 10 == 1:
					print(".", end='', flush=True)

				pred_sentence = list(logits_per_image.argmax(dim=1))

				for i in range(len(images)):
					pred_category = label[labelspace[pred_sentence[i]]]
					image_name = batch_samples["image_name"][i]

					file_out.write(f"{image_name} {pred_category}\n")

				total += 1
			
			file_out.close()