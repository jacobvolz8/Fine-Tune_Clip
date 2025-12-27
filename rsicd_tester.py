import torch
import open_clip

from collections import defaultdict
from rsicd_dataset import RSICDDataset
from torch.utils.data import DataLoader
F = torch.nn.functional

class RSICDTester:
	def __init__(self, model, preprocess, templates=None):
		if templates is None:
			templates = [ "A satellite image of {}" ]

		self.zero_template = "A satellite image of {}"

		self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

		self.model = model
		self.model.to(self.device)
		self.templates = templates
		self.preprocess = preprocess
		self.batch_size = 128

		self.tokenizer = open_clip.get_tokenizer('ViT-B-32')

		#_, _, self.preprocess = open_clip.create_model_and_transforms(model_name='ViT-B-32', pretrained='laion2b_s34b_b79k')

		dataset = RSICDDataset(json_path="data/dataset_rsicd.json",
							   img_dir="data/rsicd_images",
							   category_dir='data/txtclasses_rsicd',
							   split='test',
							   transform=self.preprocess)

		self.categories = dataset.category_list
		self.loader = DataLoader(dataset,
						   		batch_size=self.batch_size)


	@torch.inference_mode()
	def test(self):

		print("Testing...")

		self.model.eval()

		with torch.inference_mode():
			total = 0
			correct = 0
			correct_multi = 0
			correct_sentences = 0
			correct_images = 0
                  
			recall1 = []
			recall5 = []
			recall10 = []

			recall1_img_txt = []
			recall5_img_txt = []
			recall10_img_txt = []
                  
			# Zero-shot
			labelspace = []
			label = {}
                  
			for c in self.categories:
				tmp = self.zero_template[:]
				sentence = tmp.format(c)
				if sentence not in label:
					labelspace.append(sentence)
					label[sentence] = c

			# Multi Template Zero-shot
			labelspace_multi = []
			label_multi = {}

			for template in self.templates:
				for c in self.categories:
					tmp = template[:]
					sentence = tmp.format(c)
					if sentence not in label_multi:
						labelspace_multi.append(sentence)
						label_multi[sentence] = c

			#print(f"Labelspace size: {len(labelspace)} - Label size: {len(label)}")
			#print(f"Labelspace multi size: {len(labelspace_multi)} - Label size: {len(label_multi)}")

			processed_templates = self.tokenizer(labelspace_multi).to(self.device)
			processed_zero = self.tokenizer(labelspace).to(self.device)

			all_preds = []
			all_preds_multi = []
			all_targets = []
			all_preds_sentence = []
			all_targets_sentence = []
			all_preds_image = []
			all_targets_image = []

			for batch_samples in self.loader:
				processed_image = batch_samples['image'].to(self.device)
				
				category = batch_samples['category']
				sentences = batch_samples['sentence']

				processed_sentences = self.tokenizer(sentences).to(self.device)

				image_features = self.model.encode_image(processed_image).to(self.device)
				template_features = self.model.encode_text(processed_templates).to(self.device)
				zero_features = self.model.encode_text(processed_zero).to(self.device)
				sentence_features = self.model.encode_text(processed_sentences).to(self.device)

				image_features = image_features / image_features.norm(dim=-1, keepdim=True)
				template_features = template_features / template_features.norm(dim=-1, keepdim=True)
				zero_features = zero_features / zero_features.norm(dim=-1, keepdim=True)
				sentence_features = sentence_features / sentence_features.norm(dim=-1, keepdim=True)

				logit_scale = self.model.logit_scale.exp()
				logits_templates = logit_scale * image_features @ template_features.T
				logits_zero = logit_scale * image_features @ zero_features.T
				logits_sentence = logit_scale * image_features @ sentence_features.T
				logits_image = logits_sentence.T
				
				sentence_labels = torch.arange(processed_image.shape[0], device=self.device)

				pred_templates = logits_templates.argmax(dim=1)
				pred_zero = logits_zero.argmax(dim=1)
				pred_sentence = logits_sentence.argmax(dim=1)
				pred_image = logits_image.argmax(dim=1)

				pred_category = [label_multi[labelspace_multi[i.item()]] for i in pred_templates]
				pred_category_zero = [label[labelspace[i.item()]] for i in pred_zero]

				all_preds.extend(pred_category_zero)
				all_preds_multi.extend(pred_category)
				all_targets.extend(category)

				all_preds_sentence.extend(pred_sentence.tolist())
				all_preds_image.extend(pred_image.tolist())
				all_targets_sentence.extend(sentence_labels.tolist())
				all_targets_image.extend(sentence_labels.tolist())
			
				if total % 1 == 0:
					print(".", end='', flush=True)

				correct += sum([pred == true for pred, true in zip(pred_category_zero, category)])
				correct_multi += sum([pred == true for pred, true in zip(pred_category, category)])
				total += len(pred_category)
				correct_sentences += (pred_sentence == sentence_labels).sum().item()
				correct_images += (pred_image == sentence_labels).sum().item()
				#correct_sentences += sum(pred == true for pred, true in zip(pred_sentence.tolist(), sentence_labels))
				# correct_sentences += sum(pred_sentence == sentence_labels)

				recall1.append(recall_at_k(logits_sentence, k=1))
				recall5.append(recall_at_k(logits_sentence, k=5))
				recall10.append(recall_at_k(logits_sentence, k=10))

				recall1_img_txt.append(recall_at_k(logits_image, k=1))
				recall5_img_txt.append(recall_at_k(logits_image, k=5))
				recall10_img_txt.append(recall_at_k(logits_image, k=10))

			accuracy = correct / total
			accuracy_multi = correct_multi / total
			accuracy_sentence = correct_sentences / total
			accuracy_images = correct_images / total

			f1 = compute_f1_score(all_targets, all_preds, average='weighted')
			f1_multi = compute_f1_score(all_targets, all_preds_multi, average='weighted')
			f1_im_to_txt = compute_f1_score(all_targets_sentence, all_preds_sentence, average='weighted')
			f1_txt_to_im = compute_f1_score(all_targets_image, all_preds_image, average='weighted')

			r1 = sum(recall1) / len(recall1)
			r5 = sum(recall5) / len(recall5)
			r10 = sum(recall10) / len(recall10)

			r1_img_txt = sum(recall1_img_txt) / len(recall1_img_txt)
			r5_img_txt = sum(recall5_img_txt) / len(recall5_img_txt)
			r10_img_txt = sum(recall10_img_txt) / len(recall10_img_txt)
                  
			print(" - Test results:")
			print(f"Zero-shot - F1: {f1:.4f}, Accuracy: {accuracy * 100:.2f} %")
			print(f"Multi template - F1: {f1_multi:.4f}, Accuracy: {accuracy_multi * 100:.2f} %")
			print(f"Img-to-txt - F1: {f1_im_to_txt:.4f}, Accuracy {accuracy_sentence * 100:.2f} %, Recall@1: {r1*100:.2f}%, Recall@5: {r5*100:.2f}%, Recall@10: {r10*100:.2f}%")
			print(f"Txt-to-img - F1: {f1_txt_to_im:.4f}, Accuracy {accuracy_images * 100:.2f} %, Recall@1: {r1_img_txt*100:.2f}%, Recall@5: {r5_img_txt*100:.2f}%, Recall@10: {r10_img_txt*100:.2f}%")
            

def recall_at_k(logits, k=1):
    topk = logits.topk(k, dim=1).indices
    targets = torch.arange(logits.size(0), device=logits.device)
    return (topk == targets.unsqueeze(1)).any(dim=1).float().mean().item()

def compute_f1_score(y_true, y_pred, average='weighted'):
    """
    Compute F1 score for multi-class classification.

    Args:
        y_true (List): Ground truth labels.
        y_pred (List): Predicted labels.
        average (str): 'micro', 'macro', or 'weighted'.

    Returns:
        float: F1 score.
    """
    classes = set(y_true) | set(y_pred)
    true_positives = defaultdict(int)
    false_positives = defaultdict(int)
    false_negatives = defaultdict(int)
    support = defaultdict(int)

    for yt, yp in zip(y_true, y_pred):
        support[yt] += 1
        if yt == yp:
            true_positives[yt] += 1
        else:
            false_positives[yp] += 1
            false_negatives[yt] += 1

    f1_scores = {}
    for cls in classes:
        tp = true_positives[cls]
        fp = false_positives[cls]
        fn = false_negatives[cls]

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores[cls] = f1

    if average == 'macro':
        return sum(f1_scores.values()) / len(classes)

    elif average == 'weighted':
        total = sum(support.values())
        return sum(f1_scores[cls] * support[cls] for cls in classes) / total

    elif average == 'micro':
        total_tp = sum(true_positives.values())
        total_fp = sum(false_positives.values())
        total_fn = sum(false_negatives.values())
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    else:
        raise ValueError("average must be 'micro', 'macro', or 'weighted'")
