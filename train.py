import open_clip
import torch

from torch.utils.data import DataLoader

from rsicd_trainer import RSICDTrainer
from rsicd_tester import RSICDTester
from rsicd_unsupervised_trainer import RSICDUnsupervisedTrainer
from rsicd_semi_supervised_trainer import RSICDSemiSupervisedTrainer

from leaderboard_tester import LeaderboardTester

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

F = torch.nn.functional

def get_templates():
    templates = ["A satellite image of {}",
            #   "A satellite image capturing a {} from above",
            #   "An overhead view of a {} with clear structures visible",
            #   "Remote sensing photo showing a {} landscape",
            #   "Top-down satellite imagery of a {} region",
            #   "A high-altitude image showing a {} environment",
            #   "Aerial photograph revealing a {} area in detail",
            #   "A satellite-captured scene featuring a {}"
              ]

    category_templates = ["A satellite view of an {} with visible features",
                        "A satellite image showing a {} area",
                        "A satellite photo of a {} from above",
                        "A coastal satellite view of a {}",
                        "An aerial image showing a {} crossing terrain",
                        "A top-down view of a central {} area",
                        "A satellite image featuring a {} building",
                        "A remote sensing image showing {} buildings or structures",
                        "An overhead view of a densely populated {} area",
                        "A satellite image of a dry {} region",
                        "Aerial view showing {} fields and patterns",
                        "A satellite image of a densely wooded {}",
                        "An aerial image showing {} zones and infrastructure",
                        "A top-down view of an open {}",
                        "A satellite photo of a moderately dense {} area",
                        "An aerial view of a {} landscape",
                        "A top-down satellite image of a {} with greenery",
                        "A satellite view of a {} with visible markings",
                        "An aerial image of large open {} spaces",
                        "A satellite photo showing a {} with recreational equipment",
                        "A satellite image of a small {} water body",
                        "A remote sensing image of a {} with shipping activity",
                        "A satellite view of a {} with rail tracks",
                        "A satellite image showing a {} with leisure facilities",
                        "A top-down view of a {} flowing through land",
                        "An aerial image showing a {} campus layout",
                        "A satellite photo of a sparsely populated {} zone",
                        "A top-down view of a public {} space",
                        "A satellite image of a {} with a field or arena",
                        "Aerial image showing {} containers or infrastructure",
                        "A satellite image showing a {} or elevated structure"]

    concat_templates = templates + category_templates
    return concat_templates

model_name = 'ViT-B-32'
optimizer = torch.optim.AdamW
batch_size = 128        # öka till 256?
learning_rate = 1e-6
epochs = 25             #totalt antal
test_after_epochs = 25  #testa efter
train_split = 0.8
temperature = 0.07 # Ändra? OpenAI CLIP and OpenCLIP learn or fix the temperature to ~0.07.
supervised_mix = 0.25 # 25/75 super-/unsupervised
weight_decay = 1e-2
alpha_boost = (0.45, 0.6)
save_name = f"bs_{batch_size}_sm_{supervised_mix}_lr_{learning_rate}_wd_{weight_decay}"

templates = get_templates()

# model, train_preprocess, preprocess = open_clip.create_model_and_transforms(model_name, pretrained='laion2b_s34b_b79k')
# state_dict = torch.load('models/bs_128_sm_0.1_lr_1e-6-2.pth', map_location=device)
# model.load_state_dict(state_dict)

trainer = RSICDSemiSupervisedTrainer(model_name,
										optimizer=optimizer, 
                                        model=None,
										batch_size=batch_size, 
										learning_rate=learning_rate, 
										train_split=train_split, 
										temperature=temperature, 
										sup_mix=supervised_mix, 
										weight_decay=weight_decay,
                                        alpha_boost=alpha_boost)

#trainer = RSICDUnsupervisedTrainer(model_name, optimizer, batch_size, learning_rate, train_split)

# trainer = RSICDUnsupervisedTrainer(model_name,
# 										optimizer=optimizer, 
#                                         model=None,
# 										batch_size=batch_size, 
# 										learning_rate=learning_rate, 
# 										train_split=train_split, 
# 										temperature=temperature)

print("Training using parameters:")
print(f"batch_size        = {batch_size}")
print(f"learning_rate     = {learning_rate}")
print(f"epochs            = {epochs}")
print(f"test_after_epochs = {test_after_epochs}")
print(f"train_split       = {train_split}")
print(f"temperature       = {temperature}")
print(f"supervised_mix    = {supervised_mix}")
print(f"weight_decay      = {weight_decay}")
print(f"alpha_boost       = {alpha_boost}")
print(f"save_name         = {save_name}")

for i in range(int(epochs / test_after_epochs)):
	trained_model = trainer.train(epochs=test_after_epochs,
							 	  epoch_validation=True)
								  #model_save_path=f"models/{save_name}.pth")
	
	tester = RSICDTester(trained_model, trainer.val_preprocess, templates)
	tester.test()

#torch.save(trained_model.state_dict(), 'models/open_clip_model_weights.pth')








