import torch
import open_clip

from leaderboard_tester import LeaderboardTester

F = torch.nn.functional

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_name = 'ViT-B-32'
model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained='laion2b_s34b_b79k')

state_dict = torch.load('models/open_clip_model_weights.pth', map_location=device)  # update device as needed
model.load_state_dict(state_dict)

tester = LeaderboardTester(model, preprocess)
tester.test()