import torch
import open_clip

from rsicd_tester import RSICDTester

F = torch.nn.functional

#model = torch.load('models/open_clip_model_weights.pth')

#model.load_state_dict(state_dict)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_name = 'ViT-B-32'
model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained='laion2b_s34b_b79k')

state_dict = torch.load('models/F1-08-bs_128_sm_0.15_lr_1e-6.pth', map_location=device)  # update device as needed
model.load_state_dict(state_dict)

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

templates = get_templates()

tester = RSICDTester(model, preprocess, templates=templates)
tester.test()