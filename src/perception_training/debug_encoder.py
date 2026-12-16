import torch

# Phase 1 Drivable Area Weights (Perfect)
p1_path = "models/yolop/retrained_yolop_models/runs/BddDataset/_2026-04-03-19-44/epoch-20.pth"
checkpoint_p1 = torch.load(p1_path, map_location='cpu')
p1 = checkpoint_p1.get('state_dict', checkpoint_p1)

# Phase 2 Lane Line Weights (Regressed Drivable Area)
p2_path = "models/yolop/retrained_yolop_models/runs/BddDataset/_2026-04-03-20-53/epoch-10.pth"
checkpoint_p2 = torch.load(p2_path, map_location='cpu')
p2 = checkpoint_p2.get('state_dict', checkpoint_p2)

changed_encoder = 0
changed_da = 0

for k in p1.keys():
    if k in p2:
        diff = torch.abs(p1[k] - p2[k]).sum().item()
        if diff > 1e-5:
            # Check prefix
            idx = int(k.split(".")[1])
            if idx < 17:
                changed_encoder += 1
                if 'running' not in k and 'tracked' not in k:
                    print(f"FATAL Encoder Bug: Weight {k} changed by {diff}!")
            elif 25 <= idx <= 33:
                changed_da += 1
                if 'running' not in k and 'tracked' not in k:
                    print(f"FATAL DA Bug: Weight {k} changed by {diff}!")

print(f"Total Encoder changes (including BatchNorm stats): {changed_encoder}")
print(f"Total DA changes (including BatchNorm stats): {changed_da}")
