import os
import glob
import cv2
import numpy as np
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation, TrainingArguments, Trainer
from transformers import TrainerCallback
import evaluate

class WeightedLossTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        
        if labels is not None:
            logits = outputs.logits # [batch, num_classes, H/4, W/4]
            logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
            
            device = logits.device
            num_classes = model.config.num_labels
            if num_classes == 2:
                # Binary classification (Background=0, Lanes=1)
                weights = torch.tensor([1.0, 15.0], dtype=torch.float32).to(device)
            else:
                # Multiclass (Background=0, DA=1, Lanes=2)
                weights = torch.tensor([1.0, 1.5, 15.0], dtype=torch.float32).to(device)
                
            loss_fct = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=255)
            loss = loss_fct(logits, labels.long())
            return (loss, outputs) if return_outputs else loss
            
        return (outputs.loss, outputs) if return_outputs else outputs.loss

class JointHybridDataset(Dataset):
    """
    Highly flexible and robust Dataset supporting:
    - CARLA (synthetic): Background=0, DA=1, LL=2.
    - TuLane / MoLane (real-world): LL=2, non-lane=255 (ignore_index).
    - Hybrid (synthetic + real-world combinations, either merged or separate).
    """
    def __init__(self, dataset_type='carla', split='train', processor=None,
                 carla_dir=None, tulane_dir=None, molane_dir=None, dataset_dir=None,
                 only_lanes=False, max_samples=None):
        self.dataset_type = dataset_type
        self.split = split
        self.processor = processor
        self.only_lanes = only_lanes
        self.samples = [] # List of dicts: {'img': path, 'da': path, 'll': path, 'is_synthetic': bool}

        # Priority 1: If a pre-merged dataset directory (like yolop_hybrid_ultimate) is provided
        if dataset_dir and os.path.exists(dataset_dir):
            img_dir = os.path.join(dataset_dir, 'images', split)
            da_dir = os.path.join(dataset_dir, 'da_seg_annotations', split)
            ll_dir = os.path.join(dataset_dir, 'll_seg_annotations', split)
            
            # Check if this is our special fully pseudo-labeled hybrid dataset
            is_pseudo_hybrid = "HybridPseudo" in dataset_dir or "pseudo" in dataset_dir.lower()
            
            img_files = sorted(glob.glob(os.path.join(img_dir, "*.png")))
            for img_path in img_files:
                fname = os.path.basename(img_path)
                da_path = os.path.join(da_dir, fname)
                ll_path = os.path.join(ll_dir, fname)
                
                if is_pseudo_hybrid:
                    # In our fully pseudo-labeled dataset, every image has a valid DA and LL mask!
                    # This treats them as synthetic to load both DA and LL masks normally (without ignore_index).
                    self.samples.append({
                        'img': img_path,
                        'da': da_path,
                        'll': ll_path,
                        'is_synthetic': True
                    })
                else:
                    # Standard pre-merged loader logic (e.g. yolop_hybrid_ultimate)
                    is_real_world = fname.startswith("ext_") or fname.startswith("mulane_") or "ext_" in fname or "mulane_" in fname
                    self.samples.append({
                        'img': img_path,
                        'da': da_path if not is_real_world else None,
                        'll': ll_path,
                        'is_synthetic': not is_real_world
                    })

        # Priority 2: Construct from individual folders
        else:
            # 1. Add CARLA (Synthetic)
            if dataset_type in ['carla', 'hybrid'] and carla_dir and os.path.exists(carla_dir):
                img_dir = os.path.join(carla_dir, 'images', split)
                da_dir = os.path.join(carla_dir, 'da_seg_annotations', split)
                ll_dir = os.path.join(carla_dir, 'll_seg_annotations', split)
                
                img_files = sorted(glob.glob(os.path.join(img_dir, "*.png")))
                for img_path in img_files:
                    fname = os.path.basename(img_path)
                    da_path = os.path.join(da_dir, fname)
                    ll_path = os.path.join(ll_dir, fname)
                    if os.path.exists(da_path) and os.path.exists(ll_path):
                        self.samples.append({
                            'img': img_path,
                            'da': da_path,
                            'll': ll_path,
                            'is_synthetic': True
                        })

            # 2. Add TuLane (Real-world)
            if dataset_type in ['tulane', 'hybrid'] and tulane_dir and os.path.exists(tulane_dir):
                # TuLane files structure: target_img_dir matches split
                search_pattern = os.path.join(tulane_dir, "**", split, "**", "*_image.*")
                img_files = sorted(glob.glob(search_pattern, recursive=True))
                for img_path in img_files:
                    filename = os.path.basename(img_path)
                    if not (filename.endswith('.png') or filename.endswith('.jpg')):
                        continue
                    mask_path = img_path.rsplit('_image.', 1)[0] + '_label.png'
                    if os.path.exists(mask_path):
                        self.samples.append({
                            'img': img_path,
                            'da': None,
                            'll': mask_path,
                            'is_synthetic': False
                        })

            # 3. Add MoLane (Real-world)
            if dataset_type in ['molane', 'hybrid'] and molane_dir and os.path.exists(molane_dir):
                img_files = glob.glob(os.path.join(molane_dir, "**", split, "images", "*.png"), recursive=True)
                if not img_files:
                    img_files = glob.glob(os.path.join(molane_dir, "**", "images", split, "*.png"), recursive=True)
                if not img_files:
                    img_files = glob.glob(os.path.join(molane_dir, "**", split, "*.png"), recursive=True)
                
                for img_path in sorted(img_files):
                    fname = os.path.basename(img_path)
                    possible_mask_paths = [
                        img_path.replace("images", "lanes"),
                        img_path.replace("images", "ll_seg_annotations"),
                        os.path.join(os.path.dirname(os.path.dirname(img_path)), "lanes", split, fname),
                        os.path.join(molane_dir, "lanes", split, fname),
                        os.path.join(molane_dir, split, "lanes", fname)
                    ]
                    for mp in possible_mask_paths:
                        if os.path.exists(mp):
                            self.samples.append({
                                'img': img_path,
                                'da': None,
                                'll': mp,
                                'is_synthetic': False
                            })
                            break

        # Optional random subsampling to speed up training without losing accuracy
        if max_samples and len(self.samples) > max_samples:
            np.random.seed(42)  # For reproducible sampling
            indices = np.random.choice(len(self.samples), max_samples, replace=False)
            self.samples = [self.samples[i] for i in indices]

        print(f"[{split.upper()}] Dataset '{dataset_type}' initialized with {len(self.samples)} sample(s).")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = sample['img']
        
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply robust augmentations during training
        if self.split == 'train':
            # 1. Color Jitter (Brightness & Contrast)
            if np.random.rand() < 0.5:
                alpha = np.random.uniform(0.8, 1.2) # Contrast
                beta = np.random.uniform(-20, 20)   # Brightness
                img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
                
            # 2. Gaussian Blur (Smooths high-frequency asphalt seams)
            if np.random.rand() < 0.3:
                img = cv2.GaussianBlur(img, (3, 3), 0)
        
        h, w = img.shape[:2]
        
        if self.only_lanes:
            # Binary classification: Background = 0, Lanes = 1
            combined_mask = np.zeros((h, w), dtype=np.uint8)
            ll_mask = cv2.imread(sample['ll'], 0)
            if ll_mask is not None:
                combined_mask[ll_mask > 0] = 1
        else:
            # Multi-class classification: Background = 0, DA = 1, Lanes = 2
            if sample['is_synthetic']:
                # CARLA synthetic image: Background=0, DA=1, LL=2
                da_mask = cv2.imread(sample['da'], 0)
                ll_mask = cv2.imread(sample['ll'], 0)
                
                if da_mask is None:
                    da_mask = np.zeros((h, w), dtype=np.uint8)
                if ll_mask is None:
                    ll_mask = np.zeros((h, w), dtype=np.uint8)
                    
                combined_mask = np.zeros((h, w), dtype=np.uint8)
                combined_mask[da_mask > 0] = 1
                combined_mask[ll_mask > 0] = 2
            else:
                # Real-world image: Lane Line=2, and all other pixels are 255 (ignore_index)
                ll_mask = cv2.imread(sample['ll'], 0)
                if ll_mask is None:
                    ll_mask = np.zeros((h, w), dtype=np.uint8)
                    
                combined_mask = np.full((h, w), 255, dtype=np.uint8)
                combined_mask[ll_mask > 0] = 2
            
        encoded_inputs = self.processor(images=img, segmentation_maps=combined_mask, return_tensors="pt")
        for k, v in encoded_inputs.items():
            encoded_inputs[k] = v.squeeze()
            
        return encoded_inputs

def main():
    parser = argparse.ArgumentParser(
        description="Unified SegFormer Training Script supporting CARLA (synthetic) and real-world (TuLane, MoLane) datasets with Joint Hybrid Loss Masking.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--dataset", type=str, choices=['carla', 'tulane', 'molane', 'hybrid'], default='carla',
                        help="Dataset type to train on.")
    parser.add_argument("--carla_dir", type=str, default="scripts/data_conversion/yolop_ultimate",
                        help="Path to CARLA dataset root directory.")
    parser.add_argument("--tulane_dir", type=str, default="CARLALANE_dataset/CARLANE/TuLane",
                        help="Path to TuLane dataset root directory.")
    parser.add_argument("--molane_dir", type=str, default="CARLALANE_dataset/CARLANE/MuLane",
                        help="Path to MoLane/MuLane dataset root directory.")
    parser.add_argument("--dataset_dir", type=str, default=None,
                        help="Optional pre-merged hybrid dataset directory path (e.g. scripts/data_conversion/yolop_hybrid_ultimate). If provided, it overrides separate folders.")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for model checkpoints and final weights.")
    parser.add_argument("--stable", action="store_true",
                        help="Enable ultra-stable mode (disables FP16, lower learning rate of 5e-6, strict unfreezing at epoch 10).")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size per GPU device.")
    parser.add_argument("--grad_accum", type=int, default=8,
                        help="Gradient accumulation steps.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from the latest checkpoint in output_dir.")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Resume training from a specific checkpoint path.")
    parser.add_argument("--only_lanes", action="store_true",
                        help="Enable binary lane detection mode (ignores Drivable Area, maps everything to Background=0 and Lanes=1).")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Optional maximum number of training samples to load per dataset split to speed up training.")
    
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Resolve relative paths relative to project root if they exist
    def resolve_path(p):
        if p is None:
            return None
        if os.path.isabs(p):
            return p
        abs_p = os.path.join(project_root, p)
        if os.path.exists(abs_p):
            return abs_p
        return p

    carla_dir = resolve_path(args.carla_dir)
    tulane_dir = resolve_path(args.tulane_dir)
    molane_dir = resolve_path(args.molane_dir)
    dataset_dir = resolve_path(args.dataset_dir)
    
    # Determine default output directory if not provided
    if args.output_dir is None:
        if args.only_lanes:
            output_dir = os.path.join(project_root, "training/SegFormer_Lanes")
        elif args.dataset == 'hybrid':
            output_dir = os.path.join(project_root, "training/SegFormer_Hybrid")
        elif args.stable:
            output_dir = os.path.join(project_root, "training/SegFormer_CARLA_ULTRA")
        else:
            output_dir = os.path.join(project_root, "training/SegFormer_CARLA_v2")
    else:
        output_dir = resolve_path(args.output_dir)

    model_id = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    mode_str = "ULTRA-STABLE" if args.stable else "STANDARD"
    print(f"==============================================================")
    print(f">>> Training SegFormer ({mode_str} Mode) on: {device}")
    print(f">>> Dataset: {args.dataset.upper()}")
    print(f">>> Output Dir: {output_dir}")
    print(f"==============================================================")

    processor = SegformerImageProcessor.from_pretrained(model_id, size={"height": 640, "width": 640})
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_id, 
        num_labels=2 if args.only_lanes else 3, # 2 CLASSES (Background=0, Lanes=1) if args.only_lanes else 3 CLASSES (Background=0, DA=1, Lanes=2)
        ignore_mismatched_sizes=True 
    )

    # Congelar encoder para estabilidad inicial
    for param in model.segformer.encoder.parameters():
        param.requires_grad = False

    # Initialize datasets
    train_dataset = JointHybridDataset(
        dataset_type=args.dataset,
        split='train',
        processor=processor,
        carla_dir=carla_dir,
        tulane_dir=tulane_dir,
        molane_dir=molane_dir,
        dataset_dir=dataset_dir,
        only_lanes=args.only_lanes,
        max_samples=args.max_samples
    )
    
    full_val_dataset = JointHybridDataset(
        dataset_type=args.dataset,
        split='val',
        processor=processor,
        carla_dir=carla_dir,
        tulane_dir=tulane_dir,
        molane_dir=molane_dir,
        dataset_dir=dataset_dir,
        only_lanes=args.only_lanes,
        max_samples=args.max_samples
    )
    
    # Validation subset to fit in RAM/speed up evaluation
    if len(full_val_dataset) > 0:
        val_size = min(150, len(full_val_dataset))
        indices = np.random.choice(len(full_val_dataset), val_size, replace=False)
        val_dataset = Subset(full_val_dataset, indices)
    else:
        val_dataset = None
        print("Warning: Validation dataset is empty!")

    metric = evaluate.load("mean_iou")

    def compute_metrics(eval_pred):
        with torch.no_grad():
            logits, labels = eval_pred
            if isinstance(logits, np.ndarray): 
                logits = torch.from_numpy(logits)
            logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
            predictions = logits.argmax(dim=1).cpu().numpy()
            
            metrics = metric.compute(
                predictions=predictions,
                references=labels,
                num_labels=2 if args.only_lanes else 3,
                ignore_index=255,
                reduce_labels=False,
            )
            
            if args.only_lanes:
                return {
                    "ll_iou": metrics["per_category_iou"][1] if len(metrics["per_category_iou"]) > 1 else 0.0
                }
            else:
                return {
                    "da_iou": metrics["per_category_iou"][1] if len(metrics["per_category_iou"]) > 1 else 0.0,
                    "ll_iou": metrics["per_category_iou"][2] if len(metrics["per_category_iou"]) > 2 else 0.0
                }

    # Set hyperparameters based on --stable flag
    if args.stable:
        learning_rate = 5e-6
        fp16 = False
        max_grad_norm = 0.5
        weight_decay = 0.1
        warmup_steps = 1000
        unfreeze_epoch = 20
    else:
        learning_rate = 2e-5
        fp16 = True
        max_grad_norm = 1.0
        weight_decay = 0.05
        warmup_steps = 500
        unfreeze_epoch = 3

    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=learning_rate,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        eval_accumulation_steps=1,
        dataloader_num_workers=4,
        fp16=fp16,
        evaluation_strategy="epoch" if val_dataset is not None else "no",
        save_strategy="epoch",
        save_total_limit=3,
        remove_unused_columns=False,
        report_to="tensorboard",
        logging_steps=10,
        load_best_model_at_end=True if val_dataset is not None else False,
        metric_for_best_model="ll_iou" if val_dataset is not None else None,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        max_grad_norm=max_grad_norm,
    )

    class UnfreezeCallback(TrainerCallback):
        def on_epoch_begin(self, args_cb, state, control, **kwargs):
            if state.epoch >= unfreeze_epoch:
                for param in kwargs['model'].segformer.encoder.parameters():
                    param.requires_grad = True
                print(f">>> [LOG] Epoch {unfreeze_epoch} reached: Encoder LIBERADO.")

    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics if val_dataset is not None else None,
        callbacks=[UnfreezeCallback()]
    )

    # Determine checkpoint for resuming
    checkpoint = None
    if args.resume_from:
        checkpoint = resolve_path(args.resume_from)
    elif args.resume:
        # Look for checkpoints in output_dir
        checkpoints = sorted(glob.glob(os.path.join(output_dir, "checkpoint-*")), key=os.path.getmtime)
        if checkpoints:
            checkpoint = checkpoints[-1]
            print(f">>> Resuming training from found checkpoint: {checkpoint}")
        else:
            print(">>> [Warning] No checkpoints found to resume from. Starting from scratch.")

    print(">>> Starting Training...")
    trainer.train(resume_from_checkpoint=checkpoint)
    
    final_model_dir = os.path.join(output_dir, "final_hybrid_b5" if args.dataset == 'hybrid' else "final_master_b5")
    trainer.save_model(final_model_dir)
    print(f">>> Model saved successfully to: {final_model_dir}")

if __name__ == "__main__":
    main()
