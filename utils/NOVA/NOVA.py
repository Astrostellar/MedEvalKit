import os
import json
import torch
import cv2
import pandas as pd
from PIL import Image
from tqdm import tqdm
from mathruler.grader import extract_boxed_content

from ..base_dataset import BaseDataset
from ..utils import save_json, extract, judger, get_compare_messages, bleu

task_list = ["Localization", "Captioning", "Reasoning"]

def read_image(filename=None, bbox=None):
    image_name = filename

    # Download the image

    # Read image with opencv
    image = cv2.cvtColor(cv2.imread(f"{image_name}"), cv2.COLOR_BGR2RGB)
    if bbox is not None and len(bbox) > 0:
        # draw bounding box if provided
        for x, y, w, h in zip(bbox["x"], bbox["y"], bbox["width"], bbox["height"]):
            cv2.rectangle(image, (round(x), round(y)), (round(x + w), round(y + h)), (255, 215, 0), 2)  # gold color in BGR

    # Extract width and height
    h, w = image.shape[:2]

    # # Read the image using OpenCV and convert it into the PIL format
    return Image.fromarray(image), w, h


class NOVA(BaseDataset):
    def __init__(self, model, dataset_path, output_path):
        super().__init__()
        self.model = model
        self.output_path = output_path
        # Use the local path provided or default to generic
        self.dataset_path = dataset_path if dataset_path else r'../../data/NOVA'
        task_idx = int(os.environ.get("task_idx", "1"))
        self.enable_bbox = os.environ.get("enable_bbox", "False") == "True"
        self.task = task_list[task_idx-1]  # Options: Localization, Captioning, Reasoning
        self.samples = []

        # Keyword sets for Task 2: Captioning Metrics
        self.modality_keywords = [
            "ADC", "DWI", "SWI", "Axial", "Sagittal", "Coronal", 
            "T1", "T2", "FLAIR", "GRE", "Postcontrast", "Precontrast"
        ]
        self.clinical_keywords = [
            "blood products", "calcified", "demyelination", "diffusion restriction", 
            "edema", "enhance", "hematoma", "hyperintensity", "hypointensity", 
            "lesion", "mineralization", "signal intensity", "signal loss", "vasogenic edema"
        ]
    
    def load_data(self):
        # 1. Load the three CSV files defining the ground truth
        try:
            bbox_gold = pd.read_csv(os.path.join(self.dataset_path, 'bboxes_gold.csv'))
            metadata = pd.read_csv(os.path.join(self.dataset_path, 'case_metadata.csv'))
            captions = pd.read_csv(os.path.join(self.dataset_path, 'captions.csv'))
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Could not find required CSV files in {self.dataset_path}. Error: {e}")

        # 2. Identify all unique images available in the dataset
        # Combining filenames from captions and bboxes to ensure coverage
        all_filenames = set(captions['filename'].unique()) | set(bbox_gold['filename'].unique())
        
        dataset_samples = []

        for filename in tqdm(all_filenames, desc=f"Loading NOVA {self.task}"):
            # 3. Resolve Image Path
            # Assuming images are in an 'images' folder or root based on standard structure
            img_path_subdir = os.path.join(self.dataset_path, 'image', filename)
            img_path_root = os.path.join(self.dataset_path, filename)
            
            if os.path.exists(img_path_subdir):
                img_path = img_path_subdir
            elif os.path.exists(img_path_root):
                img_path = img_path_root
            else:
                # Skip if image file is missing
                continue

            # 4. Extract Data Fields
            # Case ID is derived from filename (e.g., 'case0006_001.png' -> 'case0006')
            case_id = filename.split('_')[0]
            
            # Fetch Metadata (Clinical History, Diagnosis)
            meta_row = metadata[metadata["case_id"] == case_id]
            if meta_row.empty:
                continue
            
            clinical_history = meta_row.iloc[0]["clinical_history"]
            final_diagnosis = meta_row.iloc[0]["final_diagnosis"]
            
            # Fetch Caption
            cap_row = captions[captions["filename"] == filename]
            caption_text = cap_row.iloc[0]["caption"] if not cap_row.empty else ""

            # Fetch Bounding Boxes
            # Returns all boxes for this slice: list of [x, y, w, h]
            bboxes = []
            bbox_rows = None
            if self.enable_bbox:
                bbox_rows = bbox_gold[bbox_gold['filename'] == filename]
                for _, row in bbox_rows.iterrows():
                    # Storing as [x, y, w, h] to match input CSV format
                    bboxes.append([row['x'], row['y'], row['width'], row['height']])

            try:
                image, _, _ = read_image(filename=img_path, bbox=bbox_rows)
            except Exception:
                continue
            
            # 5. Construct Prompt & Answer based on Task
            sample = {
                "image": image,
                "id": filename,
                "case_id": case_id
            }

            if self.task == "Localization":
                # Task: Detect and localize abnormalities
                # Prompt asks for boxes; Answer is the list of ground truth boxes
                sample["prompt"] = "Detect and localize any abnormalities in this brain MRI. Provide the bounding box coordinates of the lesion."
                sample["answer"] = str(bboxes) 

            elif self.task == "Captioning":
                # Task: Describe findings
                sample["prompt"] = "Describe the imaging sequence and findings in this brain MRI scan."
                sample["answer"] = caption_text

            elif self.task == "Reasoning":
                # Task: Diagnose based on history + image
                sample["prompt"] = f"Clinical History: {clinical_history}\nBased on the clinical history and the MRI image, provide the most likely final diagnosis."
                sample["answer"] = final_diagnosis

            dataset_samples.append(sample)

        # 6. Apply Chunking (for distributed evaluation)
        for idx, sample in enumerate(dataset_samples):
            if idx % self.num_chunks == self.chunk_idx:
                sample = self.construct_messages(sample)
                self.samples.append(sample)

        print(f"Loaded {len(self.samples)} samples for NOVA task: {self.task}")
        return self.samples

    def construct_messages(self, sample):
        prompt = sample["prompt"]
        image = sample["image"]
        # Standard format for MedEvalKit models
        messages = {"prompt": prompt, "image": image}
        sample["messages"] = messages
        
        # Clean up heavy image object from sample dict to save memory
        del sample["image"]
        return sample

    def _get_present_keywords(self, text, keyword_list):
        """Helper to find which keywords from the list are present in the text (case-insensitive)."""
        text_lower = text.lower()
        present = set()
        for kw in keyword_list:
            # Simple substring match as per "case-insensitive exact keyword matching"
            if kw.lower() in text_lower:
                present.add(kw)
        return present

    def _compute_f1(self, tp, fp, fn):
        """Helper to compute F1 score from counts."""
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        return f1, precision, recall
    
    def cal_metrics(self, out_samples):
        """
        Calculate metrics. 
        For Reasoning: Uses LLM judge if enabled to calculate Top-1 Accuracy semantically.
        """
        metrics = {
            "count": len(out_samples),
            "accuracy": 0,
            "right": 0
        }

        if self.task == "Reasoning":
            messages_list = []
            judge_indices = []

            for i, sample in tqdm(enumerate(out_samples), desc="Processing Reasoning Outputs"):
                response = sample.get("response", "")
                
                # Standard cleaning of response
                if extract_boxed_content(response) != "None":
                    response = extract_boxed_content(response)
                elif "<answer>" in response:
                    response = extract(response, "answer")
                
                sample["response_parsed"] = response.strip()
                answer = str(sample.get("answer", "")).strip()
                question = sample["messages"]["prompt"] if "messages" in sample else sample.get("prompt", "")

                # 1. Basic String Match (Fallback)
                if answer.lower() in response.lower():
                    sample["correct"] = True
                else:
                    sample["correct"] = False

                # 2. Prepare for LLM Judge if enabled
                if os.environ.get("use_llm_judge", "False") == "True":
                    # Construct prompt for the judge model to evaluate semantic correctness
                    msgs = get_compare_messages(question, response, answer)
                    messages_list.append(msgs)
                    judge_indices.append(i)

            # 3. Batch Process with LLM Judge
            if os.environ.get("use_llm_judge", "False") == "True" and messages_list:
                print("Running LLM Judge for Reasoning Task...")
                llm = judger
                # judger.generate_outputs is likely async/batched in utils
                results = llm.generate_outputs(messages_list)
                
                for idx, result in zip(judge_indices, results):
                    # Extract judge result (0 = correct, 1 = incorrect based on utils.py prompt)
                    judge_val = extract(result, "judge")
                    is_correct = True if judge_val == "0" else False
                    
                    # Update sample correctness with LLM's decision
                    out_samples[idx]["correct"] = is_correct
                    out_samples[idx]["judge_reasoning"] = extract(result, "think", hard=False)

            # 4. Final Aggregation
            correct_count = sum(1 for s in out_samples if s.get("correct", False))
            metrics["right"] = correct_count
            metrics["accuracy"] = correct_count / len(out_samples) if len(out_samples) > 0 else 0
            
            print(f"Diagnostic Reasoning Top-1 Accuracy: {metrics['accuracy']:.4f}")

        elif self.task == "Captioning":
            # Task 2: Image Description Metrics
            
            # 1. Modality & Clinical F1 Counters
            tp_mod, fp_mod, fn_mod = 0, 0, 0
            tp_clin, fp_clin, fn_clin = 0, 0, 0
            
            # 2. BLEU Score Accumulators
            total_bleu1, total_bleu2, total_bleu3, total_bleu4 = 0, 0, 0, 0
            
            count = 0

            for sample in tqdm(out_samples, desc="Calculating Caption Metrics"):
                response = str(sample.get("response", ""))
                ground_truth = str(sample.get("answer", ""))

                # --- Modality Metrics ---
                pred_mod = self._get_present_keywords(response, self.modality_keywords)
                gt_mod = self._get_present_keywords(ground_truth, self.modality_keywords)

                tp_mod += len(pred_mod & gt_mod)
                fp_mod += len(pred_mod - gt_mod)
                fn_mod += len(gt_mod - pred_mod)

                # --- Clinical Metrics ---
                pred_clin = self._get_present_keywords(response, self.clinical_keywords)
                gt_clin = self._get_present_keywords(ground_truth, self.clinical_keywords)

                tp_clin += len(pred_clin & gt_clin)
                fp_clin += len(pred_clin - gt_clin)
                fn_clin += len(gt_clin - pred_clin)
                
                # --- BLEU Metrics ---
                # Using bleu function from utils.py which handles tokenization
                total_bleu1 += bleu(response, ground_truth, 1)
                total_bleu2 += bleu(response, ground_truth, 2)
                total_bleu3 += bleu(response, ground_truth, 3)
                total_bleu4 += bleu(response, ground_truth, 4)
                
                count += 1

            # Compute Final F1 Scores
            f1_mod, p_mod, r_mod = self._compute_f1(tp_mod, fp_mod, fn_mod)
            f1_clin, p_clin, r_clin = self._compute_f1(tp_clin, fp_clin, fn_clin)
            
            # Compute Final BLEU Scores
            avg_bleu1 = total_bleu1 / count if count > 0 else 0
            avg_bleu2 = total_bleu2 / count if count > 0 else 0
            avg_bleu3 = total_bleu3 / count if count > 0 else 0
            avg_bleu4 = total_bleu4 / count if count > 0 else 0

            metrics["Modality"] = {
                "F1": f1_mod, "Precision": p_mod, "Recall": r_mod
            }
            metrics["Clinical"] = {
                "F1": f1_clin, "Precision": p_clin, "Recall": r_clin
            }
            metrics["BLEU"] = {
                "BLEU-1": avg_bleu1,
                "BLEU-2": avg_bleu2,
                "BLEU-3": avg_bleu3,
                "BLEU-4": avg_bleu4
            }
            
            print("-" * 30)
            print("Captioning Results:")
            print(f"  Modality F1: {f1_mod:.4f} (P: {p_mod:.4f}, R: {r_mod:.4f})")
            print(f"  Clinical F1: {f1_clin:.4f} (P: {p_clin:.4f}, R: {r_clin:.4f})")
            print(f"  BLEU-1: {avg_bleu1:.4f}")
            print(f"  BLEU-4: {avg_bleu4:.4f}")
            print("-" * 30)

        elif self.task == "Localization":
            metrics["info"] = "Predictions saved. Use external evaluation script for IoU/mAP calculation."

        return metrics, out_samples