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
from ..question_formats import get_multiple_choice_prompt
from ..utils import save_json,extract,judge_multi_choice

task_list = ["Captioning", "Impression", "Diagnosis", "CombinedDiagnosis"]

modality_name_map = {
    't1n': 'T1',
    't2w': 'T2',
    't2f': 'FLAIR',
    'FLAIR': 'FLAIR',
    't1c': 'T1CE',
    'adc': 'ADC',
    'dwi': 'DWI'
}

def read_image(filename=None):
    image_name = filename

    # Download the image

    # Read grayscale image with opencv
    image = (cv2.imread(f"{image_name}", cv2.IMREAD_GRAYSCALE))

    # convert to RGB image
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    # Extract width and height
    h, w = image.shape[:2]

    # # Read the image using OpenCV and convert it into the PIL format
    return Image.fromarray(image), w, h


class RadGenomeBrain(BaseDataset):
    def __init__(self, model, dataset_path, output_path, modalities=None):
        super().__init__()
        self.model = model
        self.output_path = output_path
        # Use the local path provided or default to generic
        self.dataset_path = '/'.join(dataset_path.split('/')[:-2]) if dataset_path else r'../../data/RadGenome-Brain_MRI'
        self.image_subdir = '/'.join(dataset_path.split('/')[-2:])
        task_idx = int(os.environ.get("task_idx", "1"))
        self.task = task_list[task_idx-1]  # Options: Modality-wise Captioning, Impression, Diagnosis
        self.samples = []
        if modalities is not None:
            self.modalities = modalities.split(',')
        else:
            self.modalities = None

        # Keyword sets for Task 2: Captioning Metrics
        self.modality_keywords = [
            "ADC", "DWI", "SWI", "T1", "T2", "FLAIR", "GRE", "Postcontrast", "Precontrast"
        ]
        self.clinical_keywords = [
            "blood products", "calcified", "demyelination", "diffusion restriction", 
            "edema", "enhance", "hematoma", "hyperintensity", "hypointensity", 
            "lesion", "mineralization", "signal intensity", "signal loss", "vasogenic edema"
        ]
    
    def load_data(self):
        # 1. Load the three CSV files defining the ground truth
        try:
            modality_wise_finding = os.path.join(self.dataset_path, 'combined_modal_wise_finding.json')
            impression = os.path.join(self.dataset_path, 'combined_impression.json')
            with open(modality_wise_finding, 'r') as f:
                modality_finding_dict = json.load(f)
            with open(impression, 'r') as f:
                impression_dict = json.load(f)
            with open(os.path.join(self.dataset_path, 'train_val_test_split_subject.json'), 'r') as f:
                split_info = json.load(f)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Could not find required CSV files in {self.dataset_path}. Error: {e}")

        # 2. Identify all unique images available in the dataset
        # Combining filenames from captions and bboxes to ensure coverage
        all_filenames = [x for x in set(impression_dict.keys()) if x in split_info['test']]
        
        modality_wise_info = {}
        for k,v in modality_finding_dict.items():
            subject = '-'.join(k.split('-')[:-1])
            if subject not in all_filenames:
                continue
            modality = k.split('-')[-1]
            if self.modalities is not None and modality_name_map[modality] in self.modalities:
                if subject not in modality_wise_info:
                    modality_wise_info[subject] = {}
                modality_wise_info[subject][modality] = v
        
        all_filenames = [x for x in modality_wise_info.keys() if len(modality_wise_info[x].keys())>0]
        dataset_samples = []

        for filename in tqdm(all_filenames, desc=f"Loading NOVA {self.task}"):

            if self.task == "Captioning":
                for modality in modality_wise_info[filename].keys():
                    img_path_subdir = os.path.join(self.dataset_path, self.image_subdir, f'{filename}-{modality}.png')
                    image, _, _ = read_image(filename=img_path_subdir)
                    sample = {
                        "image": image,
                        "id": f'{filename}-{modality}',
                        "case_id": filename,
                        "prompt": "Describe the imaging sequence and findings in this brain MRI scan.",
                        "answer": modality_wise_info[filename].get(modality, "")
                    }

            elif self.task == "Impression":
                images = []
                for modality in modality_wise_info[filename].keys():
                    img_path_subdir = os.path.join(self.dataset_path, self.image_subdir, f'{filename}-{modality}.png')
                    image, _, _ = read_image(filename=img_path_subdir)
                    images.append(image)
                impression = impression_dict[filename]['impression']
                sample = {
                    'images': images,
                    "case_id": filename,
                    "prompt": "Based on the MRI images, provide a concise impression summarizing the key findings.",
                    "answer": impression
                }
                
            elif self.task == "Diagnosis":
                images = []
                for modality in modality_wise_info[filename].keys():
                    img_path_subdir = os.path.join(self.dataset_path, self.image_subdir, f'{filename}-{modality}.png')
                    image, _, _ = read_image(filename=img_path_subdir)
                    images.append(image)
                if '-GLI-' in filename:
                    correct_answer = 'A'
                elif '-MEN-' in filename:
                    correct_answer = 'B'
                elif '-MET-' in filename:
                    correct_answer = 'C'
                elif 'strokecase' in filename:
                    correct_answer = 'D'
                else:
                    correct_answer = 'E'
                
                sample = {
                    'images': images,
                    "case_id": filename,
                    "question": "Based on the MRI images, which description best fits the diagnosis?",
                    "options": {
                        'A': 'Glioblastoma',
                        'B': 'Meningioma',
                        'C': 'Metastatic tumor',
                        'D': 'Small patchy infarct',
                        'E': 'Periventricular white matter degeneration',
                        'F': 'Normal'
                    },
                    "answer": correct_answer
                }
            elif self.task == "CombinedDiagnosis":
                question = "Based on the MRI images, which description best fits the diagnosis? The descriptions of each MRI is provided below:\n"
                images = []
                # retrieve the result from task 1
                for modality in modality_wise_info[filename].keys():
                    task_1_result = os.path.join('eval_results', self.output_path.split('/')[-5], modality_name_map[modality], self.output_path.split('/')[-3], 'RadGenome_brain/task_1/results.json')
                    with open(task_1_result, 'r') as f:
                        task_1_dict = json.load(f)
                    description = [x['response'] for x in task_1_dict if x['case_id']==filename][0]
                    question += f"{modality_name_map[modality]}: {description}\n"

                    img_path_subdir = os.path.join(self.dataset_path, self.image_subdir, f'{filename}-{modality}.png')
                    image, _, _ = read_image(filename=img_path_subdir)
                    images.append(image)

                if '-GLI-' in filename:
                    correct_answer = 'A'
                elif '-MEN-' in filename:
                    correct_answer = 'B'
                elif '-MET-' in filename:
                    correct_answer = 'C'
                elif 'strokecase' in filename:
                    correct_answer = 'D'
                else:
                    correct_answer = 'E'
                
                sample = {
                    'images': images,
                    "case_id": filename,
                    "question": question,
                    "options": {
                        'A': 'Glioblastoma',
                        'B': 'Meningioma',
                        'C': 'Metastatic tumor',
                        'D': 'Small patchy infarct',
                        'E': 'Periventricular white matter degeneration',
                        'F': 'Normal'
                    },
                    "answer": correct_answer
                }

            dataset_samples.append(sample)

        # 6. Apply Chunking (for distributed evaluation)
        for idx, sample in enumerate(dataset_samples):
            if idx % self.num_chunks == self.chunk_idx:
                sample = self.construct_messages(sample)
                self.samples.append(sample)

        print(f"Loaded {len(self.samples)} samples for NOVA task: {self.task}")
        return self.samples

    def construct_messages(self, sample):
        if self.task == "Captioning":
            prompt = sample["prompt"]
            image = sample["image"]
            # Standard format for MedEvalKit models
            messages = {"prompt": prompt, "image": image}
            del sample["image"]
        elif self.task == "Impression":
            prompt = sample["prompt"]
            images = sample["images"]
            messages = {"prompt": prompt, "images": images}
            del sample["images"]
        else:
            options = sample["options"]
            choiceA = options["A"]
            choiceB = options["B"]
            choiceC = options["C"]
            choiceD = options["D"]
            choiceE = options["E"]
            choiceF = options["F"]
            choices = [choiceA,choiceB,choiceC,choiceD,choiceE,choiceF]
            choices = [f"{chr(65+i)}.{choices[i]}" for i in range(len(choices))]
            sample["choices"] = choices
            question = sample["question"]
            prompt = get_multiple_choice_prompt(question,choices,False)
            images = sample["images"]
            messages = {"prompt": prompt, "images": images}
            del sample["images"]
        
        sample["messages"] = messages
        
        # Clean up heavy image object from sample dict to save memory
        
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

        if self.task == "Captioning" or self.task == "Impression":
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

        else:
            total = 0
            right = 0
            for i,sample in enumerate(out_samples):
                response = sample["response"]
                response = extract(response,"answer")
                choices = sample["choices"]
                answer = sample["answer"]

                correct = judge_multi_choice(choices,answer,response)
                out_samples[i]["correct"] = correct
                if correct:
                    right += 1
                total += 1

            metrics = {"total metrics":{"total":total,"right":right,"acc":right/total}}

        return metrics, out_samples