# This script has each model evaluate each other model's predictions

import torch
from transformers import AutoTokenizer, EsmModel, DataCollatorWithPadding, PreTrainedModel
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer

import datasets
import pandas as pd
import numpy as np
import sys

import argparse

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = 'cpu'

parser = argparse.ArgumentParser()
parser.add_argument('model_suggestor_num')
parser.add_argument('model_checker_num')
parser.add_argument('start_seq')
args = parser.parse_args()


model_suggestor_num = int(args.model_suggestor_num)
model_checker_num = int(args.model_checker_num)
start_seq = int(args.start_seq)

protein='gfp' # changing this is NOT sufficient to run this script for beta lactamase. Need to update this script when I run on lactamase

output_location = '../Data/GAResults/Cross Check/'

print(f'Running model {model_checker_num} cross check for {protein} on {model_suggestor_num}\'s suggestions on starting sequence {start_seq}.', flush=True)

tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D") 

def preprocess_function(examples):
    label = examples["Fitness"]
    examples = tokenizer(examples["New Sequence"])
    examples["label"] = label
    return examples

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

def preprocess_function(examples):
    examples = tokenizer(examples["New Sequence"])
    return examples

batch = 20 if start_seq < 51700 else 15
suggestions = pd.read_csv(f'../Data/GAResults/grad_asc_full_model{model_suggestor_num}_lr0.005_iter100_batch{batch}_start{start_seq}.csv')
best1 = suggestions[['ID', 'New Best Sequence 1', 'Predicted Original Fitness', 'Predicted New Best 1 Fitness After Clipping']].copy()
best2 = suggestions[['ID', 'New Best Sequence 2', 'Predicted Original Fitness', 'Predicted New Best 2 Fitness After Clipping']].copy()
end1 = suggestions[['ID', 'New End Sequence 1', 'Predicted Original Fitness', 'Predicted New End 1 Fitness After Clipping']].copy()
end2 = suggestions[['ID', 'New End Sequence 2', 'Predicted Original Fitness', 'Predicted New End 2 Fitness After Clipping']].copy()

best1['Type'] = ['Best 1' for _ in range(len(best1))]
best2['Type'] = ['Best 2' for _ in range(len(best2))]
end1['Type'] = ['End 1' for _ in range(len(end1))]
end2['Type'] = ['End 2' for _ in range(len(end2))]

best1 = best1.rename({'New Best Sequence 1': 'New Sequence', 'Predicted Original Fitness': f'Model {model_suggestor_num} Original', 'Predicted New Best 1 Fitness After Clipping': f'Model {model_suggestor_num} New'}, axis=1)
best2 = best2.rename({'New Best Sequence 2': 'New Sequence', 'Predicted Original Fitness': f'Model {model_suggestor_num} Original', 'Predicted New Best 2 Fitness After Clipping': f'Model {model_suggestor_num} New'}, axis=1)
end1 = end1.rename({'New End Sequence 1': 'New Sequence', 'Predicted Original Fitness': f'Model {model_suggestor_num} Original', 'Predicted New End 1 Fitness After Clipping': f'Model {model_suggestor_num} New'}, axis=1)
end2 = end2.rename({'New End Sequence 2': 'New Sequence', 'Predicted Original Fitness': f'Model {model_suggestor_num} Original', 'Predicted New End 2 Fitness After Clipping': f'Model {model_suggestor_num} New'}, axis=1)

cross_check_pandas = pd.concat([best1, best2, end1, end2])

# reorder the columns so type is 2nd
cross_check_pandas = cross_check_pandas[['ID', 'Type', 'New Sequence', f'Model {model_suggestor_num} Original', f'Model {model_suggestor_num} New']]

orig_preds = pd.read_csv(f'../Data/GAResults/grad_asc_full_model{model_checker_num}_lr0.005_iter100_batch{batch}_start{start_seq}.csv', usecols=['Predicted Original Fitness'])
cross_check_pandas[f'Model {model_checker_num} Original'] = orig_preds['Predicted Original Fitness']

cross_check = datasets.Dataset.from_pandas(cross_check_pandas)

tokenized_cross_check = cross_check.map(preprocess_function, batched=True)

model_check = AutoModelForSequenceClassification.from_pretrained(f'../{protein}_ensemble/model{model_checker_num}')
model_check.to(device)
model_check.eval()

input_ids = torch.tensor(tokenized_cross_check['input_ids']).to(device)
attention_mask = torch.tensor(tokenized_cross_check['attention_mask']).to(device)
evaluation = model_check(input_ids=input_ids, attention_mask=attention_mask).logits.to(device)

cross_check_pandas[f'Model {model_checker_num} New'] = evaluation.cpu().detach().numpy()

cross_check_pandas.to_csv(f'{output_location}model{model_checker_num}_cross_checked_model{model_suggestor_num}_suggestions_start{start_seq}.csv', index=False)

print(f'Script done (start:{start_seq} suggestor:{model_suggestor_num}).\n', flush=True)