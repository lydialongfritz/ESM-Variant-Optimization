import torch
from transformers import AutoTokenizer, EsmModel, DataCollatorWithPadding, PreTrainedModel
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer

import datasets
import pandas as pd
import torch.optim as optim

import argparse

from find_mutations import find_mutations
from variant_optimization import variant_optimization, sparsemax_clip

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = 'cpu'

print(device)

parser = argparse.ArgumentParser()
parser.add_argument('model')
parser.add_argument('lr')
parser.add_argument('num_iter')
parser.add_argument('batch_size')
parser.add_argument('starting_sequence')
parser.add_argument('protein')
args = parser.parse_args()


model_num = int(args.model)
lr = float(args.lr)
num_iter = int(args.num_iter)
batch_size = int(args.batch_size)
starting_sequence = int(args.starting_sequence)
protein = str(args.protein)

assert protein == 'gfp' or protein == 'lactamase'

output_location = '../Data/GAResults/grad_asc_full'

print(f'Running gradient ascent test w/ sparsemax for {protein} on model{model_num} with\n\tlr = {lr}\n\tnum_iter = {num_iter}\n\tbatch_size = {batch_size}\n\tstarting_id = {starting_sequence}\n', flush=True)

tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D") 

def preprocess_function(examples):
    label = examples["Fitness"]
    examples = tokenizer(examples["Sequence"])
    examples["label"] = label
    return examples

print("Making data collator")
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# get the model
print("Retrieving model", flush=True)

esm_model = AutoModelForSequenceClassification.from_pretrained(f'../{protein}_ensemble/model{model_num}')
esm_model.to(device)

esm_model.eval()

embedding_weights = esm_model.esm.embeddings.word_embeddings.weight
embedding_weights.to(device)


print("Loading data", flush=True)
data = datasets.load_dataset("csv", data_files=f"../Data/{protein}_fitness_data.csv", split="train")

# fix batch_size being too large at the end of the dataset
if starting_sequence + batch_size > len(data):
    batch_size = len(data) - starting_sequence
tokenized_data = data.select(range(starting_sequence, starting_sequence + batch_size)).map(preprocess_function, batched=True)




print("Turning data into one hot", flush=True)
# get data & turn it into a one hot
test_data = tokenized_data['input_ids']
test_data = torch.nn.functional.one_hot(torch.tensor(test_data), num_classes=esm_model.config.vocab_size).float().to(device)

print("Running forward pass on entire sample", flush=True)
orig_embeds = (test_data @ embedding_weights) * (1 - (0.15 * 0.8))
predicted_original_fitness = esm_model(inputs_embeds=orig_embeds).logits.to(device).flatten()

print("Running gradient ascent", flush=True)
# run gradient ascent
output = variant_optimization(esm_model, test_data, embedding_weights, lr=lr, num_iter=num_iter, save_best=True)

optim_out = output[0].detach()
end_out = output[1].detach()
out_seqs = (sparsemax_clip(optim_out), sparsemax_clip(optim_out), sparsemax_clip(end_out), sparsemax_clip(end_out))

predicted_new_fitness = []
for i in range(len(out_seqs)):
    predicted_new_fitness.append(esm_model(input_ids=out_seqs[i]).logits.to(device).flatten())

paths = output[2].detach().cpu()
distances = output[3].detach().cpu()
best_iters = output[4].detach()
best_preds = output[5].detach()
print("Gradient ascent done", flush=True)

# Tidies up sequences and finds mutations
mut_counts = ([], [], [], [])
mutations = ([], [], [], [])
all_optimized_sequences = []
original_sequences = tokenized_data['Sequence']
for i in range(len(out_seqs)):
    optimized_sequences = tokenizer.batch_decode(out_seqs[i])
    for j in range(len(optimized_sequences)):
        optimized_sequences[j] = optimized_sequences[j].replace(' ', '') # removes spaces
        optimized_sequences[j] = optimized_sequences[j][5:-5]
        mut_count, mutation = find_mutations(optimized_sequences[j], original_sequences[j])
        mut_counts[i].append(mut_count)
        mutations[i].append(mutation)
    all_optimized_sequences.append(optimized_sequences)

# Converts to sequences for intermediate sequences
IDs = tokenized_data['ID']

paths_end = paths[:, -1].flatten()

print("Creating output data", flush=True)
output_df = pd.DataFrame({'ID': IDs,
                                'Original Sequence': original_sequences,
                                'Actual Original Fitness': tokenized_data['Fitness'],
                                'Predicted Original Fitness': predicted_original_fitness.detach().cpu(),
                                'Predicted New Best Fitness Before Clipping': best_preds.detach().cpu(),
                                'Predicted New Ending Fitness Before Clipping': paths_end.detach().cpu(),
                                'Best Iteration': best_iters.detach().cpu(),
                                'New Best Sequence 1': all_optimized_sequences[0], 
                                'Predicted New Best 1 Fitness After Clipping': predicted_new_fitness[0].detach().cpu(),
                                'Mutation Count Best 1': mut_counts[0],
                                'Mutations Best 1': mutations[0],
                                'New Best Sequence 2': all_optimized_sequences[1], 
                                'Predicted New Best 2 Fitness After Clipping': predicted_new_fitness[1].detach().cpu(),
                                'Mutation Count Best 2': mut_counts[1],
                                'Mutations Best 2': mutations[1],
                                'New End Sequence 1': all_optimized_sequences[2], 
                                'Predicted New End 1 Fitness After Clipping': predicted_new_fitness[2].detach().cpu(),
                                'Mutation Count End 1': mut_counts[2],
                                'Mutations End 1': mutations[2],
                                'New End Sequence 2': all_optimized_sequences[3], 
                                'Predicted New End 2 Fitness After Clipping': predicted_new_fitness[3].detach().cpu(),
                                'Mutation Count End 2': mut_counts[3],
                                'Mutations End 2': mutations[3]
                                })

output_df.to_csv(f'{output_location}_model{model_num}_lr{lr}_iter{num_iter}_batch{batch_size}_start{starting_sequence}.csv', index=False)

paths_df = pd.DataFrame({id: path for id, path in zip(IDs, paths.cpu())})
paths_df.to_csv(f'{output_location}_paths_model{model_num}_lr{lr}_iter{num_iter}_batch{batch_size}_start{starting_sequence}.csv', index=False)

distances_df = pd.DataFrame({id: distance for id, distance in zip(IDs, distances)})
distances_df.to_csv(f'{output_location}_distances_model{model_num}_lr{lr}_iter{num_iter}_batch{batch_size}_start{starting_sequence}.csv', index=False)

print('Script done.', flush=True)