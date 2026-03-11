import torch
import torch.optim as optim
from sparsemax import Sparsemax

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = 'cpu'

def variant_optimization(model, batch, embedding_weights, lr=1e-1, num_iter=20, verbose=True, save_best=False):
    # Takes inputs of shape (batch_size, sequence_length, hidden_dimension)
    # For example, (100, 239, 640)

    # returns a tuple of three tensors: 

    x_hat = torch.nn.Parameter(batch.detach().clone().to(device))
    opt = optim.SGD([x_hat], lr=lr, momentum=0.9, maximize=True)
    embedding_weights.to(device)

    paths = []
    distances = [torch.zeros([len(batch)]).to(device)]

    if save_best:
        best_pred = None
        best_x_hat = None
        best_iter = torch.zeros(len(batch))
    
    for i in range(num_iter):
        if verbose and (i % 5 == 0):
            print(f'{i} iterations complete', flush=True)
        inputs_embeds = x_hat @ embedding_weights
        inputs_embeds = inputs_embeds * (1 - (0.15 * 0.8)) # this does the dropout step from the embedder
        pred = model(inputs_embeds=inputs_embeds).logits.to(device)

        if save_best:
            if best_pred is None:
                best_pred = pred.detach().clone().squeeze()
                best_x_hat = x_hat

            else:
                # set up copies
                best_x_hat_copy = best_x_hat.detach().clone()
                x_hat_copy = x_hat.detach().clone()
                best_iter_copy = best_iter.detach().clone()
                current_iter = torch.ones(len(best_iter)) * i
                best_pred_copy = best_pred.detach().clone()
                pred_copy = pred.detach().clone().squeeze()

                # create mask of replacement
                mask = pred_copy.gt(best_pred_copy)
                
                # update best sequence
                best_x_hat_copy[mask] = 0
                x_hat_copy[~mask] = 0
                best_x_hat = best_x_hat_copy + x_hat_copy

                # update best iter record
                best_iter_copy[mask] = 0
                current_iter[~mask] = 0
                best_iter = best_iter_copy + current_iter

                # update best preds
                best_pred_copy[mask] = 0
                pred_copy[~mask] = 0
                best_pred = best_pred_copy + pred_copy

        paths.append(pred.clone().detach())
        
        opt.zero_grad()
        ones = torch.ones(pred.shape).to(device)
        pred.backward(ones)
        opt.step()

        distances.append((x_hat - batch).detach().clone().pow(2).sum([1,2]).sqrt())

    # calculate ending prediction
    inputs_embeds = x_hat @ embedding_weights
    inputs_embeds = inputs_embeds * (1 - (0.15 * 0.8))
    pred = model(inputs_embeds=inputs_embeds).logits.to(device)
    paths.append(pred.clone().detach()) # add pred for last iter

    paths = torch.stack(paths).squeeze().transpose(0, 1)
    distances = torch.stack(distances).squeeze().transpose(0, 1)

    if save_best:
        output = (best_x_hat, x_hat, paths, distances, best_iter, best_pred)
    else:
        output = (x_hat, paths, distances)

    return output

sparsemax = Sparsemax(dim=-1)

def sparsemax_clip(batch):
    # what I'm using instead of softmax clip
    minimum = batch.min()
    
    mask = torch.ones(33).int()
    indices = [i for i in range(4, 24)]
    mask[indices] = 0
    mask = mask[None, None, :].expand(batch.shape).bool()
    batch[mask] = minimum - 100 # sets the non-aa tokens to drop out

    batch[:, 0, :] = minimum - 100 # clear for start tokens
    batch[:, 0, 0] = 0 # add start tokens
    batch[:, -1, :] = minimum - 100 # clear for end tokens
    batch[:, -1, 2] = 0 # add end tokens

    sm = sparsemax(batch)

    flat = sm.flatten(0, 1)
    clipped = flat.multinomial(1).squeeze()
    return torch.stack(clipped.split(batch.size(1)))

