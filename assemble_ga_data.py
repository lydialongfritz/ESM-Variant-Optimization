import pandas as pd

data_location = '../Data/GAResults/'


for model_num in [0, 1, 2, 3, 4]:

    print(f'Starting model {model_num}')

    assembled_df = pd.DataFrame(columns=['ID','Original Sequence', 'Actual Original Fitness',
                                     'Predicted Original Fitness', 'Predicted New Best Fitness Before Clipping',
                                     'Predicted New Ending Fitness Before Clipping', 'Best Iteration',
                                     'New Best Sequence 1', 'Predicted New Best 1 Fitness After Clipping',
                                     'Mutation Count Best 1', 'Mutations Best 1', 
                                     'New Best Sequence 2','Predicted New Best 2 Fitness After Clipping',
                                     'Mutation Count Best 2', 'Mutations Best 2',
                                     'New End Sequence 1', 'Predicted New End 1 Fitness After Clipping',
                                     'Mutation Count End 1','Mutations End 1',
                                     'New End Sequence 2', 'Predicted New End 2 Fitness After Clipping',
                                     'Mutation Count End 2', 'Mutations End 2'])

    assembled_paths_df = pd.DataFrame()
    assembled_distances_df = pd.DataFrame()


    for start in range(0, 51701, 20):
        if start % 5000 == 0:
            print(f'{start} sequences added')

        df = pd.read_csv(f'{data_location}grad_asc_full_model{model_num}_lr0.005_iter100_batch{"20" if start < 51700 else "15"}_start{start}.csv')
        paths_df = pd.read_csv(f'{data_location}grad_asc_full_paths_model{model_num}_lr0.005_iter100_batch{"20" if start < 51700 else "15"}_start{start}.csv')
        distances_df = pd.read_csv(f'{data_location}grad_asc_full_distances_model{model_num}_lr0.005_iter100_batch{"20" if start < 51700 else "15"}_start{start}.csv')
        
        assembled_df = pd.concat([assembled_df, df])
        assembled_paths_df = assembled_paths_df.join(paths_df, how='outer')
        assembled_distances_df = assembled_distances_df.join(distances_df, how='outer')

    
    assembled_df.to_csv(f'{data_location}Assembled Data/grad_asc_full_model{model_num}.csv', index=False)
    assembled_paths_df.to_csv(f'{data_location}Assembled Data/grad_asc_full_paths_model{model_num}.csv', index=False)
    assembled_distances_df.to_csv(f'{data_location}Assembled Data/grad_asc_full_distances_model{model_num}.csv', index=False)


