def find_mutations(variant, original):
    num_mutations = 0
    mutations = ""
    for i in range(len(variant)):
        if variant[i] != original[i]:
            num_mutations += 1
            mutations += f"{original[i]}{i+1}{variant[i]}; "
    return num_mutations, mutations[:-2]