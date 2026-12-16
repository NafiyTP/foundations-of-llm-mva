import numpy as np



def subarray_equalzero(L):
    if sum(L) == 0 :
        return len(L)
    max_len = float("-inf")
    dico = {}
    presum = [0 for i in range(len(L)+1)]
    for i in range(len(L)):
        presum[i+1] = presum[i] + L[i]
    subarray = []
    for l in range(len(presum)):
        element = presum[l]
        if element == 0 and l >max_len:
            max_len = l 
        if element in dico:
            taille =  l - dico[element] 
            if taille >max_len:
                max_len = taille 
                subarray = L[int(dico[element]): l+1]

        if element not in dico:
            dico[element] = l 
    return subarray

L =[1,5,-5]
print(subarray_equalzero(L))
