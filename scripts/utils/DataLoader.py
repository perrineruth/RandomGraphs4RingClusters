# Function for loading npz files from the /data repository
# Files take the form of dictionaries of dictionaries, where
# each child dictionary correspond to a single MD dataset

import numpy as np

def save_dict_of_dicts(filename, data, compress=True):
    # single depth dictionary to save
    aux = dict()
    for key1, data_sub in data.items():
        for key2, item in data_sub.items():
            aux[f'{key1} {key2}'] = item # uses whitespace for separator, cannot be used for keys
    # save using numpy and unpack
    if compress:
        np.savez_compressed(filename, **aux)
    else:
        np.savez(filename, **aux)

def load_dict_of_dicts(filename):
    # extract from numpy file into dict of dicts
    data = dict()
    for key,val in np.load(filename).items():
        # direct values from MD
        key1,key2 = key.split()
        if key1 not in data: data[key1]=dict()
        data[key1][key2]=val
    return data

def key_to_dict(key):
    ffield,InitComp,Temp,P,N,startstop,run = key.split('_')
    result             = {'force_field':ffield, 'InitComp':InitComp}
    result['N']        = int(N[:-2])                   # remove 'at' label
    Nc0,Nh0            = InitComp[1:].split('H')       # format C#H# for init comp.
    Nc0,Nh0            = int(Nc0),int(Nh0)
    result['Nc']       = Nc0*result['N']//(Nc0+Nh0)
    result['Nh']       = Nh0*result['N']//(Nc0+Nh0)
    result['HCR']      = result['Nh']/result['Nc']     # hydrogen-carbon ratio
    result['Temp']     = int(Temp[:-1])                # remove 'K' label
    result['Pressure'] = float(P[:-3])                 # remove 'GPa' label - probably should change 40 to 40.5...
    startstop          = startstop[:-3].split('-')     # format '#Mts' or '#-#Mts' (start may or may not be present)
    result['stop']     = startstop[-1]
    if len(startstop)>1: result['start'] = startstop[0]
    else:                result['start'] = 0           # only stop specified
    result['run']      = int(run)
    result['InitComp_str'] = rf'$\rm C_{{{Nc0}}}H_{{{Nh0}}}$' 
    return result

def load_ring_data_MD(filename):
    data = load_dict_of_dicts(filename)
    # proc connection probability matrices for pairs of cycles and mean and stdev of path lengths
    for key in data:
        # process connection matrices
        Co_Occurence_Matrix = data[key]['Co_Occurence_Matrix']
        Connection_Count_Tensor = data[key]['Connection_Count_Tensor']
        # path length distributions conditioned on connections
        LengthDists = Connection_Count_Tensor[:,:,1:]/\
            np.maximum(Connection_Count_Tensor[:,:,1:].sum(axis=-1,keepdims=True),1e-14)
        # three output matrices, probability of connection, mean path length, standard deviation of path lengths
        symmetrize = lambda A: A+A.T-np.diag(np.diag(A))
        data[key]['conn_prob_mat'] = symmetrize(np.sum(Connection_Count_Tensor[:,:,1:],axis=-1)/np.maximum(Co_Occurence_Matrix,1e-20))
        mu1_mat = np.einsum('ijk,k', LengthDists, np.arange(LengthDists.shape[-1]))
        mu2_mat = np.einsum('ijk,k', LengthDists, np.arange(LengthDists.shape[-1])**2)
        data[key]['stdev_mat_path_len'] = np.sqrt(mu2_mat-mu1_mat**2)
        data[key]['mean_mat_path_len'] = 1+mu1_mat
    return data