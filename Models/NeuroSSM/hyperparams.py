from utils import Option

def getHyper_NeuroSSM():
    hyperDict = {
        "dim_scale_list" : [1, 2, 3],
        "nOfLayers" : 1,
        "d_state" : 2,
        "d_conv" : 1,
        "expand" : 3,
        "lr" : 0.0002,
        "maxLr" : 0.0004,
        "minLr" : 2e-05,
        "weightDecay" : 4e-05,
        "use_difference_signal" : True,
    }
    return Option(hyperDict)
