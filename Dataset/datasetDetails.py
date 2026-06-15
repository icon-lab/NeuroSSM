
datasetDetailsDict = {

    "HCP_REST" : {
        "datasetName" : "HCP_REST",
        "targetTask" : "gender",
        "taskType" : "classification",
        "nOfClasses" : 2,        
        "dynamicLength" : 600,
        "foldCount" : 5,
        "atlas" : "schaefer7_400",
        "dim" : 400,
        "nOfEpochs" : 20,
        "batchSize" : 32,
        "subjectSplitList"   : [5, 10, 20, 50, 100],
        "trainRatio" : 0.80,
        "testRatio" : 0.20
    },

    "HCP_TASK" : {
        "datasetName" : "HCP_TASK",
        "targetTask" : "taskClassification",
        "nOfClasses" : 7,
        "dynamicLength" : 150,
        "foldCount" : 5,
        "atlas" : "schaefer7_400",
        "dim" : 400,
        "nOfEpochs" : 20,
        "batchSize" : 32,
        "subjectSplitList"   : [5, 10, 20, 50, 100],
        "trainRatio" : 0.80,
        "testRatio" : 0.20
    },

    "PPMI" : {
        "datasetName" : "PPMI",
        "targetTask" : "disease",
        "nOfClasses" : 2,        
        "dynamicLength" : 100,
        "foldCount" : 5,
        "atlas" : "AAL",
        "dim" : 166,
        "nOfEpochs" : 20,
        "batchSize" : 32,
        "subjectSplitList"   : [5, 10, 20, 50, 100],
        "trainRatio" : 0.80,
        "testRatio" : 0.20
    },
 }



