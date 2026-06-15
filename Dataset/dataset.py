from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from random import shuffle, randrange
import numpy as np
import random

from .DataLoaders.hcpRestLoader import hcpRestLoader
from .DataLoaders.hcpTaskLoader import hcpTaskLoader
from .DataLoaders.ppmiLoader import ppmiLoader

loaderMapper = {
    "HCP_REST" : hcpRestLoader,
    "HCP_TASK" : hcpTaskLoader,
    "PPMI"    : ppmiLoader
}

def getDataset(options):
    return SupervisedDataset(options)

class SupervisedDataset(Dataset):
    
    def __init__(self, datasetDetails):

        self.batchSize = datasetDetails.batchSize
        self.dynamicLength = datasetDetails.dynamicLength
        self.foldCount = datasetDetails.foldCount
        self.nOfClasses = datasetDetails.nOfClasses

        self.seed = datasetDetails.datasetSeed

        self.trainSize = datasetDetails.__dict__.get("trainSize", None)

        self.trainRatio = datasetDetails.__dict__.get("trainRatio", 0.80)
        self.testRatio  = datasetDetails.__dict__.get("testRatio",  0.20)

        loader = loaderMapper[datasetDetails.datasetName]

        self.k = None

        self.data, self.labels, self.subjectIds = loader(datasetDetails.atlas, datasetDetails.targetTask)

        random.Random(self.seed).shuffle(self.data)
        random.Random(self.seed).shuffle(self.labels)
        random.Random(self.seed).shuffle(self.subjectIds)

        # subject -> sample indices mapping (after shuffle)
        self.subjToIndices = {}
        for i, sid in enumerate(self.subjectIds):
            if sid not in self.subjToIndices:
                self.subjToIndices[sid] = []
            self.subjToIndices[sid].append(i)

        # unique subjects in deterministic order induced by global shuffle
        self.uniqueSubs = []
        for sid in self.subjectIds:
            if sid not in self.uniqueSubs:
                self.uniqueSubs.append(sid)

        self.subjLabels = np.array([self.labels[self.subjToIndices[sid][0]] for sid in self.uniqueSubs])

        # build subject-level holdout train/test split
        sss = StratifiedShuffleSplit(
            n_splits=1,
            test_size=self.testRatio,
            train_size=self.trainRatio,
            random_state=self.seed
        )
        tr_idx, te_idx = next(sss.split(self.uniqueSubs, self.subjLabels))

        self.holdout_train_subs = set([self.uniqueSubs[i] for i in tr_idx])
        self.holdout_test_subs  = set([self.uniqueSubs[i] for i in te_idx])

        self.trainUniqueSubs = [sid for sid in self.uniqueSubs if sid in self.holdout_train_subs]
        self.trainSubjLabels = np.array([self.labels[self.subjToIndices[sid][0]] for sid in self.trainUniqueSubs])

        self.kFold_train = StratifiedGroupKFold(self.foldCount, shuffle=False) if (self.foldCount is not None and self.foldCount > 1) else None

        self.targetData = None
        self.targetSubjIds = None
        self.randomRanges = None

        self.trainIdx = None
        self.testIdx = None

    def __len__(self):
        return len(self.data) if isinstance(self.targetData, type(None)) else len(self.targetData)

    def get_classWeights_perFold(self, fold=0):
        if self.foldCount == 1:
            train_subs = set(self.holdout_train_subs)
        elif self.foldCount is not None and self.foldCount > 1:
            splits = list(self.kFold_train.split(self.trainUniqueSubs, self.trainSubjLabels, groups=self.trainUniqueSubs))
            subj_train_idx, _ = splits[fold]
            train_subs = set(self.trainUniqueSubs[i] for i in subj_train_idx)
        else:
            train_subs = set(self.holdout_train_subs)

        trainIdx = [i for i, sid in enumerate(self.subjectIds) if sid in train_subs]
        trainIdx = self._apply_learning_curve_on_trainIdx(trainIdx, train_subs)

        labs = np.array([self.labels[i] for i in trainIdx])
        if labs.size == 0:
            return None

        n_classes = self.nOfClasses
        counts = np.array([np.sum(labs == i) for i in range(n_classes)], dtype=np.float32)
        counts[counts == 0] = 1.0
        w = 1.0 / counts
        w = w / np.sum(w)
        return w

    def get_nOfTrains_perFold(self, fold=0):
        # FINAL TEST STAGE
        if self.foldCount == 1:
            train_subs = set(self.holdout_train_subs)

        # SUBJECT-LEVEL CV STAGE inside train pool
        elif self.foldCount is not None and self.foldCount > 1:
            splits = list(self.kFold_train.split(self.trainUniqueSubs, self.trainSubjLabels, groups=self.trainUniqueSubs))
            subj_train_idx, _ = splits[fold]
            train_subs = set(self.trainUniqueSubs[i] for i in subj_train_idx)

        # foldCount is None (fallback)
        else:
            train_subs = set(self.holdout_train_subs)

        trainIdx = [i for i, sid in enumerate(self.subjectIds) if sid in train_subs]
        trainIdx = self._apply_learning_curve_on_trainIdx(trainIdx, train_subs)
        return len(trainIdx)
     
    def get_nOfClasses(self):
        return self.nOfClasses

    def _apply_learning_curve_on_trainIdx(self, trainIdx, train_subs_set):
        # No learning-curve restriction
        if self.trainSize is None:
            return trainIdx

        # Try to interpret as float (e.g., 1, 5, 10, 50, 100)
        try:
            p = float(self.trainSize)
        except Exception:
            # If something weird arrives, fall back to using all
            return trainIdx

        # Backward compat / degenerate cases
        if p < 0:
            return trainIdx
        if p == -1 or p >= 100.0:
            # -1 or >=100% means "use full training set"
            return trainIdx

        # Build deterministic subject ordering inside this train pool
        ordered_train_subs = []
        for sid in self.subjectIds:
            if sid in train_subs_set and sid not in ordered_train_subs:
                ordered_train_subs.append(sid)

        if not ordered_train_subs:
            return []

        # Percentage -> number of subjects (at least 1)
        ratio = p / 100.0
        n_subjects = int(np.ceil(ratio * len(ordered_train_subs)))
        n_subjects = max(1, min(n_subjects, len(ordered_train_subs)))

        selected_subs = set(ordered_train_subs[:n_subjects])

        # Keep all samples belonging to selected subjects
        return [i for i, sid in enumerate(self.subjectIds) if sid in selected_subs]

    def setFold(self, fold, train=True):

        self.k = fold
        self.train = train

        # Case A) foldCount == 1  -> FINAL TRAIN (train pool) vs HOLDOUT TEST
        if self.foldCount == 1:
            train_subs = self.holdout_train_subs
            test_subs  = self.holdout_test_subs

            trainIdx = [i for i, sid in enumerate(self.subjectIds) if sid in train_subs]
            testIdx  = [i for i, sid in enumerate(self.subjectIds) if sid in test_subs]

            if train:
                trainIdx = self._apply_learning_curve_on_trainIdx(trainIdx, train_subs)

        # Case B) foldCount > 1 -> SUBJECT-LEVEL KFold inside TRAIN POOL
        elif self.foldCount is not None:
            subj_train_idx, subj_val_idx = list(self.kFold_train.split(self.trainUniqueSubs, self.trainSubjLabels, groups=self.trainUniqueSubs))[fold]

            train_subs_fold = set([self.trainUniqueSubs[i] for i in subj_train_idx])
            val_subs_fold   = set([self.trainUniqueSubs[i] for i in subj_val_idx])

            trainIdx = [i for i, sid in enumerate(self.subjectIds) if sid in train_subs_fold]
            testIdx  = [i for i, sid in enumerate(self.subjectIds) if sid in val_subs_fold]

            if train:
                trainIdx = self._apply_learning_curve_on_trainIdx(trainIdx, train_subs_fold)

        # Case C) foldCount is None -> fallback: use all TRAIN pool as train, empty test
        else:
            trainIdx = [i for i, sid in enumerate(self.subjectIds) if sid in self.holdout_train_subs]
            testIdx  = []

            if train:
                trainIdx = self._apply_learning_curve_on_trainIdx(trainIdx, self.holdout_train_subs)

        self.trainIdx = trainIdx
        self.testIdx = testIdx

        random.Random(self.seed).shuffle(trainIdx)

        self.targetData = [self.data[idx] for idx in trainIdx] if train else [self.data[idx] for idx in testIdx]
        self.targetLabels = [self.labels[idx] for idx in trainIdx] if train else [self.labels[idx] for idx in testIdx]
        self.targetSubjIds = [self.subjectIds[idx] for idx in trainIdx] if train else [self.subjectIds[idx] for idx in testIdx]

        if(train and not isinstance(self.dynamicLength, type(None))):
            np.random.seed(self.seed+1)
            self.randomRanges = [[np.random.randint(0, self.data[idx].shape[-1] - self.dynamicLength) for k in range(9999)] for idx in trainIdx]

    def getFold(self, fold, train=True):
        
        self.setFold(fold, train)

        if(train):
            return DataLoader(self, batch_size=self.batchSize, shuffle=False)
        else:
            return DataLoader(self, batch_size=1, shuffle=False)            

    def __getitem__(self, idx):
        
        subject = self.targetData[idx]
        label = self.targetLabels[idx]
        subjId = self.targetSubjIds[idx]

        # normalize timeseries
        timeseries = subject

        timeseries = (timeseries - np.mean(timeseries, axis=1, keepdims=True)) / (np.std(timeseries, axis=1, keepdims=True) + 1e-9)
        timeseries = np.nan_to_num(timeseries, 0)

        # dynamic sampling if train
        if(self.train and not isinstance(self.dynamicLength, type(None))):
            if(timeseries.shape[1] < self.dynamicLength):
                print(timeseries.shape[1], self.dynamicLength)

            samplingInit = self.randomRanges[idx].pop()
            timeseries = timeseries[:, samplingInit : samplingInit + self.dynamicLength]

        return {"timeseries" : timeseries.astype(np.float32), "label" : label, "subjId" : subjId}
