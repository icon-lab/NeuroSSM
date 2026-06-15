from tqdm import tqdm
import torch
import numpy as np
import random
import os
import sys

from datetime import datetime

if(not "utils" in os.getcwd()):
    sys.path.append("../../../")


from utils import Option, calculateMetric

from Models.NeuroSSM.model import Model
from Models.NeuroSSM.explainability import run_holdout_analysis
from Dataset.dataset import getDataset


def train(model, dataset, fold, nOfEpochs, nOfClasses):

    dataLoader = dataset.getFold(fold, train=True)

    for epoch in range(nOfEpochs):

            preds = []
            probs = []
            groundTruths = []
            losses = []

            for i, data in enumerate(tqdm(dataLoader, ncols=60, desc=f'fold:{fold} epoch:{epoch}')):
                
                xTrain = data["timeseries"] # (batchSize, N, dynamicLength)
                yTrain = data["label"] # (batchSize, )

                train_loss, train_preds, train_probs, yTrain = model.step(xTrain, yTrain, train=True)

                torch.cuda.empty_cache()

                preds.append(train_preds)
                probs.append(train_probs)
                groundTruths.append(yTrain)
                losses.append(train_loss)

            preds = torch.cat(preds, dim=0).numpy()
            probs = torch.cat(probs, dim=0).numpy()
            groundTruths = torch.cat(groundTruths, dim=0).numpy()
            losses = torch.tensor(losses).numpy()

            metrics = calculateMetric({"predictions":preds, "probs":probs, "labels":groundTruths}, nOfClasses)
            print(f"[Fold {fold} | Epoch {epoch+1}/{nOfEpochs}]: {metrics}")


    return preds, probs, groundTruths, losses


def test(model, dataset, fold, nOfClasses):

    dataLoader = dataset.getFold(fold, train=False)

    preds = []
    probs = []
    groundTruths = []
    losses = []        

    for i, data in enumerate(tqdm(dataLoader, ncols=60, desc=f'Testing fold:{fold}')):

        xTest = data["timeseries"]
        yTest = data["label"]

        test_loss, test_preds, test_probs, yTest = model.step(xTest, yTest, train=False)
        
        torch.cuda.empty_cache()

        preds.append(test_preds)
        probs.append(test_probs)
        groundTruths.append(yTest)
        losses.append(test_loss)

    preds = torch.cat(preds, dim=0).numpy()
    probs = torch.cat(probs, dim=0).numpy()
    groundTruths = torch.cat(groundTruths, dim=0).numpy()
    loss = torch.tensor(losses).numpy().mean()          

    metrics = calculateMetric({"predictions":preds, "probs":probs, "labels":groundTruths}, nOfClasses)
    print(f"\n[Fold {fold}] Test metrics: {metrics}\n\n")
    
    return preds, probs, groundTruths, loss
    

def run_NeuroSSM(hyperParams, datasetDetails, device="cuda:0", analysis=False):
    # extract datasetDetails
    foldCount = datasetDetails.foldCount
    nOfEpochs = datasetDetails.nOfEpochs
    nOfClasses = datasetDetails.nOfClasses

    dataset = getDataset(datasetDetails)

    results = []

    for fold in range(foldCount):

        details = Option({
            "device": device,
            "nOfTrains" : dataset.get_nOfTrains_perFold(fold),
            "nOfClasses": nOfClasses,
            "batchSize": datasetDetails.batchSize,
            "nOfEpochs": nOfEpochs,
            "dynamicLength": datasetDetails.dynamicLength,
            "dim": datasetDetails.dim
        })

        model = Model(hyperParams, details)


        train_preds, train_probs, train_groundTruths, train_loss = train(model, dataset, fold, nOfEpochs, nOfClasses)   
        test_preds, test_probs, test_groundTruths, test_loss = test(model, dataset, fold, nOfClasses)

        result = {

            "train" : {
                "labels" : train_groundTruths,
                "predictions" : train_preds,
                "probs" : train_probs,
                "loss" : train_loss
            },

            "test" : {
                "labels" : test_groundTruths,
                "predictions" : test_preds,
                "probs" : test_probs,
                "loss" : test_loss
            }

        }

        results.append(result)

        # --- Analysis ---
        if analysis:
            save_dir = "./Analysis/Explainability/{}/seed_{}/".format(datasetDetails.datasetName, datasetDetails.datasetSeed)
            os.makedirs(save_dir, exist_ok=True)
            test_loader = dataset.getFold(fold, train=False)  # batch_size=1, full sequence
            run_holdout_analysis(model=model.model, dataloader=test_loader, device=details.device, save_dir=save_dir)

    return results
