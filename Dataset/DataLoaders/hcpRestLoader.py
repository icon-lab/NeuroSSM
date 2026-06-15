import numpy as np
import pandas


def _find_column(df, candidates, required=True):
    cols = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        key = str(cand).strip().lower()
        if key in cols:
            return cols[key]
    if required:
        raise RuntimeError(
            f"Missing required phenotype column. Tried {candidates}. "
            f"Available columns: {list(df.columns)}"
        )
    return None


def hcpRestLoader(atlas, targetTask=None):
    # Load dataset dictionary
    if atlas == "AAL":
        dataset = np.load("./Dataset/Data/dataset_hcpRest_aal.npy", allow_pickle=True).item()
    elif atlas == "schaefer7_400":
        dataset = np.load("./Dataset/Data/dataset_hcpRest_schaefer.npy", allow_pickle=True).item()
    else:
        raise ValueError(f"Unknown atlas: {atlas}")

    def _is_complete_1200(x):
        x = np.asarray(x)
        return x.ndim == 2 and (x.shape[0] == 1200 or x.shape[1] == 1200)

    dataset = {sid: x for sid, x in dataset.items() if _is_complete_1200(x)}
    subjectIds_ = list(dataset.keys())

    # Load labels
    labels_ = []
    badSubjIds = set()

    if targetTask is not None:
        pheno_path = "./Dataset/Data/HCP_1200/Preprocessed/pheno.csv"
        df = pandas.read_csv(pheno_path)

        subject_col = _find_column(df, ["Subject", "subject", "Subject_ID", "subject_id"])
        gender_col = _find_column(df, ["Gender", "gender", "Sex", "sex"], required=False)
        age_col = _find_column(df, ["Age", "age"], required=False)
        fiq_col = _find_column(df, ["fIQ", "FIQ", "IQ", "PMAT24_A_CR"], required=False)

        phenoInfos = {}
        for _, row in df.iterrows():
            sid = str(row[subject_col])
            phenoInfos[sid] = {
                "gender": row[gender_col] if gender_col is not None else None,
                "age": row[age_col] if age_col is not None else None,
                "fIQ": row[fiq_col] if fiq_col is not None else None,
            }

        for sid in subjectIds_:
            info = phenoInfos.get(str(sid), None)
            if info is None:
                badSubjIds.add(sid)
                labels_.append(None)
                continue

            label = info.get(targetTask, None)
            if label is None or (isinstance(label, float) and np.isnan(label)):
                badSubjIds.add(sid)
                labels_.append(None)
                continue

            # gender
            if targetTask == "gender":
                label_s = str(label).strip().upper()
                if label_s == "M":
                    label = 1
                elif label_s == "F":
                    label = 0
                else:
                    badSubjIds.add(sid)
                    labels_.append(None)
                    continue

            # age
            elif targetTask == "age":
                label_s = str(label).strip()
                if "-" not in label_s:
                    label = float(label_s.split("+")[0])
                else:
                    label = (float(label_s.split("-")[0]) + float(label_s.split("-")[1])) / 2.0

            # fIQ
            elif targetTask == "fIQ":
                label = float(label)
                if np.isnan(label):
                    badSubjIds.add(sid)
                    labels_.append(None)
                    continue

            labels_.append(label)

    # Build outputs (ROI x T)
    subjectDatas, labels, subjectIds = [], [], []

    for i, sid in enumerate(subjectIds_):
        if sid in badSubjIds:
            continue

        x = np.asarray(dataset[sid])

        # Convert to ROI x T robustly
        if x.ndim != 2:
            continue

        if x.shape[0] == 1200:
            x_rxT = x.T
        elif x.shape[1] == 1200:
            x_rxT = x
        else:
            continue

        subjectDatas.append(x_rxT)
        subjectIds.append(sid)

        if targetTask is not None:
            labels.append(labels_[i])

    # Simple stats
    if targetTask is not None:
        # class weights only meaningful for gender
        classWeights = []
        if targetTask == "gender" and len(labels) > 0:
            counts = [float(np.sum(np.array(labels) == i)) for i in range(int(np.max(labels)) + 1)]
            classWeights = 1 / np.array(counts)
            classWeights = classWeights / np.sum(classWeights)

        n_scans = len(labels)
        n_subjects = len(set(subjectIds))

        print(
            f"HCP REST data : # scans = {n_scans}, "
            f"# subjects = {n_subjects}, "
            f"chance levels = {[f'{w:.4f}' for w in classWeights] if len(classWeights) else 'N/A'}"
        )
        if targetTask == "gender":
            n_female = int(np.sum(np.array(labels) == 0))
            n_male = int(np.sum(np.array(labels) == 1))
            print(f"Female count: {n_female} | Male count: {n_male}")
        return subjectDatas, labels, subjectIds

    # No labels requested
    print(f"HCP REST data : # scans = {len(subjectDatas)}, # subjects = {len(set(subjectIds))}")
    return subjectDatas, subjectIds
